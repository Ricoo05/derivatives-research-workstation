"""Persistent job queue with a single, cancellable calculation process."""

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel

from .schemas import Module, Run

TERMINAL = frozenset({"succeeded", "failed", "cancelled"})
logger = logging.getLogger(__name__)


class JobView(BaseModel):
    id: str
    module: Module
    status: Literal["queued", "running", "cancelling", "succeeded", "failed", "cancelled"]
    created: str
    started: str | None
    finished: str | None
    payload: dict[str, Any] | None
    error: str | None


class QueueFull(Exception):
    """All pending job slots are occupied."""


def now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def worker_lock(database):
    """Keep two service processes from running jobs against the same database."""
    with Path(str(database) + ".jobs.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("This workstation database already has a job worker") from exc
        yield


class JobQueue:
    def __init__(self, database: Path, *, max_pending: int, timeout: int):
        if max_pending < 1 or timeout < 1:
            raise ValueError("Job capacity and timeout must be positive")
        self.database = database
        self.max_pending = max_pending
        self.timeout = timeout
        self.stop = Event()
        self.wake = Event()

    def _connect(self):
        con = sqlite3.connect(self.database, timeout=5)
        con.row_factory = sqlite3.Row
        return con

    @contextmanager
    def serve(self):
        self.database.parent.mkdir(exist_ok=True, parents=True)
        with worker_lock(self.database):
            with closing(self._connect()) as con, con:
                con.execute("""
                    CREATE TABLE IF NOT EXISTS jobs (
                        id TEXT PRIMARY KEY,
                        module TEXT NOT NULL,
                        status TEXT NOT NULL,
                        created TEXT NOT NULL,
                        started TEXT,
                        finished TEXT,
                        spec TEXT NOT NULL,
                        payload TEXT,
                        error TEXT
                    )
                """)
                con.execute("CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(status, created)")
                con.execute("""
                    UPDATE jobs SET status='failed', finished=?, error='Service restarted during calculation'
                    WHERE status='running'
                """, (now(),))
                con.execute("UPDATE jobs SET status='cancelled', finished=? WHERE status='cancelling'", (now(),))
            worker = Thread(target=self._serve, name="derivws-jobs")
            worker.start()
            try:
                yield self
            finally:
                self.stop.set()
                self.wake.set()
                worker.join()

    def _view(self, row):
        if row is None:
            return None
        values = dict(row)
        values["payload"] = json.loads(values["payload"]) if values["payload"] is not None else None
        return JobView.model_validate(values)

    def get(self, uid):
        with closing(self._connect()) as con:
            row = con.execute(
                "SELECT id,module,status,created,started,finished,payload,error FROM jobs WHERE id=?", (uid,)
            ).fetchone()
        return self._view(row)

    def submit(self, spec: Run):
        uid, created = uuid4().hex, now()
        with closing(self._connect()) as con, con:
            con.execute("BEGIN IMMEDIATE")
            pending = con.execute(
                "SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running','cancelling')"
            ).fetchone()[0]
            if pending >= self.max_pending:
                raise QueueFull
            con.execute(
                "INSERT INTO jobs(id,module,status,created,spec) VALUES(?,?,'queued',?,?)",
                (uid, spec.module, created, spec.model_dump_json()),
            )
        self.wake.set()
        return JobView(id=uid, module=spec.module, status="queued", created=created,
                       started=None, finished=None, payload=None, error=None)

    def cancel(self, uid):
        with closing(self._connect()) as con, con:
            con.execute("BEGIN IMMEDIATE")
            con.execute("UPDATE jobs SET status='cancelled', finished=? WHERE id=? AND status='queued'",
                        (now(), uid))
            con.execute("UPDATE jobs SET status='cancelling' WHERE id=? AND status='running'", (uid,))
        self.wake.set()
        return self.get(uid)

    def _claim(self):
        with closing(self._connect()) as con, con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT id,spec FROM jobs WHERE status='queued' ORDER BY created,id LIMIT 1").fetchone()
            if row is not None:
                con.execute("UPDATE jobs SET status='running',started=? WHERE id=?", (now(), row["id"]))
        return row

    def _finish(self, uid, *, payload=None, error=None):
        status = "succeeded" if error is None else "failed"
        with closing(self._connect()) as con, con:
            con.execute("""
                UPDATE jobs SET
                    status=CASE WHEN status='cancelling' THEN 'cancelled' ELSE ? END,
                    finished=?,
                    payload=CASE WHEN status='running' THEN ? END,
                    error=CASE WHEN status='running' THEN ? END
                WHERE id=? AND status IN ('running','cancelling')
            """, (status, now(), payload, error, uid))

    def _serve(self):
        while not self.stop.is_set():
            try:
                row = self._claim()
                if row is not None:
                    self._calculate(row["id"], row["spec"])
                    continue
            except sqlite3.Error:
                logger.exception("Could not read or update the workstation job queue")
            self.wake.wait(0.25)
            self.wake.clear()

    def _calculate(self, uid, spec):
        try:
            with TemporaryDirectory(prefix="derivws-job-") as temp:
                request, response = Path(temp) / "spec.json", Path(temp) / "result.json"
                request.write_text(spec, encoding="utf8")
                error = self._run_process(uid, request, response)
                if error is not None:
                    self._finish(uid, error=error)
                    return
                result = json.loads(response.read_text(encoding="utf8"))
                if "error" in result:
                    self._finish(uid, error=result["error"])
                else:
                    self._finish(uid, payload=json.dumps(result["payload"], allow_nan=False))
        except (OSError, ValueError, KeyError):
            logger.exception("Workstation job %s did not produce a valid result", uid)
            self._finish(uid, error="Calculation worker failed")

    def _run_process(self, uid, request, response):
        deadline = monotonic() + self.timeout
        with subprocess.Popen(
            [sys.executable, "-m", "backend.job_worker", str(request), str(response), str(self.timeout)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        ) as process:
            try:
                while process.poll() is None:
                    if self.get(uid).status == "cancelling":
                        return "Cancelled by operator"
                    if self.stop.is_set():
                        return "Service stopped during calculation"
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        return "Calculation exceeded its time limit"
                    self.wake.wait(min(0.1, remaining))
                    self.wake.clear()
                if process.returncode == 124:
                    return "Calculation exceeded its time limit"
                if process.returncode != 0:
                    return "Calculation worker failed"
                return None
            finally:
                process.stdin.close()
                if process.poll() is None:
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        try:
                            process.kill()
                        except ProcessLookupError:
                            pass

import json
import subprocess
from threading import Event
from time import monotonic, sleep

from fastapi.testclient import TestClient
import pytest

from backend.app import app

SPEC = {"module": "pricing", "settings": {"paths": 1024}}


@pytest.fixture
def job_database(monkeypatch, tmp_path):
    path = tmp_path / "experiments.db"
    monkeypatch.setenv("DERIVWS_DB", str(path))
    return path


def await_status(client, uid, expected):
    deadline = monotonic() + 15
    while monotonic() < deadline:
        job = client.get(f"/api/jobs/{uid}").json()
        if job["status"] == expected:
            return job
        if job["status"] in ("failed", "cancelled", "succeeded"):
            pytest.fail(f"Expected {expected}: {job}")
        sleep(.02)
    pytest.fail(f"Timed out waiting for {expected}: {job}")


def submit(client, spec=SPEC):
    response = client.post("/api/jobs", json=spec)
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["status"] == "queued"
    return job["id"]


def test_job_matches_real_calculation_streams_and_persists(job_database):
    with TestClient(app) as client:
        expected = client.post("/api/run", json=SPEC).json()
        uid = submit(client)
        with client.stream("GET", f"/api/jobs/{uid}/events") as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            lines = list(response.iter_lines())
        snapshots = [json.loads(line[6:]) for line in lines if line.startswith("data: ")]
        job = snapshots[-1]
        assert job["status"] == "succeeded"
        assert job["created"] <= job["started"] <= job["finished"]
        assert job["error"] is None
        assert job["payload"]["seconds"] > 0
        assert {k: v for k, v in job["payload"].items() if k != "seconds"} == {
            k: v for k, v in expected.items() if k != "seconds"
        }
        assert client.delete(f"/api/jobs/{uid}").json() == job
    with TestClient(app) as client:
        assert client.get(f"/api/jobs/{uid}").json() == job


def test_reporting_calculation_error(job_database):
    invalid = {"module": "scenario", "settings": {"vol": .1, "vol_shock": -.2}}
    with TestClient(app) as client:
        assert client.post("/api/jobs", json={"module": "unset"}).status_code == 422
        assert client.get("/api/jobs/missing/events").status_code == 404
        expected = client.post("/api/run", json=invalid).json()["detail"]
        job = await_status(client, submit(client, invalid), "failed")
        assert job["error"] == expected
        assert job["payload"] is None
        assert job["finished"]


def delay_worker(monkeypatch):
    ready = Event()
    processes = []
    popen = subprocess.Popen

    def open_process(command, **kwargs):
        process = popen([command[0], "-c", "import os; os.read(0, 1); os._exit(125)"], **kwargs)
        processes.append(process)
        ready.set()
        return process

    monkeypatch.setattr("backend.jobs.subprocess.Popen", open_process)
    return ready, processes


def test_job_capacity_and_cancel_queued_and_running(job_database, monkeypatch):
    monkeypatch.setenv("DERIVWS_JOB_LIMIT", "2")
    ready, processes = delay_worker(monkeypatch)
    with TestClient(app) as client:
        first = submit(client)
        assert ready.wait(5)
        second = submit(client)
        assert client.post("/api/jobs", json=SPEC).status_code == 429
        assert client.delete(f"/api/jobs/{second}").json()["status"] == "cancelled"
        client.delete(f"/api/jobs/{first}").raise_for_status()
        job = await_status(client, first, "cancelled")
        assert job["payload"] is None
        assert job["error"] is None
        assert len(processes) == 1 and processes[0].poll() == 125


def test_job_timeout_reaps_worker(job_database, monkeypatch):
    monkeypatch.setenv("DERIVWS_JOB_TIMEOUT", "1")
    _, processes = delay_worker(monkeypatch)
    with TestClient(app) as client:
        job = await_status(client, submit(client), "failed")
        assert job["error"] == "Calculation exceeded its time limit"
        assert processes[0].poll() is not None


def test_shutdown_reaps_worker_and_preserves_queue(job_database, monkeypatch):
    with monkeypatch.context() as patch:
        ready, processes = delay_worker(patch)
        with TestClient(app) as client:
            interrupted = submit(client)
            assert ready.wait(5)
            queued = submit(client)
        assert processes[0].poll() is not None
    with TestClient(app) as client:
        assert client.get(f"/api/jobs/{interrupted}").json()["error"] == "Service stopped during calculation"
        assert await_status(client, queued, "succeeded")["payload"]


def test_database_worker_lock_prevents_second_start(job_database):
    with TestClient(app):
        with pytest.raises(RuntimeError, match="already has a job worker"):
            with TestClient(app):
                pass

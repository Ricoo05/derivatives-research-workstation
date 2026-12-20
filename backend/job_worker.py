"""Internal entry point for a single workstation calculation."""

import json
import os
from pathlib import Path
import sys
from threading import Thread, Timer

from fastapi import HTTPException

from .app import run
from .schemas import Run


def exit_on_disconnect():
    # The service closes stdin to cancel the actual worker, including when a
    # Windows virtual environment uses a launcher process in front of Python.
    os.read(sys.stdin.fileno(), 1)
    os._exit(125)


def main():
    request, response, timeout = sys.argv[1:]
    # Also bound the subprocess lifetime if the service is killed abruptly.
    timer = Timer(int(timeout), os._exit, (124,))
    timer.daemon = True
    timer.start()
    Thread(target=exit_on_disconnect, daemon=True).start()
    try:
        spec = Run.model_validate_json(Path(request).read_text(encoding="utf8"))
        try:
            result = {"payload": run(spec)}
        except HTTPException as exc:
            result = {"error": str(exc.detail)}
        Path(response).write_text(json.dumps(result, allow_nan=False), encoding="utf8")
    finally:
        timer.cancel()


if __name__ == "__main__":
    main()

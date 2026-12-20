"""Internal entry point for a single workstation calculation."""

import json
import os
from pathlib import Path
import sys
from threading import Timer

from fastapi import HTTPException

from .app import run
from .schemas import Run


def main():
    request, response, timeout = sys.argv[1:]
    # Also bound the subprocess lifetime if the service is killed abruptly.
    timer = Timer(int(timeout), os._exit, (124,))
    timer.daemon = True
    timer.start()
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

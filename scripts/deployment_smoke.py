"""Verify an HTTP deployment using the static UI and a saved pricing experiment."""
import argparse
from html.parser import HTMLParser
import json
from math import isclose
from urllib.parse import urljoin
from urllib.request import Request, urlopen


class WorkstationAssets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.script = None

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "script" and attributes.get("type") == "module":
            self.script = attributes.get("src")


def smoke(base_url, engine, experiment_id=None):
    def fetch(path, payload=None):
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = Request(urljoin(base_url, path), data=body,
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=10) as response:
            return response.read()

    assets = WorkstationAssets()
    assets.feed(fetch("/").decode("utf-8"))
    if not assets.script or not assets.script.startswith("/assets/"):
        raise RuntimeError("The workstation page does not reference its built module")
    if not fetch(assets.script):
        raise RuntimeError("The workstation module is empty")
    health = json.loads(fetch("/api/health"))
    if health["engine"] != engine:
        raise RuntimeError(f"Expected engine {engine}, got {health['engine']}")

    # Match the independent at-the-money Black–Scholes fixture used in CTest.
    spec = {"module": "pricing", "settings": {
        "spot": 100, "strike": 100, "years": 1, "rate": .05, "dividend": 0,
        "vol": .2, "call": True,
    }}
    if experiment_id is None:
        experiment_id = json.loads(fetch("/api/experiments", spec))["id"]
    saved = json.loads(fetch(f"/api/experiments/{experiment_id}"))
    saved_spec = saved["spec"]
    if (saved["engine"] != engine or saved_spec["module"] != spec["module"]
            or any(saved_spec["settings"].get(key) != value
                   for key, value in spec["settings"].items())):
        raise RuntimeError("The saved experiment differs from the submitted pricing setup")
    if not isclose(saved["result"]["analytical"], 10.450583572185565,
                   rel_tol=0, abs_tol=1e-11):
        raise RuntimeError("The saved European call differs from its analytical fixture")
    return experiment_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--engine", default="C++20")
    parser.add_argument("--experiment-id")
    args = parser.parse_args()
    print(smoke(args.url, args.engine, args.experiment_id))

import csv
from io import StringIO

from fastapi.testclient import TestClient
import pytest

from backend.app import app

client = TestClient(app)


@pytest.fixture
def market_spec(monkeypatch, tmp_path):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "market.db"))
    market = client.get("/api/snapshot").json()
    chain, settings = market["chain"], market["settings"]
    stream = StringIO()
    writer = csv.writer(stream)
    writer.writerow(["years", "strike", "call_price"])
    for t, prices in zip(chain["tenors"], chain["prices"], strict=True):
        writer.writerows((t, k, p) for k, p in zip(chain["strikes"], prices, strict=True))
    return dict(symbol="DEMO", source="Synthetic test chain", as_of="2026-12-13T15:00:00+05:30",
                spot=settings["spot"], rate=settings["rate"], dividend=settings["dividend"],
                csv=stream.getvalue())


def import_chain(spec):
    response = client.post("/api/market-snapshots/import", json=spec)
    assert response.status_code == 201, response.text
    return response.json()


def test_market_import_idempotent_and_versioned(market_spec):
    saved = import_chain(market_spec)
    assert saved["as_of"] == "2026-12-13T09:30:00+00:00"
    assert saved["provenance"] == "Imported user data"
    header, *rows = market_spec["csv"].splitlines()
    reordered = dict(market_spec, csv="\n".join([header, *reversed(rows)]), as_of="2026-12-13T09:30:00Z")
    assert import_chain(reordered) == saved
    changed = import_chain(dict(market_spec, as_of="2026-12-14T09:30:00Z"))
    assert changed["id"] != saved["id"]
    catalog = client.get("/api/market-snapshots").json()
    assert [m["id"] for m in catalog] == [changed["id"], saved["id"]]
    assert "chain" not in catalog[0]
    assert client.get(f'/api/market-snapshots/{saved["id"]}').json() == saved


@pytest.mark.parametrize("fault", ["duplicate", "missing", "invalid price", "timestamp"])
def test_rejected_imports_do_not_enter_catalog(market_spec, fault):
    header, *rows = market_spec["csv"].splitlines()
    if fault == "duplicate":
        rows.append(rows[0])
    elif fault == "missing":
        rows.pop()
    elif fault == "invalid price":
        rows[0] = rows[0].rsplit(",", 1)[0] + ",101"
    else:
        market_spec["as_of"] = "2026-12-13T09:30:00"
    response = client.post("/api/market-snapshots/import", json=dict(market_spec, csv="\n".join([header, *rows])))
    assert response.status_code == 422
    assert client.get("/api/market-snapshots").json() == []


def test_import_size_bound(market_spec):
    response = client.post("/api/market-snapshots/import", content=b" " * 65_537)
    assert response.status_code == 413
    assert client.get("/api/market-snapshots").json() == []


def test_calibrate_and_replay_using_imported_snapshot(market_spec):
    saved = import_chain(market_spec)
    spec = {"module": "calibration", "market_snapshot_id": saved["id"],
            "settings": {"spot": 200.0, "rate": .18}}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["snapshot"] == saved["id"]
    assert result["provenance"] == "Imported user data"
    assert result["success"] and result["rmse"] < 1e-5
    experiment = client.post("/api/experiments", json=spec)
    assert experiment.status_code == 201
    replay = client.get(f'/api/experiments/{experiment.json()["id"]}').json()
    assert replay["spec"]["market_snapshot_id"] == saved["id"]
    assert replay["result"]["parameters"] == result["parameters"]
    assert client.post("/api/run", json=dict(spec, market_snapshot_id="csv-"+"0"*64)).status_code == 404
    assert client.post("/api/run", json=dict(spec, module="pricing")).status_code == 422



def test_background_calibration_loads_snapshot_from_database(market_spec):
    saved = import_chain(market_spec)
    with TestClient(app) as service:
        job = service.post("/api/jobs", json={"module": "calibration", "market_snapshot_id": saved["id"]})
        assert job.status_code == 202
        uid = job.json()["id"]
        with service.stream("GET", f"/api/jobs/{uid}/events") as events:
            assert events.status_code == 200
            assert list(events.iter_lines())
        completed = service.get(f"/api/jobs/{uid}").json()
        assert completed["status"] == "succeeded", completed
        assert completed["payload"]["result"]["snapshot"] == saved["id"]
        assert completed["payload"]["result"]["success"]

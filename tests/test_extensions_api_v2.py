"""Endpoints for schedules, multi-curve, the FX smile and exposure with wrong-way CVA."""
import pytest
from fastapi.testclient import TestClient

from backend.app import app

OIS = [dict(months=m, rate=r) for m, r in [(1, .043), (3, .0428), (6, .042), (12, .0405), (24, .0385), (60, .0375),
                                           (120, .0385)]]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "db.sqlite"))
    with TestClient(app) as c:
        yield c


def test_schedule_endpoint(client):
    body = dict(effective="2026-01-15", termination="2028-06-30", months=6, calendars=["us_settlement", "target"])
    r = client.post("/api/rates/schedule", json=body).json()
    assert r["dates"][0] == "2026-01-15" and r["dates"][-1] == "2028-06-30" and len(r["periods"]) == 5
    assert all(p["accrual"] == p["days"]/360 for p in r["periods"])
    bad = client.post("/api/rates/schedule", json=dict(body, termination="2025-01-01"))
    assert bad.status_code == 422


def test_multicurve_endpoint(client):
    body = dict(reference_date="2026-03-16", ois=OIS, deposit=.0455,
                fras=[dict(start_months=3, rate=.0448), dict(start_months=6, rate=.044)],
                swaps=[dict(years=2, rate=.0405), dict(years=5, rate=.0396), dict(years=10, rate=.0406)],
                swap=dict(years=5, fixed_rate=.0396))
    r = client.post("/api/rates/multicurve", json=body).json()
    assert all(abs(row["model"] - row["quote"]) < 1e-12 for row in r["repricing"])
    assert abs(r["swap"]["value"]) < 1e-4 and r["swap"]["single_curve_par_rate"] != r["swap"]["par_rate"]
    assert len(r["grid"]) == 100 and r["grid"][10]["forward_3m"] > r["grid"][10]["ois_forward_3m"]
    weekend = client.post("/api/rates/multicurve", json=dict(body, reference_date="2026-03-15"))
    assert weekend.status_code == 422 and "business day" in weekend.json()["detail"]


def test_smile_endpoint(client):
    body = dict(spot=1.085, years=.75, rate_domestic=.042, rate_foreign=.028, atm_vol=.095, risk_reversal=-.012,
                butterfly=.0035, strangle="market")
    r = client.post("/api/fx/smile", json=body).json()
    assert [p["label"] for p in r["pillars"]] == ["25d put", "ATM DNS", "25d call"]
    assert r["smile_butterfly"] > .0035 and len(r["grid"]) == 41
    vols = [row["vol"] for row in r["grid"] if row["vol"] is not None]
    assert vols[0] > vols[-1]   # negative risk reversal
    concave = client.post("/api/fx/smile", json=dict(body, risk_reversal=-.02, butterfly=-.003, strangle="smile",
                                                      points=201)).json()
    assert all(("unavailable" in row) == (row["vol"] is None) for row in concave["grid"])


@pytest.mark.parametrize("product", ["fx_forward", "payer_swap"])
def test_exposure_endpoint(client, product):
    body = dict(product=product, maturity=5, paths=20_000, spreads=[dict(maturity=5, spread=.012)], rho=.5,
                curve=[dict(kind="deposit", maturity=.5, rate=.033), dict(kind="swap", maturity=2, rate=.037),
                       dict(kind="swap", maturity=10, rate=.04)])
    r = client.post("/api/credit/exposure", json=body)
    assert r.status_code == 200, r.text
    r = r.json()
    assert len(r["profile"]["ee"]) == 21 and r["profile"]["epe"] > 0
    assert r["cva"]["cva"] > 0 and r["cva"]["independent_cva"] > 0 and r["cva"]["rho"] == .5
    if product == "payer_swap":
        bad = client.post("/api/credit/exposure", json=dict(body, maturity=2.5))
        assert bad.status_code == 422 and "whole number" in bad.json()["detail"]


def test_catalog_lists_new_extensions(client):
    names = [e["name"] for e in client.get("/api/models").json()["extensions"]]
    assert names == ["rates", "fx", "credit", "schedule", "multicurve", "fx_smile", "exposure"]

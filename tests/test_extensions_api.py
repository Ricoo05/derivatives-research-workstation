"""HTTP endpoints for the rates, FX and credit extensions."""
import pytest
from fastapi.testclient import TestClient

from backend.app import app

QUOTES = [dict(kind="deposit", maturity=.5, rate=.033), dict(kind="swap", maturity=1, rate=.035),
          dict(kind="swap", maturity=2, rate=.037, frequency=2), dict(kind="swap", maturity=5, rate=.039),
          dict(kind="swap", maturity=10, rate=.04)]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "db.sqlite"))
    with TestClient(app) as c:
        yield c


def test_curve_endpoint_reprices_and_values_instruments(client):
    body = dict(quotes=QUOTES, bond=dict(maturity=4, coupon=.045), swap=dict(maturity=5, fixed_rate=.039),
                cap=dict(maturity=3, strike=.04, vol=.008, model="normal"))
    response = client.post("/api/rates/curve", json=body)
    assert response.status_code == 200, response.text
    r = response.json()
    assert all(abs(row["model"] - row["quote"]) < 1e-10 for row in r["repricing"])
    assert abs(r["swap"]["value"]) < 1e-6 and len(r["swap"]["key_rate_dv01"]) == 5
    assert r["bond"]["price"] > 100 and r["bond"]["modified_duration"] > 3
    assert r["cap"]["cap"] > 0 and r["cap"]["floor"] > 0 and len(r["grid"]["zero"]) == 120
    assert "calendars" in r["limitations"]


def test_curve_endpoint_rejects_bad_input(client):
    duplicate = client.post("/api/rates/curve", json=dict(quotes=[QUOTES[1], QUOTES[1]]))
    assert duplicate.status_code == 422
    black_negative = client.post("/api/rates/curve", json=dict(
        quotes=[dict(kind="swap", maturity=2, rate=-.004)], cap=dict(maturity=2, strike=.001, vol=.3)))
    assert black_negative.status_code == 422 and "normal model" in black_negative.json()["detail"]
    assert client.post("/api/rates/curve", json=dict(quotes=[dict(kind="fra", maturity=1, rate=.03)])).status_code == 422


def test_fx_endpoint(client):
    body = dict(spot=1.085, years=.75, rate_domestic=.042, rate_foreign=.028, vol=.095, strike=1.12,
                convention="premium_adjusted_spot")
    r = client.post("/api/fx/options", json=body).json()
    assert r["delta"] == r["deltas"]["premium_adjusted_spot"] < r["deltas"]["spot"]
    assert set(r["strikes_from_delta"]) == {"spot", "forward", "premium_adjusted_spot", "premium_adjusted_forward"}
    assert r["strikes_from_delta"]["spot"]["call_25"] > r["forward"] > r["strikes_from_delta"]["spot"]["put_25"]


def test_fx_endpoint_reports_unreachable_premium_adjusted_deltas(client):
    body = dict(spot=1., years=10, rate_domestic=.02, rate_foreign=.02, vol=1.5, strike=1.)
    r = client.post("/api/fx/options", json=body).json()
    pa = r["strikes_from_delta"]["premium_adjusted_forward"]
    assert pa["call_25"] is None and "never reaches" in pa["unavailable"]["call_25"]


def test_credit_endpoint_with_cva(client):
    body = dict(rate=.035, quotes=[dict(maturity=1, spread=.006), dict(maturity=5, spread=.012)],
                exposure=dict(times=[0, 1, 2, 3, 4, 5], expected_exposure=[1e6]*6))
    r = client.post("/api/credit/cds", json=body).json()
    assert all(abs(row["par_spread"] - row["quote"]) < 1e-12 for row in r["cds"])
    assert r["cva"]["cva"] > 0 and "wrong-way" in r["cva"]["assumptions"]
    bad = client.post("/api/credit/cds", json=dict(rate=.03, quotes=[dict(maturity=1, spread=.01)],
                                                    exposure=dict(times=[0, 1], expected_exposure=[1.])))
    assert bad.status_code == 422


def test_models_catalog_lists_extensions(client):
    names = [e["name"] for e in client.get("/api/models").json()["extensions"]]
    assert names[:3] == ["rates", "fx", "credit"]

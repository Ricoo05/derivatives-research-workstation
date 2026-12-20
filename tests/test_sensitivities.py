"""Closed-form charm, color and zomma, and Monte Carlo sensitivity estimators."""
from math import exp, log, sqrt

import numpy as np
import pytest
from scipy.stats import norm

from deriv_workstation.analytics import greeks
from deriv_workstation.sensitivities import mc_sensitivities

CASES = [(100, 110, .7, .04, .02, .25), (90, 80, 1.5, .01, .03, .4), (100, 100, .05, 0, 0, .15)]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("call", [True, False])
def test_charm_color_zomma_match_finite_differences(case, call):
    s, k, t, r, q, v = case
    g, h = greeks(s, k, t, r, q, v, call), 1e-5
    def at(**kw):
        args = dict(s=s, k=k, t=t, r=r, q=q, v=v, call=call) | kw
        return greeks(**args)
    assert g["charm"] == pytest.approx(-(at(t=t+h)["delta"]-at(t=t-h)["delta"])/(2*h), rel=1e-6, abs=1e-9)
    assert g["color"] == pytest.approx(-(at(t=t+h)["gamma"]-at(t=t-h)["gamma"])/(2*h), rel=1e-6, abs=1e-9)
    assert g["zomma"] == pytest.approx((at(v=v+h)["gamma"]-at(v=v-h)["gamma"])/(2*h), rel=1e-6, abs=1e-9)


def digital_call(s, k, t, r, q, v):
    w = v*sqrt(t)
    d1 = (log(s/k)+(r-q)*t)/w + w/2
    d2 = d1 - w
    disc = exp(-r*t)
    return dict(price=disc*norm.cdf(d2), delta=disc*norm.pdf(d2)/(s*w),
                gamma=-disc*norm.pdf(d2)*d1/(s*s*w*w), vega=-disc*norm.pdf(d2)*d1/v)


def within(estimate, exact, sigmas=4.5):
    return abs(estimate["value"] - exact) <= sigmas*estimate["standard_error"]


@pytest.mark.parametrize("payoff,call", [("call", True), ("put", False)])
@pytest.mark.parametrize("method", ["pathwise", "likelihood_ratio", "finite_difference"])
def test_vanilla_estimators_agree_with_closed_form(payoff, call, method):
    s, k, t, r, q, v = 100, 105, .8, .03, .01, .22
    exact = greeks(s, k, t, r, q, v, call)
    est = mc_sensitivities(s, k, t, r, q, v, payoff=payoff, method=method, paths=400_000, seed=11)
    for name in ("delta", "vega") + (("gamma",) if method != "pathwise" else ()):
        if method == "finite_difference":
            # O(h^2) bias plus sampling error.
            assert est[name]["value"] == pytest.approx(exact[name], rel=2e-2, abs=5*est[name]["standard_error"])
        else:
            assert within(est[name], exact[name]), (name, est[name], exact[name])
    if method == "pathwise":
        assert est["gamma"] is None and "likelihood-ratio" in est["unavailable"]["gamma"]


def test_pathwise_has_lower_variance_than_likelihood_ratio_for_vanilla_delta():
    args = (100, 100, 1, .02, 0, .2)
    pw = mc_sensitivities(*args, method="pathwise", paths=100_000, seed=3)
    lr = mc_sensitivities(*args, method="likelihood_ratio", paths=100_000, seed=3)
    assert pw["delta"]["standard_error"] < lr["delta"]["standard_error"]


def test_digital_payoffs_use_likelihood_ratio_and_reject_pathwise():
    args = (100, 105, .5, .02, .01, .3)
    exact = digital_call(*args)
    lr = mc_sensitivities(*args, payoff="digital_call", method="likelihood_ratio", paths=600_000, seed=7)
    for name in ("price", "delta", "gamma", "vega"):
        assert within(lr[name], exact[name]), (name, lr[name], exact[name])
    pw = mc_sensitivities(*args, payoff="digital_call", method="pathwise", paths=2_000)
    assert pw["delta"] is None and "discontinuous" in pw["unavailable"]["delta"]


def test_estimates_are_reproducible_and_inputs_validated():
    a = mc_sensitivities(100, 100, 1, 0, 0, .2, seed=9, paths=10_000)
    b = mc_sensitivities(100, 100, 1, 0, 0, .2, seed=9, paths=10_000)
    assert a == b
    for kwargs in (dict(method="adjoint"), dict(payoff="barrier"), dict(paths=10), dict(bump=1.)):
        with pytest.raises(ValueError):
            mc_sensitivities(100, 100, 1, 0, 0, .2, **kwargs)
    assert np.isfinite(mc_sensitivities(100, 100, 1, 0, 0, .2, antithetic=False, paths=2_001)["price"]["value"])


@pytest.mark.parametrize("call", [True, False])
def test_digital_closed_form_matches_finite_differences(call):
    from deriv_workstation.sensitivities import digital_greeks
    args, h = (100, 105, .5, .02, .01, .3), 1e-4
    g = digital_greeks(*args, call)
    def at(i, dx):
        a = list(args); a[i] += dx
        return digital_greeks(*a, call)
    assert g["delta"] == pytest.approx((at(0, h)["price"]-at(0, -h)["price"])/(2*h), rel=1e-6)
    assert g["gamma"] == pytest.approx((at(0, h)["delta"]-at(0, -h)["delta"])/(2*h), rel=1e-5)
    assert g["vega"] == pytest.approx((at(5, h)["price"]-at(5, -h)["price"])/(2*h), rel=1e-6)
    assert digital_greeks(*args, True)["price"] + digital_greeks(*args, False)["price"] == pytest.approx(exp(-.02*.5))


def test_pricing_api_reports_mc_greeks_with_reference(tmp_path, monkeypatch):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "db.sqlite"))
    from fastapi.testclient import TestClient
    from backend.app import app
    with TestClient(app) as client:
        for payoff, method in (("vanilla", "pathwise"), ("digital", "likelihood_ratio")):
            body = {"module": "pricing", "settings": {"call": False, "paths": 4096, "mc_sensitivities":
                    {"method": method, "payoff": payoff, "paths": 200_000}}}
            response = client.post("/api/run", json=body)
            assert response.status_code == 200, response.text
            mc = response.json()["result"]["mc_sensitivities"]
            assert mc["payoff"] == ("put" if payoff == "vanilla" else "digital_put")
            assert abs(mc["delta"]["value"] - mc["reference"]["delta"]) <= 5*mc["delta"]["standard_error"]
        american = {"module": "pricing", "settings": {"exercise_style": "american",
                                                      "mc_sensitivities": {"method": "pathwise"}}}
        assert client.post("/api/run", json=american).status_code == 422

"""Calibration objectives, optimizers, multi-start, holdout and diagnostics."""
import numpy as np
import pytest

from deriv_workstation.calibration import diagnostics, fit, starting_points
from deriv_workstation.heston import HESTON_NAMES, calibrate, surface

S, R, Q = 100., .03, .01
STRIKES = S*np.linspace(.82, 1.18, 9)
TENORS = np.array([.25, .5, 1., 2.])
TRUE = (2., .04, .35, -.65, .05)
INITIAL = (1.5, .06, .4, -.4, .035)


@pytest.fixture(scope="module")
def clean():
    return np.array(surface(S, STRIKES, TENORS, R, Q, TRUE)["prices"])


def test_default_fit_recovers_parameters_and_reports_diagnostics(clean):
    result = calibrate(S, STRIKES, TENORS, R, Q, clean, INITIAL)
    assert result["success"] and result["rank"] == 5 and result["rmse"] < 1e-5
    np.testing.assert_allclose(result["parameters"], TRUE, rtol=1e-3, atol=1e-4)
    assert result["parameter_names"] == list(HESTON_NAMES)
    assert result["objective"] == "price" and result["method"] == "trf" and result["starts"] is None
    assert result["feller"]["satisfied"] == (2*2*.04 >= .35**2)
    assert len(result["correlation"]) == 5 and result["degrees_of_freedom"] == clean.size - 5
    assert result["out_of_sample_rmse"] is None and result["holdout_count"] == 0


@pytest.mark.parametrize("kwargs", [dict(objective="vega"), dict(objective="implied_vol"), dict(method="lm"),
                                    dict(starts=3)])
def test_objectives_and_optimizers_recover_clean_parameters(clean, kwargs):
    result = calibrate(S, STRIKES, TENORS, R, Q, clean, INITIAL, **kwargs)
    assert result["success"], result["message"]
    np.testing.assert_allclose(result["parameters"], TRUE, rtol=2e-3, atol=2e-4)
    if "starts" in kwargs:
        assert len(result["starts"]) == 3
        assert min(a["cost"] for a in result["starts"]) == pytest.approx(
            .5*sum(e*e for e in np.ravel(result["residuals"])), rel=.5, abs=1e-10)


def test_noise_gives_positive_standard_errors_and_holdout_reports_out_of_sample(clean):
    rng = np.random.default_rng(5)
    noisy = np.clip(clean + rng.normal(0, .01, clean.shape), 0, None)
    holdout = np.zeros(clean.shape, bool)
    holdout[:, 1::3] = True
    spreads = np.full(clean.shape, .02)
    result = calibrate(S, STRIKES, TENORS, R, Q, noisy, INITIAL, holdout=holdout, spreads=spreads)
    assert result["holdout_count"] == holdout.sum()
    assert result["out_of_sample_rmse"] is not None and result["out_of_sample_rmse"] > 0
    assert all(e > 0 for e in result["standard_errors"])
    assert result["degrees_of_freedom"] == (~holdout).sum() - 5


def test_calibration_validates_options(clean):
    with pytest.raises(ValueError, match="objective"):
        calibrate(S, STRIKES, TENORS, R, Q, clean, INITIAL, objective="huber")
    with pytest.raises(ValueError, match="optimizer"):
        calibrate(S, STRIKES, TENORS, R, Q, clean, INITIAL, method="bfgs")
    with pytest.raises(ValueError, match="spreads"):
        calibrate(S, STRIKES, TENORS, R, Q, clean, INITIAL, spreads=np.zeros(clean.shape))
    with pytest.raises(ValueError, match="Holdout"):
        calibrate(S, STRIKES, TENORS, R, Q, clean, INITIAL, holdout=np.zeros(3, bool))
    with pytest.raises(ValueError, match="five independent"):
        calibrate(S, STRIKES, TENORS, R, Q, clean, INITIAL, holdout=np.ones(clean.shape, bool))


def test_diagnostics_flag_unidentified_directions():
    # Parameters 1 and 2 enter only through their sum.
    x0 = np.linspace(0, 1, 20)
    def residual(p):
        return (p[0] + (p[1] + p[2])*x0) - (1 + 2*x0)
    lower, upper = np.full(3, -5.), np.full(3, 5.)
    found = fit(residual, [0., 0., 0.], lower, upper)
    report = diagnostics(residual, found.parameters, lower, upper, ["a", "b", "c"])
    assert report["rank"] == 2 and report["condition"] is None
    assert {"b", "c"} <= set(report["weakly_identified"])


def test_linear_standard_errors_match_ordinary_least_squares():
    rng = np.random.default_rng(1)
    x0 = np.linspace(0, 1, 50)
    y = 2 + 3*x0 + rng.normal(0, .1, x0.size)
    def residual(p):
        return p[0] + p[1]*x0 - y
    lower, upper = np.array([-10., -10.]), np.array([10., 10.])
    for method in ("trf", "lm", "lbfgsb", "nelder_mead"):
        found = fit(residual, [0., 0.], lower, upper, method=method, max_evaluations=2000)
        np.testing.assert_allclose(found.parameters, np.polyfit(x0, y, 1)[::-1], atol=1e-4)
    X = np.column_stack([np.ones_like(x0), x0])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    sigma2 = np.sum((X@beta - y)**2)/(x0.size - 2)
    expected = np.sqrt(np.diag(sigma2*np.linalg.inv(X.T@X)))
    report = diagnostics(residual, beta, lower, upper, ["a", "b"])
    np.testing.assert_allclose(report["standard_errors"], expected, rtol=1e-5)


def test_starting_points_are_reproducible_and_inside_the_box():
    lower, upper = np.zeros(3), np.ones(3)
    first = starting_points([.5, .5, .5], lower, upper, 6, seed=3)
    again = starting_points([.5, .5, .5], lower, upper, 6, seed=3)
    assert len(first) == 6 and np.array_equal(np.array(first), np.array(again))
    assert all(np.all((p > 0) & (p < 1)) for p in first[1:])
    with pytest.raises(ValueError):
        starting_points([.5]*3, lower, upper, 0, seed=0)


def test_api_exposes_heston_calibration_options(tmp_path, monkeypatch):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "db.sqlite"))
    from fastapi.testclient import TestClient
    from backend.app import app
    with TestClient(app) as client:
        catalog = client.get("/api/models").json()["calibration"][0]
        assert "implied_vol" in catalog["objectives"] and "nelder_mead" in catalog["optimizers"]
        settings = {"heston_calibration": {"objective": "vega", "method": "lm", "starts": 2, "holdout_every": 3}}
        body = client.post("/api/run", json={"module": "calibration", "settings": settings})
        assert body.status_code == 200, body.text
        result = body.json()["result"]
        assert result["objective"] == "vega" and result["method"] == "lm" and len(result["starts"]) == 2
        assert result["holdout_count"] > 0 and result["out_of_sample_rmse"] is not None
        bad = client.post("/api/run", json={"module": "calibration",
                                            "settings": {"heston_calibration": {"starts": 99}}})
        assert bad.status_code == 422

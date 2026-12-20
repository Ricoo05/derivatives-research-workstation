import json
from contextlib import closing

import pytest
from fastapi.testclient import TestClient
from backend.app import app, db
from deriv_workstation.processes import paths
client=TestClient(app)

@pytest.mark.parametrize("module",["workbench","pricing","surface","calibration","risk","scenario","hedging"])
def test_live_endpoint_contracts(module):
    result=client.post("/api/run",json={"module":module,"settings":{"seed":94}})
    assert result.status_code==200,result.text
    assert result.json()["spec"]["settings"]["seed"]==94
    assert result.json()["seconds"]>0

@pytest.mark.parametrize("settings",[{"spot":0},{"seed":-1},{"paths":1025},{"steps":99999},{"rate":"NaN"},{"snapshot":"unknown"}])
def test_bounds(settings):
    assert client.post("/api/run",json={"settings":settings}).status_code==422

def test_rejected_scenario():
    assert client.post("/api/run",json={"module":"scenario","settings":{"vol":.1,"vol_shock":-.2}}).status_code==422


def test_workbench_qem_provenance_and_replay(monkeypatch, tmp_path):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "experiments.db"))
    settings = {"seed": 94, "steps": 16, "paths": 1024, "heston_scheme": "qe_m"}
    spec = {"module": "workbench", "settings": settings}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["simulation_scheme"] == "qe_m"
    spot, variance = paths(
        100, 1., .035, .012, .2, 16, 1024, 94, params=(2., .04, .35, -.65, .05), scheme="qe_m",
    )
    assert result["paths"] == spot[:, :12].T.tolist()
    assert result["variance"] == variance[:, :12].T.tolist()
    saved = client.post("/api/experiments", json=spec)
    assert saved.status_code == 201
    restored = client.get("/api/experiments/" + saved.json()["id"]).json()
    assert restored["spec"]["settings"]["heston_scheme"] == "qe_m"
    assert restored["result"] == client.post("/api/run", json=restored["spec"]).json()["result"] == result

    gbm = client.post("/api/run", json={"module": "workbench", "settings": {**settings, "model": "GBM"}})
    assert gbm.json()["result"]["simulation_scheme"] == "exact"
    assert client.post("/api/run", json={"settings": {"heston_scheme": "unknown"}}).status_code == 422


def test_legacy_workbench_replay(monkeypatch, tmp_path):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "experiments.db"))
    spec = {"module": "workbench", "settings": {"steps": 16, "paths": 1024}}
    old = client.post("/api/run", json=spec).json()
    assert old["spec"]["settings"].pop("heston_scheme") == "full_truncation"
    assert old["result"].pop("simulation_scheme") == "full_truncation"
    with closing(db()) as con, con:
        con.execute("INSERT INTO experiments VALUES(?,?,?)", ("legacy", "2025-01-01", json.dumps(old)))
    restored = client.get("/api/experiments/legacy").json()
    assert restored == old
    replay = client.post("/api/run", json=restored["spec"]).json()["result"]
    assert replay.pop("simulation_scheme") == "full_truncation"
    assert replay == old["result"]


def test_american_pricing(monkeypatch, tmp_path):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "experiments.db"))
    spec = {"module": "pricing", "settings": {"exercise_style": "american", "call": False, "rate": .05, "dividend": 0}}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200, response.text
    payload = response.json()
    result = payload["result"]
    assert payload["engine"] == "SciPy finite differences"
    assert result["exercise_style"] == "american"
    assert result["value"] == pytest.approx(6.090458, abs=.005)
    assert result["value"] > result["european_reference"] > result["intrinsic"]
    assert result["value"] == result["grid_refinement"][-1]["value"]
    assert "mc" not in result and "greeks" not in result
    assert "lsm" not in result
    saved = client.post("/api/experiments", json=spec)
    assert saved.status_code == 201
    restored = client.get("/api/experiments/" + saved.json()["id"]).json()
    assert restored["spec"] == payload["spec"]
    assert restored["result"] == result

    # Replaying a PDE-only experiment without the new field keeps its result.
    restored["spec"]["settings"].pop("american_mc")
    replay = client.post("/api/run", json=restored["spec"])
    assert replay.json()["result"] == result


def test_american_mc_comparison(monkeypatch, tmp_path):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "experiments.db"))
    spec = {"module": "pricing", "settings": {
        "exercise_style": "american", "call": False, "rate": .05, "dividend": 0,
        "american_mc": {"valuation_paths": 32768},
    }}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200, response.text
    payload = response.json()
    comparison = payload["result"]["lsm"]
    assert comparison["exercise_steps"] == 50
    assert comparison["training_paths"] == comparison["valuation_paths"] == 32768
    low, high = comparison["confidence_interval"]
    assert low < comparison["value"] < high
    assert abs(comparison["value"] - 6.078488) < 4 * comparison["standard_error"] + .02
    assert payload["result"]["value"] == pytest.approx(6.0881054)

    saved = client.post("/api/experiments", json=spec)
    assert saved.status_code == 201
    restored = client.get("/api/experiments/" + saved.json()["id"]).json()
    assert restored["result"] == payload["result"]
    assert client.post("/api/run", json=restored["spec"]).json()["result"] == payload["result"]


@pytest.mark.parametrize("settings", [{"steps": 129}, {"training_paths": 65537}, {"valuation_paths": 1000001}])
def test_american_mc_workload_bounds(settings):
    assert client.post("/api/run", json={"module": "pricing", "settings": {
        "exercise_style": "american", "american_mc": settings,
    }}).status_code == 422


def test_legacy_european_replay(monkeypatch, tmp_path):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "experiments.db"))
    spec = {"module": "pricing", "settings": {"call": False, "paths": 1024}}
    old = client.post("/api/run", json=spec).json()
    assert old["spec"]["settings"].pop("exercise_style") == "european"
    assert old["spec"]["settings"].pop("fft") is None
    with closing(db()) as con, con:
        con.execute("INSERT INTO experiments VALUES(?,?,?)", ("legacy", "2025-01-01", json.dumps(old)))
    loaded = client.get("/api/experiments/legacy").json()
    assert loaded == old
    replay = client.post("/api/run", json=loaded["spec"]).json()
    assert replay["spec"]["settings"]["exercise_style"] == "european"
    assert replay["result"] == old["result"]


@pytest.mark.parametrize("model", ["BSM", "Heston", "Merton"])
def test_fft_pricing_comparison(model, monkeypatch, tmp_path):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "experiments.db"))
    spec = {"module": "pricing", "settings": {"call": False, "paths": 1024, "fft": {
        "model": model, "points": 8192, "damping": .5,
    }}}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    comparison = result["fft"]
    assert comparison["model"] == model
    assert len(comparison["strikes"]) == len(comparison["prices"]) == 41
    assert comparison["strikes"][20] == 100
    assert comparison["max_reference_difference"] < .00002
    center = comparison["reference"][20]
    assert (center == result["analytical"]) if model == "BSM" else (abs(center - result["analytical"]) > .01)
    saved = client.post("/api/experiments", json=spec)
    assert saved.status_code == 201
    restored = client.get("/api/experiments/" + saved.json()["id"]).json()
    assert restored["result"] == result
    assert client.post("/api/run", json=restored["spec"]).json()["result"] == result


def test_workbench_merton_paths_and_replay(monkeypatch, tmp_path):
    from deriv_workstation.merton import MertonJumps

    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "experiments.db"))
    parameters = {"jump_intensity": 1.4, "mean_log_jump": -.2, "jump_vol": .35}
    spec = {"module": "workbench", "settings": {"model": "Merton", "steps": 16, "paths": 1024, **parameters}}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["simulation_scheme"] == "exact"
    spots, variance = paths(
        100, 1., .035, .012, .2, 16, 1024, 42, "Merton", MertonJumps(1.4, -.2, .35),
    )
    assert result["paths"] == spots[:, :12].T.tolist()
    assert result["variance"] == variance[:, :12].T.tolist()
    saved = client.post("/api/experiments", json=spec)
    assert saved.status_code == 201
    restored = client.get("/api/experiments/" + saved.json()["id"]).json()
    assert restored["result"] == result
    assert client.post("/api/run", json=restored["spec"]).json()["result"] == result
    assert client.post("/api/run", json={"settings": {"jump_intensity": -1}}).status_code == 422


def test_basket_matches_quadrature_and_replays(monkeypatch, tmp_path):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "experiments.db"))
    spec = {"module": "basket", "settings": {"rate": .04, "strike": 102, "years": 1.25}}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["engine"] == "NumPy basket simulation"
    result = payload["result"]
    assert result["correlation_rank"] == 2
    assert len(result["spot_paths"]) == 2 and len(result["times"]) == 65
    estimate = result["estimate"]
    assert abs(estimate["value"] - 13.422881019595344) < 5*estimate["standard_error"]
    assert estimate["standard_error"] < estimate["raw_standard_error"]
    saved = client.post("/api/experiments", json=spec)
    assert saved.status_code == 201
    restored = client.get("/api/experiments/" + saved.json()["id"]).json()
    assert restored["result"] == result
    assert client.post("/api/run", json=restored["spec"]).json()["result"] == result


def test_basket_rejects_indefinite_and_accepts_singular_correlation():
    assets = [
        {"spot": 100, "dividend": .01, "vol": .2, "quantity": .4},
        {"spot": 105, "dividend": .02, "vol": .3, "quantity": .4},
        {"spot": 110, "dividend": .01, "vol": .2, "quantity": .2},
    ]
    spec = {"module": "basket", "settings": {"paths": 1024, "basket": {
        "assets": assets, "correlation": [[1, .8, .8], [.8, 1, -.8], [.8, -.8, 1]],
    }}}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 422 and "semidefinite" in response.json()["detail"]
    spec["settings"]["basket"]["correlation"] = [[1, 1, 1]]*3
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200 and response.json()["result"]["correlation_rank"] == 1


@pytest.mark.parametrize("module", ["pricing", "basket", "asian"])
def test_sobol_api_comparisons(module, monkeypatch, tmp_path):
    import numpy as np

    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "experiments.db"))
    config = {"points_per_scramble": 4096, "scrambles": 16}
    settings = {"rate": .05, "dividend": .01, "paths": 1024, "sobol": config,
                "asian": {"fixings": 2, "bridge": False, "sobol": config}}
    spec = {"module": module, "settings": settings}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    estimate = result["sobol"]
    assert estimate["valuation_paths"] == 65536 and len(estimate["replicate_values"]) == 16
    assert estimate["standard_error"] == pytest.approx(np.std(estimate["replicate_values"], ddof=1)/4)
    assert estimate["confidence_interval"][0] < estimate["value"] < estimate["confidence_interval"][1]
    if module == "asian":
        assert result["fixing_times"] == [.5, 1.] and not result["bridge"]
        assert response.json()["engine"] == "SciPy scrambled Sobol"
    if module == "pricing":
        assert abs(estimate["value"]-result["analytical"]) < 5*estimate["standard_error"]
    saved = client.post("/api/experiments", json=spec)
    assert saved.status_code == 201
    restored = client.get("/api/experiments/" + saved.json()["id"]).json()
    assert restored["result"] == result
    assert client.post("/api/run", json=restored["spec"]).json()["result"] == result


def test_rejects_unsupported_sobol_points():
    response = client.post("/api/run", json={"module": "pricing", "settings": {
        "sobol": {"points_per_scramble": 3000},
    }})
    assert response.status_code == 422


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_barrier_published_case_and_replay(mode, monkeypatch, tmp_path):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "experiments.db"))
    spec = {"module": "barrier", "settings": {
        "years": .2, "rate": .1, "dividend": 0., "vol": .3, "paths": 65536,
        "barrier": {"level": 97, "direction": "down", "monitoring": mode, "dates": 50},
    }}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["continuous"]["knock_out"] == pytest.approx(3.060, abs=.0006)
    simulation = result["simulation"]
    assert simulation["observations"] == 32768
    assert simulation["monitoring"] == mode
    assert simulation["knock_out"]["confidence_interval"]
    if mode == "discrete":
        assert len(result["monitoring_times"]) == 50 and result["monitoring_times"][-1] == .2
        target = 3.834
    else:
        assert result["monitoring_times"] is None
        target = result["continuous"]["knock_out"]
    estimate = simulation["knock_out"]
    assert abs(estimate["value"]-target) < 5*estimate["standard_error"]+.001
    saved = client.post("/api/experiments", json=spec)
    assert saved.status_code == 201
    restored = client.get("/api/experiments/" + saved.json()["id"]).json()
    assert restored["result"] == result
    assert client.post("/api/run", json=restored["spec"]).json()["result"] == result


def test_barrier_rejects_invalid_date_count_and_keeps_initial_touch():
    barrier = {"level": 100, "direction": "up", "monitoring": "discrete", "dates": 253}
    spec = {"module": "barrier", "settings": {"barrier": barrier}}
    assert client.post("/api/run", json=spec).status_code == 422
    barrier["dates"] = 4
    payload = client.post("/api/run", json=spec).json()["result"]
    assert payload["simulation"]["knock_out"]["value"] == 0
    assert payload["simulation"]["paths"] == 0
    assert payload["continuous"]["knock_in"] == payload["continuous"]["vanilla"]



@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_lookback_published_case_and_replay(mode, monkeypatch, tmp_path):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "experiments.db"))
    terms = {"strike_type": "floating", "prior_extremum": 110, "monitoring": mode, "dates": 40}
    spec = {"module": "lookback", "settings": {
        "years": .5, "rate": .1, "dividend": 0., "vol": .3, "call": False,
        "paths": 65536, "lookback": terms,
    }}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["continuous"] == pytest.approx(16.84677, abs=.00001)
    assert result["strike_type"] == "floating"
    assert result["extremum"] == "maximum"
    assert result["prior_extremum"] == 110
    simulation = result["simulation"]
    assert simulation["observations"] == 32768
    assert simulation["monitoring"] == mode
    assert simulation["mean_extremum"] > 110
    low, high = simulation["confidence_interval"]
    assert low < simulation["value"] < high
    if mode == "discrete":
        assert len(result["monitoring_times"]) == 40
        assert result["monitoring_times"][0] == pytest.approx(.0125)
        assert result["monitoring_times"][-1] == .5
        target = 15.34459
    else:
        assert result["monitoring_times"] is None
        target = result["continuous"]
    assert abs(simulation["value"] - target) < 5 * simulation["standard_error"]
    saved = client.post("/api/experiments", json=spec)
    assert saved.status_code == 201
    restored = client.get("/api/experiments/" + saved.json()["id"]).json()
    assert restored["spec"]["settings"]["lookback"] == terms
    assert restored["result"] == result
    assert client.post("/api/run", json=restored["spec"]).json()["result"] == result


def test_lookback_validates_extremum_for_payoff_type():
    spec = {"module": "lookback", "settings": {
        "spot": 100, "strike": 105, "call": True, "lookback": {"prior_extremum": 110},
    }}
    assert client.post("/api/run", json=spec).status_code == 422
    spec["settings"]["lookback"] = {"strike_type": "fixed"}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["extremum"] == "maximum"
    assert result["prior_extremum"] == 100
    spec["settings"]["strike"] = 110
    repriced = client.post("/api/run", json=spec)
    assert repriced.status_code == 200, repriced.text
    assert repriced.json()["result"]["continuous"] < result["continuous"]



def test_sabr_calibration_snapshot_and_replay(monkeypatch, tmp_path):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "experiments.db"))
    terms = {"beta": .5, "initial_atm_scale": .28, "initial_nu": .6, "initial_rho": -.1}
    spec = {"module": "calibration", "settings": {"sabr_calibration": terms}}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200, response.text
    bundle = response.json()
    result = bundle["result"]
    assert "SABR" in bundle["engine"]
    assert result["snapshot"] == "SYN-SABR-01"
    assert result["forward"] == 100 and result["maturity"] == 1
    assert result["success"] and result["rank"] == 3
    assert result["parameters"]["beta"] == .5
    assert result["initial"]["alpha"] == pytest.approx(2.8)
    assert 0.00008 < result["rmse"] < 0.0002
    assert len(result["strikes"]) == 13
    assert result["residuals"] == pytest.approx([
        fitted - observed for fitted, observed in zip(
            result["fitted_volatilities"], result["observed_volatilities"], strict=True,
        )
    ])
    saved = client.post("/api/experiments", json=spec)
    assert saved.status_code == 201
    restored = client.get("/api/experiments/" + saved.json()["id"]).json()
    assert restored["spec"]["settings"]["sabr_calibration"] == terms
    assert restored["result"] == result
    assert client.post("/api/run", json=restored["spec"]).json()["result"] == result

    spec["settings"]["sabr_calibration"] = {**terms, "beta": .65}
    updated = client.post("/api/run", json=spec).json()["result"]
    assert updated["parameters"]["beta"] == .65
    assert updated["observed_volatilities"] == result["observed_volatilities"]
    assert updated["fitted_volatilities"] != result["fitted_volatilities"]

    spec["settings"]["sabr_calibration"] = {**terms, "beta": .1, "initial_atm_scale": 5.}
    assert client.post("/api/run", json=spec).status_code == 200

    spec["settings"]["sabr_calibration"] = {**terms, "beta": 1.01}
    assert client.post("/api/run", json=spec).status_code == 422



@pytest.mark.parametrize("quote_set, snapshot_id", [("reference", "SYN-SSVI-01"), ("distorted", "SYN-SSVI-02")])
def test_ssvi_surface_quote_diagnostics_and_replay(quote_set, snapshot_id, monkeypatch, tmp_path):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "experiments.db"))
    spec = {"module": "surface", "settings": {"ssvi_quotes": quote_set}}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200, response.text
    bundle = response.json()
    result = bundle["result"]
    assert "SSVI" in bundle["engine"]
    assert result["snapshot"] == snapshot_id
    assert result["success"] and result["rank"] == 2
    assert all(count == 0 for count in result["fitted_checks"].values())
    assert len(result["plot_tenors"]) == 9 and .75 in result["plot_tenors"]
    assert result["plot_vol"][result["plot_tenors"].index(1.)] == result["fitted_volatilities"][2]
    assert len(result["log_moneyness"]) == 13 and result["log_moneyness"][6] == 0
    if quote_set == "reference":
        assert all(count == 0 for count in result["observed_checks"].values())
        assert result["rmse"] < 1e-12
    else:
        assert result["observed_checks"]["calendar_violations"] == 1
        assert result["observed_checks"]["convexity_violations"] == 3
        assert result["rmse"] > .005
        assert result["residuals"][1][7] < -.04

    saved = client.post("/api/experiments", json=spec)
    assert saved.status_code == 201
    restored = client.get("/api/experiments/" + saved.json()["id"]).json()
    assert restored["spec"]["settings"]["ssvi_quotes"] == quote_set
    assert restored["result"] == result
    assert client.post("/api/run", json=restored["spec"]).json()["result"] == result



def test_paired_hedging_experiment_replays(monkeypatch, tmp_path):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "experiments.db"))
    config = {"base_intervals": 3, "paths": 256}
    settings = {"hedge_comparison": config, "costs": 5, "confidence": .975,
                "jump_intensity": .8, "mean_log_jump": -.22, "jump_vol": .28}
    spec = {"module": "hedging", "settings": settings}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200, response.text
    bundle = response.json()
    result = bundle["result"]
    assert "Paired" in bundle["engine"]
    assert result["paths"] == 256 and result["confidence"] == .975
    assert result["proxy_vol"] > .2
    assert [run["steps"] for run in result["runs"]] == [3, 12, 48]
    for run in result["runs"]:
        assert len(run["trace"]) == run["steps"]+1
        assert run["trace"][-1]["shares"] == [0, 0]
        assert run["matched"]["mean_cost"] > 0 and run["proxy"]["loss_es"] >= run["proxy"]["loss_var"]
    saved = client.post("/api/experiments", json=spec)
    assert saved.status_code == 201
    restored = client.get("/api/experiments/" + saved.json()["id"]).json()
    assert restored["spec"]["settings"]["hedge_comparison"] == config
    assert restored["result"] == result
    assert client.post("/api/run", json=restored["spec"]).json()["result"] == result
    config["paths"] = 16385
    assert client.post("/api/run", json=spec).status_code == 422



def test_greek_hedges_save_and_replay(monkeypatch, tmp_path):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "experiments.db"))
    config = {"paths": 256, "stock_half_spread_bps": 3, "slippage_bps": 2}
    spec = {"module": "hedging", "settings": {"steps": 12, "greek_hedge": config}}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200, response.text
    bundle = response.json()
    result = bundle["result"]
    assert "QE-M" in bundle["engine"]
    assert result["paths"] == 256 and len(result["trace"]) == 13
    assert [option["years"] for option in result["hedge_options"]] == [1.35, 2.]
    assert result["trace"][-1]["positions"] == [[0, 0, 0]] * 4
    assert abs(result["trace"][0]["vega"][3]) < 1e-12
    assert result["strategies"]["delta_vega"]["mean_slippage"] > 0
    saved = client.post("/api/experiments", json=spec)
    assert saved.status_code == 201
    restored = client.get("/api/experiments/" + saved.json()["id"]).json()
    assert restored["result"] == result
    assert restored["spec"]["settings"]["greek_hedge"]["stock_half_spread_bps"] == 3
    assert client.post("/api/run", json=restored["spec"]).json()["result"] == result

    config["far_extension"] = .35
    rejected = client.post("/api/run", json=spec)
    assert rejected.status_code == 422 and "distinctly ordered" in rejected.json()["detail"]



def test_risk_backtest_reuses_fixed_tape_and_replays(monkeypatch, tmp_path):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "experiments.db"))
    spec = {"module": "risk", "settings": {"risk_backtest": {"window": 60, "observations": 60}}}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["snapshot"] == "SYN-EQ-BT-01" and result["day_indices"] == list(range(696, 756))
    assert len(result["methods"]) == 4 and result["stress_start"] == 708
    for forecast in result["methods"].values():
        hits = [i for i, (actual, predicted) in enumerate(zip(result["losses"], forecast["var"], strict=True))
                if actual > predicted]
        assert hits == forecast["coverage"]["exception_indices"]
    saved = client.post("/api/experiments", json=spec)
    assert saved.status_code == 201
    restored = client.get("/api/experiments/" + saved.json()["id"]).json()
    assert restored["result"] == result
    assert client.post("/api/run", json=restored["spec"]).json()["result"] == result

    spec["settings"]["risk_backtest"]["observations"] = 100
    expanded = client.post("/api/run", json=spec).json()["result"]
    assert expanded["day_indices"][-60:] == result["day_indices"]
    assert expanded["losses"][-60:] == pytest.approx(result["losses"], abs=1e-11)



def test_multifactor_stress_matrix_and_replay(monkeypatch, tmp_path):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "experiments.db"))
    cases = [
        {"name": "Joint", "spot_pct": -10, "vol_points": 6, "rate_bps": -125},
        {"name": "Rates", "rate_bps": 50},
    ]
    spec = {"module": "scenario", "settings": {"stress_matrix": cases}}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    joint, rate = result["scenarios"]
    assert (joint["spot"], joint["volatility"], joint["rate"]) == pytest.approx((90., .26, .0225))
    assert sum(joint["factor_contribution"]) == pytest.approx(joint["pnl"])
    assert sum(row["pnl"] for row in joint["instruments"]) == pytest.approx(joint["pnl"])
    assert rate["factor_contribution"] == pytest.approx([0., 0., rate["pnl"]])
    saved = client.post("/api/experiments", json=spec)
    assert saved.status_code == 201
    restored = client.get("/api/experiments/" + saved.json()["id"]).json()
    assert restored["result"] == result
    assert client.post("/api/run", json=restored["spec"]).json()["result"] == result
    cases[0]["vol_points"] = -21
    assert client.post("/api/run", json=spec).status_code == 422



def test_multiasset_risk_experiment_replays(monkeypatch, tmp_path):
    monkeypatch.setenv("DERIVWS_DB", str(tmp_path / "experiments.db"))
    config = {"method": "ewma", "shrinkage": .2, "positions": [
        {"asset": 0, "strike": 100, "years": 1, "quantity": 10},
        {"asset": 2, "strike": 125, "years": .5, "call": False, "quantity": -3},
    ]}
    spec = {"module": "risk", "settings": {"days": 5, "multiasset_risk": config}}
    response = client.post("/api/run", json=spec)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["snapshot"] == "SYN-MULTI-01" and result["rank"] == 3 and result["days"] == 5
    assert len(result["losses"]) == 8192 and result["es"] >= result["var"]
    assert sum(row["component_es"] for row in result["assets"]) == pytest.approx(result["es"])
    assert result["assets"][1]["gross_npv_share"] == 0
    saved = client.post("/api/experiments", json=spec)
    assert saved.status_code == 201
    restored = client.get("/api/experiments/" + saved.json()["id"]).json()
    assert restored["result"] == result
    assert restored["spec"]["settings"]["multiasset_risk"]["method"] == "ewma"
    assert client.post("/api/run", json=restored["spec"]).json()["result"] == result


def test_models_catalog_matches_request_contract():
    catalog = client.get("/api/models").json()
    schema = client.get("/openapi.json").json()["components"]["schemas"]
    assert catalog["modules"] == schema["Run"]["properties"]["module"]["enum"]
    assert catalog["simulation"] == schema["Settings"]["properties"]["model"]["enum"]
    assert catalog["european_fft"] == schema["FFTSettings"]["properties"]["model"]["enum"]
    assert any(row["model"] == "Heston" and "Imported user data" in row["snapshots"]
               for row in catalog["calibration"])

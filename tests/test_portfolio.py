import numpy as np
import pytest

from deriv_workstation.portfolio import EquityRiskAsset, es_components, estimate_covariance, multiasset_portfolio_risk
from deriv_workstation.risk import tail


ASSETS = (EquityRiskAsset("A", 100., .01, .21), EquityRiskAsset("B", 90., .02, .32))
POSITIONS = [
    dict(asset=0, strike=100., years=.75, call=True, quantity=3),
    dict(asset=1, strike=95., years=1.1, call=False, quantity=-5),
    dict(asset=0, strike=93., years=.8, call=False, quantity=2),
]


def test_covariance_estimators_recover_cross_moments_and_shrink_off_diagonal():
    returns = np.array([[.03, -.024], [.01, .013], [-.012, .006], [.025, -.017]])
    np.testing.assert_allclose(estimate_covariance(returns), np.cov(returns.T), rtol=1e-14)
    raw = estimate_covariance(returns, method="ewma", decay=.8)
    expected = sum(.8**(3-i)*np.outer(row, row) for i, row in enumerate(returns))/sum(.8**i for i in range(4))
    np.testing.assert_allclose(raw, expected, rtol=1e-14)
    shrunk = estimate_covariance(returns, method="ewma", decay=.8, shrinkage=.25)
    np.testing.assert_allclose(np.diag(shrunk), np.diag(raw))
    assert shrunk[0, 1] == pytest.approx(.75*raw[0, 1])


def test_fractional_expected_shortfall_boundaries_share_ties_symmetrically():
    losses = np.array([[4., 1.], [1., 4.], [1., 0.], [8., 2.]])
    var, es, contributions = es_components(losses, .625)
    assert var == 5. and es == pytest.approx((10+.5*5)/1.5)
    np.testing.assert_allclose(contributions, (losses[3]+.25*losses[:2].sum(axis=0))/1.5)
    assert (var, es) == tail(losses.sum(axis=1), .625)
    assert es == pytest.approx(contributions.sum())
    _, _, shuffled = es_components(losses[[1, 2, 3, 0]], .625)
    np.testing.assert_allclose(contributions, shuffled)


def test_multiasset_risk_reconciles_components_and_groups_and_is_reproducible():
    tape = np.random.default_rng(12).multivariate_normal([0., 0.], [[.0004, -.0001], [-.0001, .0007]], size=252)
    options = dict(days=5, paths=4096, confidence=.975, method="ewma", shrinkage=.10)
    study = multiasset_portfolio_risk(ASSETS, .035, POSITIONS, tape, **options)
    assert study == multiasset_portfolio_risk(ASSETS, .035, POSITIONS, tape, **options)
    assert study["rank"] == 2 and study["correlation"][0][1] < 0
    assert sum(row["component_es"] for row in study["rows"]) == pytest.approx(study["es"])
    assert sum(row["component_es"] for row in study["assets"]) == pytest.approx(study["es"])
    assert sum(row["gross_npv_share"] for row in study["assets"]) == pytest.approx(1.)
    without_b = multiasset_portfolio_risk(ASSETS, .035, [POSITIONS[0], POSITIONS[2]], tape, **options)
    assert study["assets"][1]["incremental_es"] == pytest.approx(study["es"] - without_b["es"])
    assert study["es"] >= study["var"] and study["delta_normal_var"] > 0


def test_singular_and_deterministic_asset_returns_preserve_hedge_offsets():
    tape = np.c_[[.01, -.02, .013, .02], [.01, -.02, .013, .02], np.zeros(4)]
    assets = tuple(EquityRiskAsset(tag, 100., .012, .24) for tag in ("A", "B", "C"))
    options = [dict(asset=i, strike=100, years=1, call=True, quantity=qty)
               for i, qty in enumerate((1, -1))]
    study = multiasset_portfolio_risk(assets, .035, options, tape, paths=1024)
    assert study["rank"] == 1
    assert study["correlation"][0][1] == pytest.approx(1.)
    assert study["correlation"][2] == [None, None, None]
    assert study["es"] == pytest.approx(0., abs=1e-12)
    assert study["assets"][2]["component_es"] == 0.
    zero = multiasset_portfolio_risk(assets, .035, options, np.zeros_like(tape), paths=128)
    assert zero["rank"] == 0
    assert zero["losses"] == [0.]*128


def test_multiasset_risk_rejects_mismatched_positions_and_return_columns():
    returns = np.ones((16, 2))
    with pytest.raises(ValueError, match="underlying index"):
        multiasset_portfolio_risk(ASSETS, .035, [{**POSITIONS[0], "asset": 2}], returns)
    with pytest.raises(ValueError, match="risk horizon"):
        multiasset_portfolio_risk(ASSETS, .035, [{**POSITIONS[0], "years": .001}], returns)
    with pytest.raises(ValueError, match="columns"):
        multiasset_portfolio_risk(ASSETS, .035, POSITIONS, returns[:, :1])

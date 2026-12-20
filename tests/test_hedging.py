from math import exp

import numpy as np
import pytest

from deriv_workstation import Contract, price
from deriv_workstation.analytics import greeks
from deriv_workstation.hedging import (
    HedgeExecution, HedgeOption, hedge_greeks_comparison, hedge_model_comparison,
)
from deriv_workstation.merton import MertonJumps, merton_delta, merton_series


@pytest.mark.parametrize("call", [False, True])
def test_merton_delta_matches_price_bumps_and_black_limit(call):
    spots = np.array([[65., 87.], [100., 125.]])
    k, t, r, q, v = 101., .8, .031, .017, .23
    jumps = MertonJumps(.9, -.22, .37)
    delta = merton_delta(spots, k, t, r, q, v, jumps, call)
    h = .01
    for idx, spot in np.ndenumerate(spots):
        def option(local_spot):
            return merton_series(local_spot, k, t, r, q, v, jumps, call).prices[0]
        bumped = (option(spot-2*h)-8*option(spot-h)+8*option(spot+h)-option(spot+2*h))/(12*h)
        assert delta[idx] == pytest.approx(bumped, abs=2e-10)
        black = merton_delta(spot, k, t, r, q, v, MertonJumps(0.), call)
        assert black == pytest.approx(greeks(spot, k, t, r, q, v, call)["delta"], abs=2e-15)
    other = merton_delta(spots, k, t, r, q, v, jumps, not call)
    np.testing.assert_allclose((delta-other) * (1 if call else -1), exp(-q*t), atol=2e-12)


def test_deterministic_jump_atoms_use_midpoint_delta():
    assert merton_delta(100., 100., 0., .02, .01, 0., MertonJumps(), True) == .5
    assert merton_delta(100., 100., 1., 0., 0., 0., MertonJumps(0.), False) == -.5


def test_deterministic_ledger_accounts_for_carry_and_expiry_liquidation():
    s, k, t, r, q = 100., 40., 1., .04, .03
    experiment = hedge_model_comparison(s, k, t, r, q, 0., MertonJumps(0.),
                                        frequencies=(1, 4), count=4, cost_bps=10)
    opening_shares = exp(-q*t)
    final_spot = s*exp((r-q)*t)
    total_fee = .001*(s*opening_shares + final_spot)
    funded_fee = .001*(s*opening_shares*exp(r*t) + final_spot)
    for run in experiment["runs"]:
        assert run["matched"] == run["proxy"]
        assert run["trace"][0]["shares"][0] == pytest.approx(opening_shares)
        assert run["trace"][0]["pnl"][0] == pytest.approx(-.001*s*opening_shares)
        assert run["trace"][-1]["spot"] == pytest.approx(final_spot)
        assert run["trace"][-1]["shares"] == [0., 0.]
        assert run["matched"]["gross_rms"] < 1e-12
        assert run["matched"]["mean"] == pytest.approx(-funded_fee, abs=1e-12)
        assert run["matched"]["mean_cost"] == pytest.approx(total_fee, abs=1e-12)
        assert run["matched"]["mean_financed_cost"] == pytest.approx(funded_fee, abs=1e-12)


def test_no_jump_model_reduces_to_identical_hedges_and_converges_with_frequency():
    experiment = hedge_model_comparison(100., 100., 1., .03, .012, .2, MertonJumps(0.),
                                        frequencies=(12, 48), count=4096)
    coarse, fine = experiment["runs"]
    for run in (coarse, fine):
        assert run["matched"] == run["proxy"]
        assert run["paired_pnl_gap"]["standard_error"] == 0
        assert run["paired_pnl_gap"]["confidence_interval"] == [0., 0.]
    np.testing.assert_array_equal([row["spot"] for row in coarse["trace"]],
                                  [row["spot"] for row in fine["trace"][::4]])
    assert fine["matched"]["rms"] < .65 * coarse["matched"]["rms"]


def test_jump_case_paired_accounting_and_premium_matching():
    market = 100., 100., 1., .035, .012, .2
    jumps = MertonJumps(.8, -.22, .28)
    options = dict(frequencies=(12, 48), count=4096, seed=42, call=False)
    study = hedge_model_comparison(*market, jumps, **options, cost_bps=5.)
    free = hedge_model_comparison(*market, jumps, **options)
    proxy_premium = price(Contract(*market[:5], study["proxy_vol"], False))
    assert proxy_premium == pytest.approx(study["premium"], abs=2e-12)
    assert study == hedge_model_comparison(*market, jumps, **options, cost_bps=5.)
    assert study["unhedged"] == free["unhedged"]
    for paid, unpaid in zip(study["runs"], free["runs"], strict=True):
        np.testing.assert_array_equal([row["spot"] for row in paid["trace"]],
                                      [row["spot"] for row in unpaid["trace"]])
        for strategy in ("matched", "proxy"):
            results = paid[strategy]
            assert results["gross_rms"] == pytest.approx(unpaid[strategy]["rms"], abs=1e-12)
            assert results["mean"] + results["mean_financed_cost"] == pytest.approx(unpaid[strategy]["mean"], abs=1e-12)
            assert results["loss_es"] >= results["loss_var"]
            assert results["rms"] < study["unhedged"]["rms"]
        proxy, matched = (np.array(paid[strategy]["errors"]) for strategy in ("proxy", "matched"))
        for field, gap in (("paired_pnl_gap", proxy-matched),
                           ("paired_squared_error_gap", proxy**2-matched**2)):
            mean, se = gap.mean(), gap.std(ddof=1)/np.sqrt(gap.size)
            compare = paid[field]
            assert compare["mean"] == pytest.approx(mean)
            assert compare["standard_error"] == pytest.approx(se)
            assert compare["confidence_interval"] == pytest.approx([mean-1.96*se, mean+1.96*se])
    # Jumps preserve material hedge error even as the grid is refined.
    assert free["runs"][-1]["matched"]["rms"] > 6.


def test_rejects_incompatible_frequencies_and_path_budget():
    args = 100., 100., 1., .03, 0., .2, MertonJumps()
    with pytest.raises(ValueError, match="divide"):
        hedge_model_comparison(*args, frequencies=(12, 50))
    with pytest.raises(ValueError, match="four million"):
        hedge_model_comparison(*args, count=100_000)
    with pytest.raises(ValueError, match="integers"):
        hedge_model_comparison(*args, frequencies=(2.4, 12.))


OPTION_HEDGE_MARKET = (100., HedgeOption(100., 1.), HedgeOption(99., 1.35), HedgeOption(103., 2.),
                       .035, .012, (2., .04, .35, -.65, .05))


def test_option_hedge_ratios_solve_independent_greek_matrix():
    s, liability, near, far, r, q, heston = OPTION_HEDGE_MARKET
    study = hedge_greeks_comparison(*OPTION_HEDGE_MARKET, steps=12, count=128)
    point = study["trace"][0]
    sigma = np.sqrt(heston[-1])
    rows = [[greeks(s, option.strike, option.years, r, q, sigma, option.call)[key]
             for option in (liability, near, far)] for key in ("delta", "gamma", "vega")]
    matrix = np.array(rows)
    expected = np.linalg.solve(np.column_stack(([1., 0., 0.], matrix[:, 1:])), matrix[:, 0])
    np.testing.assert_allclose(point["positions"][3], expected, atol=1e-13)
    np.testing.assert_allclose(point["delta"], 0., atol=1e-13)
    assert point["gamma"][1] == pytest.approx(0., abs=1e-14)
    assert point["vega"][2] == pytest.approx(0., abs=1e-13)
    assert point["vega"][1] > 0 and point["gamma"][2] < 0
    assert study["premium"] == pytest.approx(price(Contract(s, 100., 1., r, q, sigma, True)))


def test_option_hedge_cash_ledger_reconstructs_spreads_slippage_and_liquidation():
    r, q = OPTION_HEDGE_MARKET[4:6]
    execution = HedgeExecution(1., 15., 2.)
    study = hedge_greeks_comparison(*OPTION_HEDGE_MARKET, execution=execution, steps=12, count=256)
    no_cost = hedge_greeks_comparison(*OPTION_HEDGE_MARKET, steps=12, count=256)
    assert study == hedge_greeks_comparison(*OPTION_HEDGE_MARKET, execution=execution, steps=12, count=256)
    assert study["unhedged"] == no_cost["unhedged"]
    cash = np.full(4, study["premium"])
    previous = np.zeros((4, 3))
    costs = np.zeros(4)
    previous_time = 0.
    for point, free in zip(study["trace"], no_cost["trace"], strict=True):
        dt = point["time"]-previous_time
        prices = np.array([point["spot"], *point["option_marks"]])
        positions = np.array(point["positions"])
        assert point["positions"] == free["positions"]
        previous[:, 0] *= exp(q*dt)
        trade = positions-previous
        cost = (np.abs(trade)*prices) @ (np.array([3., 17., 17.])/10000)
        costs += cost
        cash = cash*exp(r*dt) - trade @ prices - cost
        np.testing.assert_allclose(point["cash"], cash, atol=1e-12)
        np.testing.assert_allclose(point["cumulative_cost"], costs, atol=1e-12)
        np.testing.assert_allclose(point["pnl"], cash + positions @ prices - point["liability"], atol=1e-12)
        previous = positions
        previous_time = point["time"]
    np.testing.assert_array_equal(previous, np.zeros((4, 3)))
    assert previous_time == 1 and point["liability"] == max(point["spot"]-100, 0)
    for name, stats in study["strategies"].items():
        assert stats["mean"] + stats["mean_financed_cost"] == pytest.approx(no_cost["strategies"][name]["mean"])
        assert stats["gross_rms"] == pytest.approx(no_cost["strategies"][name]["rms"])
        assert stats["mean_cost"] == pytest.approx(stats["mean_spread"] + stats["mean_slippage"])


def test_option_limits_and_maturity_degeneracy_are_visible():
    s, liability, near, _, *rest = OPTION_HEDGE_MARKET
    with pytest.raises(ValueError, match="distinctly ordered"):
        hedge_greeks_comparison(s, liability, near, near, *rest, steps=12, count=128)
    study = hedge_greeks_comparison(*OPTION_HEDGE_MARKET, steps=12, count=128, option_limit=.05)
    assert study["strategies"]["delta_gamma"]["limited_rebalances"] > 0
    assert study["strategies"]["delta_gamma_vega"]["limited_rebalances"] > 0
    assert abs(study["trace"][0]["gamma"][3]) > 1e-3
    assert max(np.abs(np.array(pt["positions"])[:, 1:]).max() for pt in study["trace"]) <= .05 + 1e-15


def test_vega_hedges_reduce_error_in_seeded_moving_volatility_scenario():
    study = hedge_greeks_comparison(*OPTION_HEDGE_MARKET, steps=48, count=4096,
                                    execution=HedgeExecution(1., 15., 2.))
    strategies = study["strategies"]
    assert strategies["delta_vega"]["rms"] < .65*strategies["delta"]["rms"]
    assert strategies["delta_vega"]["paired_squared_error_vs_delta"]["confidence_interval"][1] < 0
    assert strategies["delta_gamma_vega"]["loss_es"] < strategies["delta"]["loss_es"]
    assert strategies["delta_gamma_vega"]["mean_cost"] > strategies["delta"]["mean_cost"]

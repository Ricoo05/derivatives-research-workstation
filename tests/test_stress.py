from itertools import permutations

import pytest

from deriv_workstation import Contract, price
from deriv_workstation.stress import MarketStress, scenario_matrix


POSITIONS = [dict(strike=95., years=.6, call=True, quantity=2),
             dict(strike=105., years=1.25, call=False, quantity=-3)]


def test_combined_stress_and_attribution_reconcile_by_instrument():
    s, r, q, v = 100., .04, .012, .23
    stress = MarketStress("Joint shock", -.13, .08, -.015)
    result = scenario_matrix(s, r, q, v, POSITIONS, [stress])
    report = result["scenarios"][0]
    assert sum(report["factor_contribution"]) == pytest.approx(report["pnl"], abs=2e-13)
    assert result["base_value"]+report["pnl"] == pytest.approx(report["value"], abs=2e-13)
    assert sum(row["pnl"] for row in report["instruments"]) == pytest.approx(report["pnl"])
    for i, instrument in enumerate(report["instruments"]):
        pos = POSITIONS[i]

        def value(applied):
            return pos["quantity"]*price(Contract(
                s*(1+stress.spot_move) if 0 in applied else s, pos["strike"], pos["years"],
                r+stress.rate_move if 2 in applied else r, q,
                v+stress.volatility_move if 1 in applied else v, pos["call"],
            ))

        oracle = [0., 0., 0.]
        for order in permutations((0, 1, 2)):
            order = list(order)
            for j, factor in enumerate(order):
                oracle[factor] += (value(order[:j+1])-value(order[:j]))/6
        assert instrument["value"] == pytest.approx(value([0, 1, 2]))
        assert instrument["pnl"] == pytest.approx(value([0, 1, 2])-value([]))
        assert instrument["factor_contribution"] == pytest.approx(oracle, abs=2e-13)
        assert sum(instrument["factor_contribution"]) == pytest.approx(instrument["pnl"])


def test_null_stress_factors_remain_zero_and_zero_volatility_is_supported():
    reports = scenario_matrix(100., .035, .012, .2, POSITIONS, [
        MarketStress("No change", 0., 0., 0.), MarketStress("Zero volatility", 0., -.2, 0.),
    ])["scenarios"]
    assert reports[0]["pnl"] == reports[0]["approximation"] == 0
    assert reports[0]["factor_contribution"] == [0., 0., 0.]
    assert reports[1]["factor_contribution"] == pytest.approx([0., reports[1]["pnl"], 0.])


def test_combined_local_approximation_has_small_error_and_bad_shock_is_rejected():
    result = scenario_matrix(100., .035, .012, .2, POSITIONS, [
        MarketStress("Tiny", .0001, .00002, .00001),
    ])["scenarios"][0]
    assert result["approximation"] == pytest.approx(result["pnl"], abs=1e-6)
    with pytest.raises(ValueError, match="stressed volatility"):
        scenario_matrix(100., .035, .012, .2, POSITIONS, [MarketStress("Invalid", 0., -.21, 0.)])
    with pytest.raises(ValueError, match="distinct"):
        scenario_matrix(100., .035, .012, .2, POSITIONS, [MarketStress("Same", 0., .1, 0.)]*2)

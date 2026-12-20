"""FX forwards, Garman-Kohlhagen and delta conventions."""
import os
from math import exp

import pytest

try:
    import QuantLib as ql
except ImportError:
    if os.environ.get("DERIVWS_REQUIRE_QUANTLIB") == "1":
        raise
    ql = None

from deriv_workstation.fx import CONVENTIONS, atm_strike, delta, fx_forward, garman_kohlhagen, strike_from_delta

S, T, RD, RF, VOL = 1.0850, .75, .042, .028, .095


def test_parity_and_forward():
    f = fx_forward(S, T, RD, RF)
    for k in (1.0, 1.09, 1.2):
        c, p = (garman_kohlhagen(S, k, T, RD, RF, VOL, call) for call in (True, False))
        assert c - p == pytest.approx(exp(-RD*T)*(f - k), abs=1e-14)


@pytest.mark.parametrize("call", [True, False])
def test_spot_delta_is_price_derivative_and_pa_subtracts_premium(call):
    k, h = 1.10, 1e-6
    up, down = (garman_kohlhagen(S + x, k, T, RD, RF, VOL, call) for x in (h, -h))
    spot_delta = delta(S, k, T, RD, RF, VOL, call, "spot")
    assert spot_delta == pytest.approx((up - down)/(2*h), rel=1e-7)
    premium = garman_kohlhagen(S, k, T, RD, RF, VOL, call)/S
    assert delta(S, k, T, RD, RF, VOL, call, "premium_adjusted_spot") == pytest.approx(spot_delta - premium, abs=1e-13)


@pytest.mark.parametrize("convention", CONVENTIONS)
@pytest.mark.parametrize("call,target", [(True, .25), (True, .10), (False, -.25), (False, -.10)])
def test_strike_from_delta_round_trip(convention, call, target):
    k = strike_from_delta(target, S, T, RD, RF, VOL, call, convention)
    assert delta(S, k, T, RD, RF, VOL, call, convention) == pytest.approx(target, abs=1e-12)
    # Out-of-the-money: calls above the forward and puts below it.
    assert (k > fx_forward(S, T, RD, RF)) == call


@pytest.mark.parametrize("pa", [False, True])
def test_delta_neutral_straddle_is_neutral(pa):
    convention = "premium_adjusted_spot" if pa else "spot"
    k = atm_strike(S, T, RD, RF, VOL, premium_adjusted=pa)
    total = delta(S, k, T, RD, RF, VOL, True, convention) + delta(S, k, T, RD, RF, VOL, False, convention)
    assert abs(total) < 1e-13
    assert atm_strike(S, T, RD, RF, VOL, "forward") == fx_forward(S, T, RD, RF)


def test_validation():
    with pytest.raises(ValueError):
        strike_from_delta(.99, S, T, RD, RF, VOL)
    with pytest.raises(ValueError):
        delta(S, 1.1, T, RD, RF, VOL, convention="smile")
    with pytest.raises(ValueError, match="never reaches"):
        strike_from_delta(.6, S, 5, RD, RF, .6, True, "premium_adjusted_forward")


@pytest.mark.skipif(ql is None, reason="QuantLib not installed")
@pytest.mark.parametrize("convention,ql_type", [("spot", "Spot"), ("forward", "Fwd"),
                                                ("premium_adjusted_spot", "PaSpot"),
                                                ("premium_adjusted_forward", "PaFwd")])
@pytest.mark.parametrize("call", [True, False])
def test_matches_quantlib_black_delta_calculator(convention, ql_type, call):
    calc = ql.BlackDeltaCalculator(ql.Option.Call if call else ql.Option.Put, getattr(ql.DeltaVolQuote, ql_type),
                                   S, exp(-RD*T), exp(-RF*T), VOL*T**.5)
    for k in (1.02, 1.0850, 1.15):
        assert delta(S, k, T, RD, RF, VOL, call, convention) == pytest.approx(calc.deltaFromStrike(k), abs=1e-12)
    target = .25 if call else -.25
    assert strike_from_delta(target, S, T, RD, RF, VOL, call, convention) == pytest.approx(
        calc.strikeFromDelta(target), rel=1e-9)
    pa = convention.startswith("premium")
    assert atm_strike(S, T, RD, RF, VOL, premium_adjusted=pa) == pytest.approx(
        calc.atmStrike(ql.DeltaVolQuote.AtmDeltaNeutral), rel=1e-12)

"""Implied volatility at intrinsic value and at unresolvable time value."""
import numpy as np
import pytest

from deriv_workstation import Contract, price
from deriv_workstation.analytics import IDENTIFICATION_TOLERANCE, UnidentifiableVolatility, implied_vol

METHODS = ["brent", "bisection", "newton"]


@pytest.mark.parametrize("method", METHODS)
def test_exact_intrinsic_identifies_no_volatility(method):
    # A 300 put on 100 for 0.1 years at 30% vol rounds to exactly 200.
    quote = price(Contract(100, 300, .1, 0, 0, .3, False))
    assert quote == 200
    with pytest.raises(UnidentifiableVolatility, match="intrinsic value") as info:
        implied_vol(quote, 100, 300, .1, 0, 0, False, method)
    # The consistent set must contain the generating volatility.
    assert info.value.upper >= .3
    assert price(Contract(100, 300, .1, 0, 0, info.value.upper, False)) - 200 <= 4*np.finfo(float).eps*200
    assert implied_vol(quote, 100, 300, .1, 0, 0, False, method, intrinsic="zero") == 0.


@pytest.mark.parametrize("call", [True, False])
def test_zero_volatility_quote_reports_consistent_range(call):
    quote = price(Contract(100, 99, 1, 0, 0, 0., call))
    with pytest.raises(UnidentifiableVolatility) as info:
        implied_vol(quote, 100, 99, 1, 0, 0, call)
    assert 0 < info.value.upper < .01
    assert implied_vol(quote, 100, 99, 1, 0, 0, call, intrinsic="zero") == 0.


@pytest.mark.parametrize("method", METHODS)
def test_resolved_but_ill_conditioned_time_value_is_rejected(method):
    # The put-side time value is 6.7e-10 on a 72.85 quote. Rounding of the quote
    # moves the volatility by more than the identification tolerance.
    quote = price(Contract(100, 30, 2, .05, 0, .15, True))
    with pytest.raises(UnidentifiableVolatility, match="relative accuracy") as info:
        implied_vol(quote, 100, 30, 2, .05, 0, True, method)
    assert info.value.upper is None


@pytest.mark.parametrize("strike,call", [(300., True), (30., False), (101., True)])
@pytest.mark.parametrize("method", METHODS)
def test_tiny_out_of_the_money_premiums_still_invert(strike, call, method):
    t, vol = (.1, .3) if strike == 300 else (2, .15) if strike == 30 else (1, .001)
    quote = price(Contract(100, strike, t, .05 if strike == 30 else 0, 0, vol, call))
    assert 0 < quote < 1e-9
    assert implied_vol(quote, 100, strike, t, .05 if strike == 30 else 0, 0, call, method) == pytest.approx(vol, rel=1e-9)


def test_unidentifiable_is_a_value_error_and_options_are_validated():
    assert issubclass(UnidentifiableVolatility, ValueError)
    assert 0 < IDENTIFICATION_TOLERANCE < 1e-3
    with pytest.raises(ValueError, match="intrinsic must be"):
        implied_vol(10, 100, 100, 1, 0, 0, intrinsic="clip")

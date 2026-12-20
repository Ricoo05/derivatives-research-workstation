"""OIS discounting with a separate term-index projection curve, checked against QuantLib."""
import os
import random
from datetime import date, timedelta

import pytest

try:
    import QuantLib as ql
except ImportError:
    if os.environ.get("DERIVWS_REQUIRE_QUANTLIB") == "1":
        raise
    ql = None

from deriv_workstation.conventions import Calendar
from deriv_workstation.multicurve import (Conventions, DepositQuote, FRAQuote, OISQuote, SwapQuote, basis, bootstrap_ois,
                                   bootstrap_projection, fra_dates, ois_par_rate, swap_par_rate, swap_value)

OIS = [OISQuote(1, .0430), OISQuote(3, .0428), OISQuote(6, .0420), OISQuote(12, .0405), OISQuote(18, .0395),
       OISQuote(24, .0385), OISQuote(36, .0378), OISQuote(60, .0375), OISQuote(84, .0378), OISQuote(120, .0385)]
FRAS = [FRAQuote(3, .0448), FRAQuote(6, .0440), FRAQuote(9, .0430)]
SWAPS = [SwapQuote(y, r) for y, r in [(2, .0405), (3, .0398), (5, .0396), (7, .0399), (10, .0406)]]


def build(reference, calendar="us_settlement"):
    conv = Conventions(calendar=(calendar,))
    discount = bootstrap_ois(reference, OIS, conv)
    projection = bootstrap_projection(discount, DepositQuote(.0455), FRAS, SWAPS, conv)
    return conv, discount, projection


@pytest.mark.parametrize("reference", [date(2026, 3, 16), date(2027, 1, 29)])
def test_both_curves_reprice_their_quotes(reference):
    conv, discount, projection = build(reference)
    for quote in OIS:
        assert ois_par_rate(discount, quote.months, conv) == pytest.approx(quote.rate, abs=1e-13)
    for quote in SWAPS:
        assert swap_par_rate(discount, projection, quote.years, conv) == pytest.approx(quote.rate, abs=1e-13)
        assert abs(swap_value(discount, projection, quote.years, quote.rate, 1e8, conv=conv)) < 1e-4
    for quote in FRAS:
        start, end = fra_dates(reference, quote.start_months, conv)
        assert projection.forward(start, end) == pytest.approx(quote.rate, abs=1e-13)
    # Term rates above OIS give a positive basis, and a payer swap below par has positive value.
    start, end = fra_dates(reference, 6, conv)
    assert basis(discount, projection, start, end, conv) > 0
    assert swap_value(discount, projection, 5, .03, 1e6, conv=conv) > 0


def test_discount_choice_changes_swap_value():
    conv, discount, projection = build(date(2026, 3, 16))
    # Discounting a projection-curve swap on its own curve gives a different par rate than on OIS.
    single = swap_par_rate(projection, projection, 10, conv)
    dual = swap_par_rate(discount, projection, 10, conv)
    assert abs(single - dual) > 1e-6


def test_validation():
    with pytest.raises(ValueError):
        bootstrap_ois(date(2026, 3, 16), [OISQuote(12, .04), OISQuote(12, .05)])
    discount = bootstrap_ois(date(2026, 3, 16), OIS)
    with pytest.raises(ValueError):
        bootstrap_projection(discount)
    with pytest.raises(ValueError):
        discount.discount(date(2026, 3, 1))


def qd(d):
    return ql.Date(d.day, d.month, d.year)


@pytest.mark.skipif(ql is None, reason="QuantLib not installed")
def test_curves_match_quantlib_bootstrap():
    rng = random.Random(4)
    calendars = (("us_settlement", ql.UnitedStates(ql.UnitedStates.Settlement)), ("target", ql.TARGET()))
    checked = 0
    for _ in range(30):
        name, calendar = rng.choice(calendars)
        reference = date(2024, 1, 1) + timedelta(days=rng.randrange(1500))
        if not Calendar(name).is_business_day(reference):
            continue
        conv, discount, projection = build(reference, name)
        ql.Settings.instance().evaluationDate = qd(reference)
        overnight = ql.OvernightIndex("ON", 0, ql.USDCurrency(), calendar, ql.Actual360())
        q_discount = ql.PiecewiseLogLinearDiscount(qd(reference), [
            ql.OISRateHelper(0, ql.Period(q.months, ql.Months), ql.QuoteHandle(ql.SimpleQuote(q.rate)), overnight)
            for q in OIS], ql.Actual365Fixed())
        q_discount.enableExtrapolation()
        handle = ql.YieldTermStructureHandle(q_discount)
        index = ql.IborIndex("I3M", ql.Period(3, ql.Months), 0, ql.USDCurrency(), calendar, ql.ModifiedFollowing,
                             False, ql.Actual360())
        helpers = [ql.DepositRateHelper(ql.QuoteHandle(ql.SimpleQuote(.0455)), index)]
        helpers += [ql.FraRateHelper(ql.QuoteHandle(ql.SimpleQuote(q.rate)), q.start_months, index) for q in FRAS]
        helpers += [ql.SwapRateHelper(ql.QuoteHandle(ql.SimpleQuote(q.rate)), ql.Period(q.years, ql.Years), calendar,
                                      ql.Semiannual, ql.ModifiedFollowing, ql.Thirty360(ql.Thirty360.BondBasis), index,
                                      ql.QuoteHandle(), ql.Period(0, ql.Days), handle, 0) for q in SWAPS]
        q_projection = ql.PiecewiseLogLinearDiscount(qd(reference), helpers, ql.Actual365Fixed())
        q_projection.enableExtrapolation()
        day = reference
        while day <= reference + timedelta(days=3800):
            assert discount.discount(day) == pytest.approx(q_discount.discount(qd(day)), abs=2e-12)
            assert projection.discount(day) == pytest.approx(q_projection.discount(qd(day)), abs=2e-12)
            day += timedelta(days=11)
        checked += 1
    assert checked >= 15

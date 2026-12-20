"""Dated multi-curve construction: OIS discounting with a separate term-rate projection curve.

The discount curve is bootstrapped from overnight-indexed swaps whose
compounded floating leg telescopes to P(start) - P(end). The projection curve
for a term index (for example 3-month) is bootstrapped from a fixing deposit,
FRAs and fixed-for-floating swaps whose floating coupons are forecast on the
projection curve and discounted on the OIS curve. Floating coupons accrue over
their own period ("par" coupons). Both curves interpolate log discount factors
linearly in ACT/365F time from the reference date, so instantaneous forwards
are piecewise constant, and extrapolate the last forward flat. Settlement lag
is zero: every instrument starts on the reference date unless forward-starting.
"""
from dataclasses import dataclass, field
from datetime import date
from math import exp

from scipy.optimize import brentq

from .conventions import Calendar, add_months, schedule, year_fraction
from .rates import Curve


@dataclass(frozen=True)
class DatedCurve:
    reference: date
    dates: tuple
    discounts: tuple
    _curve: Curve = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        times = tuple(year_fraction(self.reference, d, "act365f") for d in self.dates)
        object.__setattr__(self, "_curve", Curve(times, tuple(self.discounts)))

    def time(self, day):
        return year_fraction(self.reference, day, "act365f")

    def discount(self, day):
        t = self.time(day)
        if t < 0:
            raise ValueError("Dates before the reference date cannot be discounted")
        return self._curve.discount(t)

    def zero(self, day):
        return self._curve.zero(self.time(day))

    def forward(self, start, end, basis="act360"):
        """Simply compounded forward over [start, end] with the given accrual day count."""
        return (self.discount(start)/self.discount(end) - 1)/year_fraction(start, end, basis)


@dataclass(frozen=True)
class Conventions:
    calendar: tuple = ("weekends",)
    business_day: str = "modified_following"
    ois_fixed_months: int = 12
    ois_day_count: str = "act360"
    index_months: int = 3
    index_day_count: str = "act360"
    swap_fixed_months: int = 6
    swap_fixed_day_count: str = "thirty360"

    def cal(self):
        return Calendar(*self.calendar)

    def tenor_end(self, start, months):
        return self.cal().adjust(add_months(start, months), self.business_day)


@dataclass(frozen=True)
class OISQuote:
    months: int
    rate: float


@dataclass(frozen=True)
class DepositQuote:
    rate: float


@dataclass(frozen=True)
class FRAQuote:
    start_months: int
    rate: float


@dataclass(frozen=True)
class SwapQuote:
    years: int
    rate: float


def _ois_periods(reference, months, conv):
    """OIS accrual dates. As in the market convention (and QuantLib's MakeOIS), a start on the
    calendar's month end rolls every date to month end. The schedule applies the business-day rule."""
    calendar = conv.cal()
    eom = calendar.is_end_of_month(reference)
    end = add_months(reference, months)
    if eom:
        end = calendar.end_of_month(end)
    return schedule(reference, end, conv.ois_fixed_months, calendar, conv.business_day, end_of_month=eom)


def ois_maturity(reference, months, conv=None):
    conv = conv or Conventions()
    return _ois_periods(reference, months, conv)[-1]


def ois_par_rate(curve, months, conv=Conventions()):
    dates = _ois_periods(curve.reference, months, conv)
    annuity = sum(year_fraction(a, b, conv.ois_day_count)*curve.discount(b) for a, b in zip(dates[:-1], dates[1:]))
    return (curve.discount(dates[0]) - curve.discount(dates[-1]))/annuity


def _solve_pillar(build, pillars, discounts, pillar, target):
    """Find the log discount factor at a new pillar that zeroes target(curve)."""
    def error(log_d):
        return target(build(pillars + [pillar], discounts + [exp(log_d)]))
    try:
        return exp(brentq(error, -15, 3, xtol=1e-15, rtol=1e-15))
    except ValueError as exc:
        raise ValueError(f"The quote maturing {pillar.isoformat()} cannot be matched by any positive discount "
                         "factor given the earlier quotes. Check that the quotes form a sensible curve.") from exc


def bootstrap_ois(reference, quotes, conv=Conventions()):
    quotes = sorted(quotes, key=lambda q: q.months)
    if not quotes or len({q.months for q in quotes}) != len(quotes) or quotes[0].months <= 0:
        raise ValueError("Supply OIS quotes with distinct positive tenors in months")
    pillars, discounts = [], []
    for quote in quotes:
        pillar = ois_maturity(reference, quote.months, conv)
        if pillars and pillar <= pillars[-1]:
            raise ValueError("OIS tenors must map to increasing adjusted maturity dates")
        value = _solve_pillar(lambda p, d: DatedCurve(reference, tuple(p), tuple(d)), pillars, discounts, pillar,
                              lambda c, q=quote: ois_par_rate(c, q.months, conv) - q.rate)
        pillars.append(pillar)
        discounts.append(value)
    return DatedCurve(reference, tuple(pillars), tuple(discounts))


def deposit_dates(reference, conv=Conventions()):
    return reference, conv.tenor_end(reference, conv.index_months)


def fra_dates(reference, start_months, conv=Conventions()):
    start = conv.tenor_end(reference, start_months)
    return start, conv.tenor_end(start, conv.index_months)


def swap_par_rate(discount, projection, years, conv=Conventions()):
    """Par fixed rate of a spot-starting swap: fixed leg on discount, floating forecast on projection."""
    reference = discount.reference
    end = add_months(reference, 12*years)
    fixed = schedule(reference, end, conv.swap_fixed_months, conv.cal(), conv.business_day)
    floating = schedule(reference, end, conv.index_months, conv.cal(), conv.business_day)
    annuity = sum(year_fraction(a, b, conv.swap_fixed_day_count)*discount.discount(b)
                  for a, b in zip(fixed[:-1], fixed[1:]))
    float_leg = sum((projection.discount(a)/projection.discount(b) - 1)*discount.discount(b)
                    for a, b in zip(floating[:-1], floating[1:]))
    return float_leg/annuity


def bootstrap_projection(discount, deposit=None, fras=(), swaps=(), conv=Conventions()):
    """Projection curve for the term index. Swap floating legs are discounted on the given OIS curve."""
    reference = discount.reference
    items = []
    if deposit is not None:
        start, end = deposit_dates(reference, conv)
        items.append((end, lambda c, q=deposit, s=start, e=end: c.forward(s, e, conv.index_day_count) - q.rate))
    for fra in fras:
        start, end = fra_dates(reference, fra.start_months, conv)
        items.append((end, lambda c, q=fra, s=start, e=end: c.forward(s, e, conv.index_day_count) - q.rate))
    for swap in swaps:
        end = conv.tenor_end(reference, 12*swap.years)
        items.append((end, lambda c, q=swap: swap_par_rate(discount, c, q.years, conv) - q.rate))
    items.sort(key=lambda item: item[0])
    if not items or len({p for p, _ in items}) != len(items):
        raise ValueError("Projection instruments must have distinct maturity dates")
    pillars, discounts = [], []
    for pillar, target in items:
        discounts.append(_solve_pillar(lambda p, d: DatedCurve(reference, tuple(p), tuple(d)), pillars, discounts,
                                       pillar, target))
        pillars.append(pillar)
    curve = DatedCurve(reference, tuple(pillars), tuple(discounts))
    if max(abs(target(curve)) for _, target in items) > 1e-12:
        raise ValueError("Projection curve failed to reprice its instruments")
    return curve


def swap_value(discount, projection, years, fixed_rate, notional=1., payer=True, conv=Conventions()):
    """Value of a spot-starting swap to the fixed payer (or receiver)."""
    reference = discount.reference
    end = add_months(reference, 12*years)
    fixed = schedule(reference, end, conv.swap_fixed_months, conv.cal(), conv.business_day)
    annuity = sum(year_fraction(a, b, conv.swap_fixed_day_count)*discount.discount(b)
                  for a, b in zip(fixed[:-1], fixed[1:]))
    value = notional*(swap_par_rate(discount, projection, years, conv) - fixed_rate)*annuity
    return value if payer else -value


def basis(discount, projection, start, end, conv=Conventions()):
    """Term-index forward minus the compounded OIS forward over the same period, in the index day count."""
    return (projection.forward(start, end, conv.index_day_count)
            - discount.forward(start, end, conv.index_day_count))


__all__ = ["Conventions", "DatedCurve", "DepositQuote", "FRAQuote", "OISQuote", "SwapQuote", "basis",
           "bootstrap_ois", "bootstrap_projection", "ois_par_rate", "swap_par_rate", "swap_value"]

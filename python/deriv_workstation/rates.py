"""Single-curve interest rates: bootstrapping, bonds, swaps and caps.

Times are year fractions from the valuation date. There are no calendars,
business-day adjustment or day-count conventions beyond the year fractions
supplied, so results suit research rather than trade booking. The curve
interpolates log discount factors linearly, which gives piecewise-constant
instantaneous forwards, and extrapolates the last forward flat.
"""
from dataclasses import dataclass
from math import exp, log, sqrt, pi

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr


@dataclass(frozen=True)
class Curve:
    times: tuple
    discounts: tuple

    def __post_init__(self):
        t, d = np.asarray(self.times, float), np.asarray(self.discounts, float)
        if t.ndim != 1 or t.size != d.size or t.size == 0 or not np.isfinite(t).all() or not np.isfinite(d).all():
            raise ValueError("Curve needs matching finite times and discount factors")
        if t[0] <= 0 or np.any(np.diff(t) <= 0) or np.any(d <= 0):
            raise ValueError("Curve times must be positive and increasing, with positive discount factors")

    def discount(self, t):
        t = np.asarray(t, float)
        if np.any(t < 0):
            raise ValueError("Discounting needs nonnegative times")
        knots = np.concatenate([[0.], self.times])
        logs = np.concatenate([[0.], np.log(self.discounts)])
        last = (logs[-1] - logs[-2])/(knots[-1] - knots[-2])
        inside = np.interp(t, knots, logs)
        beyond = logs[-1] + last*(t - knots[-1])
        value = np.exp(np.where(t > knots[-1], beyond, inside))
        return float(value) if value.ndim == 0 else value

    def zero(self, t):
        """Continuously compounded zero rate."""
        return -log(self.discount(t))/t

    def forward(self, start, end):
        """Simply compounded forward rate over [start, end]."""
        if end <= start:
            raise ValueError("Forward period must have positive length")
        return (self.discount(start)/self.discount(end) - 1)/(end - start)

    def shifted(self, bump):
        """Parallel shift of continuously compounded zero rates."""
        t = np.asarray(self.times)
        return Curve(self.times, tuple(np.asarray(self.discounts)*np.exp(-bump*t)))


def flat_curve(rate, horizon=50., points=200):
    """Continuously compounded flat curve."""
    t = np.linspace(horizon/points, horizon, points)
    return Curve(tuple(t), tuple(np.exp(-rate*t)))


def _schedule(maturity, frequency):
    if frequency not in (1, 2, 4, 12):
        raise ValueError("Payment frequency must be 1, 2, 4 or 12 per year")
    if maturity <= 0:
        raise ValueError("Maturity must be positive")
    step = 1/frequency
    count = int(np.ceil(maturity*frequency - 1e-9))
    # Count back from maturity. The first period may be short.
    times = maturity - step*np.arange(count)[::-1]
    starts = np.concatenate([[max(times[0] - step, 0.)], times[:-1]])
    return times, times - starts


@dataclass(frozen=True)
class Deposit:
    maturity: float
    rate: float

    def implied_discount(self, curve_before):
        return 1/(1 + self.rate*self.maturity)


@dataclass(frozen=True)
class Swap:
    """Par fixed-for-floating swap. Under a single curve the floating leg is worth 1 - P(T)."""
    maturity: float
    rate: float
    frequency: int = 1


def swap_annuity(curve, maturity, frequency=1):
    times, accruals = _schedule(maturity, frequency)
    return float(np.sum(accruals*curve.discount(times)))


def par_swap_rate(curve, maturity, frequency=1):
    return (1 - curve.discount(maturity))/swap_annuity(curve, maturity, frequency)


def swap_value(curve, maturity, fixed_rate, frequency=1, notional=1., payer=True):
    """Value to the fixed-rate payer, or receiver when payer is False."""
    value = notional*(par_swap_rate(curve, maturity, frequency) - fixed_rate)*swap_annuity(curve, maturity, frequency)
    return value if payer else -value


def bootstrap(instruments):
    """Fit one discount factor per instrument maturity so every instrument reprices at par.

    Instruments must have distinct maturities. Each swap's earlier coupons are
    discounted on the curve built so far, so the solve is sequential.
    """
    items = sorted(instruments, key=lambda i: i.maturity)
    maturities = [i.maturity for i in items]
    if not items or len(set(maturities)) != len(maturities) or maturities[0] <= 0:
        raise ValueError("Supply instruments with distinct positive maturities")
    times, discounts = [], []
    for item in items:
        if isinstance(item, Deposit):
            if 1 + item.rate*item.maturity <= 0:
                raise ValueError("Deposit rate implies a nonpositive discount factor")
            value = item.implied_discount(None)
        elif isinstance(item, Swap):
            def error(log_d):
                trial = Curve(tuple(times + [item.maturity]), tuple(discounts + [exp(log_d)]))
                return par_swap_rate(trial, item.maturity, item.frequency) - item.rate
            try:
                value = exp(brentq(error, -20, 5, xtol=1e-15, rtol=1e-15))
            except ValueError as exc:
                raise ValueError(f"The {item.maturity:g}-year swap rate {item.rate:.4%} cannot be matched by any "
                                 "positive discount factor given the earlier quotes. Check that the quotes "
                                 "form a sensible curve.") from exc
        else:
            raise ValueError("Instruments must be deposits or swaps")
        times.append(item.maturity)
        discounts.append(value)
    curve = Curve(tuple(times), tuple(discounts))
    errors = [abs(par_swap_rate(curve, i.maturity, i.frequency) - i.rate) if isinstance(i, Swap)
              else abs((1/curve.discount(i.maturity) - 1)/i.maturity - i.rate) for i in items]
    if max(errors) > 1e-10:
        raise ValueError("Bootstrapped curve failed to reprice its instruments")
    return curve


def key_rate_dv01(instruments, pricer, bump=1e-4):
    """Change in pricer(curve) for a one-basis-point rise in each instrument quote, rebootstrapping each time."""
    base = pricer(bootstrap(instruments))
    result = []
    for i, item in enumerate(instruments):
        shifted = list(instruments)
        shifted[i] = type(item)(**{**item.__dict__, "rate": item.rate + bump})
        result.append(dict(maturity=item.maturity, kind=type(item).__name__,
                           dv01=(pricer(bootstrap(shifted)) - base)*1e-4/bump))
    return result


def bond_cashflows(maturity, coupon, frequency=2, face=100.):
    times, accruals = _schedule(maturity, frequency)
    flows = face*coupon*accruals
    flows[-1] += face
    return times, flows


def bond_price(curve, maturity, coupon, frequency=2, face=100.):
    """Dirty price: every remaining coupon, including any short first period, discounted on the curve."""
    times, flows = bond_cashflows(maturity, coupon, frequency, face)
    return float(np.sum(flows*curve.discount(times)))


def bond_yield(price, maturity, coupon, frequency=2, face=100.):
    """Yield to maturity compounded at the coupon frequency, from a dirty price."""
    times, flows = bond_cashflows(maturity, coupon, frequency, face)
    if not price > 0 or not np.isfinite(price):
        raise ValueError("Price must be positive and finite")

    def error(y):
        with np.errstate(over="ignore", invalid="ignore"):
            return float(np.sum(flows*(1 + y/frequency)**(-frequency*times))) - price
    low, high = -frequency + 1e-9, 10.
    values = [error(low), error(high)]
    if not np.all(np.isfinite(values)) or values[0]*values[1] > 0:
        raise ValueError(f"No yield between {low:.0%} and {high:.0%} reproduces a price of {price:g}")
    return brentq(error, low, high, xtol=1e-14)


def bond_risk(maturity, coupon, ytm, frequency=2, face=100.):
    """Price, Macaulay and modified duration, convexity and DV01 at a yield compounded at the coupon frequency."""
    times, flows = bond_cashflows(maturity, coupon, frequency, face)
    base = 1 + ytm/frequency
    pv = flows*base**(-frequency*times)
    price = float(pv.sum())
    macaulay = float(np.sum(times*pv))/price
    modified = macaulay/base
    convexity = float(np.sum(pv*times*(times + 1/frequency)))/(price*base**2)
    return dict(price=price, macaulay_duration=macaulay, modified_duration=modified,
                convexity=convexity, dv01=modified*price*1e-4)


def black76(forward, strike, t, vol, annuity=1., call=True):
    """Black (1976) lognormal option on a forward. Needs positive forward and strike."""
    if forward <= 0 or strike <= 0:
        raise ValueError("Black's lognormal model needs positive forward and strike. Use the normal model.")
    if t <= 0 or vol <= 0:
        return annuity*max((forward - strike) if call else (strike - forward), 0.)
    w = vol*sqrt(t)
    d1 = log(forward/strike)/w + w/2
    d2 = d1 - w
    sign = 1 if call else -1
    return annuity*sign*(forward*ndtr(sign*d1) - strike*ndtr(sign*d2))


def bachelier(forward, strike, t, vol, annuity=1., call=True):
    """Bachelier normal option on a forward. Valid for negative rates; vol is in rate units."""
    if t <= 0 or vol <= 0:
        return annuity*max((forward - strike) if call else (strike - forward), 0.)
    w = vol*sqrt(t)
    d = (forward - strike)/w
    density = exp(-d*d/2)/sqrt(2*pi)
    sign = 1 if call else -1
    return annuity*(sign*(forward - strike)*ndtr(sign*d) + w*density)


def cap_price(curve, maturity, strike, vol, frequency=4, model="black", floor=False, notional=1.):
    """Cap or floor as a strip of caplets on simply compounded forwards. The first period's rate is fixed and excluded."""
    if model not in ("black", "normal"):
        raise ValueError("Use the black or normal model")
    times, accruals = _schedule(maturity, frequency)
    pricer = black76 if model == "black" else bachelier
    caplets = []
    for end, tau in zip(times, accruals):
        start = end - tau
        if start <= 0:
            continue
        fwd = curve.forward(start, end)
        caplets.append(dict(start=start, end=end, forward=fwd,
                            value=notional*pricer(fwd, strike, start, vol, tau*curve.discount(end), not floor)))
    return dict(value=sum(c["value"] for c in caplets), caplets=caplets)

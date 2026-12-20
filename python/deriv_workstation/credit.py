"""Reduced-form credit: hazard curves, CDS pricing and bootstrapping, and unilateral CVA.

Default arrives at the first jump of a Poisson process with piecewise-constant
intensity. Recovery is a fixed fraction of par. Interest rates come from a
deriv_workstation.rates.Curve, whose forwards are piecewise constant, and are
independent of default. On each segment between payment dates, hazard knots
and curve knots, the discount factor and survival probability are both
exponential, so the protection leg and the premium accrued on default are
integrated exactly, without quadrature error. Times are year fractions. No
calendars or IMM dates are applied.
"""
from dataclasses import dataclass
from math import exp, log

import numpy as np
from scipy.optimize import brentq

from .rates import _schedule


@dataclass(frozen=True)
class HazardCurve:
    times: tuple
    hazards: tuple

    def __post_init__(self):
        t, h = np.asarray(self.times, float), np.asarray(self.hazards, float)
        if t.ndim != 1 or t.size == 0 or t.size != h.size or not np.isfinite(t).all() or not np.isfinite(h).all():
            raise ValueError("Hazard curve needs matching finite knots and intensities")
        if t[0] <= 0 or np.any(np.diff(t) <= 0) or np.any(h < 0):
            raise ValueError("Hazard knots must be positive and increasing, with nonnegative intensities")

    def hazard(self, t):
        """Intensity on the segment containing t. The last intensity continues beyond the last knot."""
        index = np.searchsorted(self.times, t, side="right")
        return np.asarray(self.hazards)[np.minimum(index, len(self.hazards) - 1)]

    def survival(self, t):
        t = np.asarray(t, float)
        knots = np.concatenate([[0.], self.times])
        cumulative = np.concatenate([[0.], np.cumsum(np.diff(knots)*np.asarray(self.hazards))])
        inside = np.interp(t, knots, cumulative)
        beyond = cumulative[-1] + self.hazards[-1]*(t - knots[-1])
        value = np.exp(-np.where(t > knots[-1], beyond, inside))
        return float(value) if value.ndim == 0 else value


def _segment(k, width):
    """Integrals over [0, width] of exp(-k u) and u exp(-k u), with series for small k."""
    x = k*width
    if abs(x) < 1e-6:
        return width*(1 - x/2 + x*x/6), width*width*(.5 - x/3 + x*x/8)
    e = exp(-x)
    return (1 - e)/k, (1 - e*(1 + x))/(k*k)


def cds_legs(discount, credit, maturity, recovery=.4, frequency=4):
    """Protection leg, risky annuity with accrued premium on default, and par spread. Notional 1."""
    if not 0 <= recovery < 1:
        raise ValueError("Recovery must lie in [0, 1)")
    pay, accruals = _schedule(maturity, frequency)
    knots = set(pay) | {t for t in credit.times if t < maturity} | {t for t in discount.times if t < maturity}
    protection = annuity = 0.
    for end, tau in zip(pay, accruals):
        start = end - tau
        edges = sorted({start, end} | {t for t in knots if start < t < end})
        accrued = 0.
        for a, b in zip(edges[:-1], edges[1:]):
            width = b - a
            lam = float(credit.hazard(a + width/2))
            fwd = -log(discount.discount(b)/discount.discount(a))/width
            base = discount.discount(a)*credit.survival(a)*lam
            level, slope = _segment(fwd + lam, width)
            protection += (1 - recovery)*base*level
            accrued += base*((a - start)*level + slope)
        annuity += tau*discount.discount(end)*credit.survival(end) + accrued
    return dict(protection=protection, risky_annuity=annuity, par_spread=protection/annuity)


def cds_value(discount, credit, maturity, spread, recovery=.4, frequency=4, notional=1.):
    """Value to the protection buyer paying the running spread."""
    legs = cds_legs(discount, credit, maturity, recovery, frequency)
    return notional*(legs["protection"] - spread*legs["risky_annuity"])


def bootstrap_hazards(discount, quotes, recovery=.4, frequency=4):
    """Piecewise-constant intensities that reprice (maturity, par spread) quotes in order."""
    quotes = sorted(quotes)
    if not quotes or len({m for m, _ in quotes}) != len(quotes) or quotes[0][0] <= 0:
        raise ValueError("Supply quotes with distinct positive maturities")
    times, hazards = [], []
    for maturity, spread in quotes:
        if spread <= 0:
            raise ValueError("Par spreads must be positive")

        def error(h):
            trial = HazardCurve(tuple(times + [maturity]), tuple(hazards + [h]))
            return cds_legs(discount, trial, maturity, recovery, frequency)["par_spread"] - spread
        hi = 1.
        while error(hi) < 0:
            hi *= 2
            if hi > 1e3:
                raise ValueError("Spread quotes imply an unbounded default intensity")
        if error(0.) > 0:
            raise ValueError("Spread quotes cannot be fitted with a nonnegative intensity")
        hazards.append(brentq(error, 0., hi, xtol=1e-15, rtol=1e-14))
        times.append(maturity)
    return HazardCurve(tuple(times), tuple(hazards))


def cva(discount, credit, times, expected_exposure, recovery=.4):
    """Unilateral CVA from expected positive exposure at given times.

    Exposure is assumed constant on each interval, at the average of its end
    values. Default is assumed independent of exposure, which excludes wrong-way risk.
    """
    t = np.asarray(times, float)
    ee = np.asarray(expected_exposure, float)
    if t.ndim != 1 or t.size != ee.size or t.size < 2 or t[0] < 0 or np.any(np.diff(t) <= 0) or np.any(ee < 0):
        raise ValueError("Exposure needs increasing nonnegative times and nonnegative values")
    if not 0 <= recovery < 1:
        raise ValueError("Recovery must lie in [0, 1)")
    total = 0.
    contributions = []
    for a, b, ea, eb in zip(t[:-1], t[1:], ee[:-1], ee[1:]):
        edges = sorted({a, b} | {k for k in credit.times if a < k < b} | {k for k in discount.times if a < k < b})
        part = 0.
        for x, y in zip(edges[:-1], edges[1:]):
            width = y - x
            lam = float(credit.hazard(x + width/2))
            fwd = -log(discount.discount(y)/discount.discount(x))/width
            part += discount.discount(x)*credit.survival(x)*lam*_segment(fwd + lam, width)[0]
        value = (1 - recovery)*.5*(ea + eb)*part
        contributions.append(dict(start=float(a), end=float(b), cva=value))
        total += value
    return dict(cva=total, contributions=contributions)

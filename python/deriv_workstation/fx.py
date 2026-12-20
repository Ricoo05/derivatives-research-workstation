"""FX forwards and Garman-Kohlhagen options with market delta conventions.

Spot is domestic currency per unit of foreign currency. Rates are continuously
compounded, domestic r_d and foreign r_f. Prices are in domestic currency per
unit of foreign notional. Delta conventions follow Reiswich and Wystup (2010):
spot, forward, and their premium-adjusted versions, which subtract the premium
paid in foreign currency.
"""
from math import exp, log, sqrt

from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr, ndtri

from . import Contract, price

CONVENTIONS = ("spot", "forward", "premium_adjusted_spot", "premium_adjusted_forward")
ATM = ("forward", "delta_neutral")


def _check(spot, t, vol=None):
    if spot <= 0 or t <= 0 or (vol is not None and vol <= 0):
        raise ValueError("Spot, maturity and volatility must be positive")


def fx_forward(spot, t, rd, rf):
    """Covered interest parity forward."""
    _check(spot, t)
    return spot*exp((rd - rf)*t)


def garman_kohlhagen(spot, strike, t, rd, rf, vol, call=True):
    """Black-Scholes with the foreign rate as the continuous yield."""
    _check(spot, t, vol)
    return price(Contract(spot, strike, t, rd, rf, vol, call))


def _d(spot, strike, t, rd, rf, vol):
    w = vol*sqrt(t)
    d1 = (log(spot/strike) + (rd - rf)*t)/w + w/2
    return d1, d1 - w


def delta(spot, strike, t, rd, rf, vol, call=True, convention="spot"):
    """Delta in units of foreign notional under the chosen convention."""
    _check(spot, t, vol)
    if convention not in CONVENTIONS:
        raise ValueError(f"Unknown delta convention. Use one of {', '.join(CONVENTIONS)}")
    d1, d2 = _d(spot, strike, t, rd, rf, vol)
    sign = 1 if call else -1
    forward_delta = sign*ndtr(sign*d1)
    if convention == "forward":
        return forward_delta
    if convention == "spot":
        return exp(-rf*t)*forward_delta
    adjusted = sign*(strike/fx_forward(spot, t, rd, rf))*ndtr(sign*d2)
    return adjusted if convention == "premium_adjusted_forward" else exp(-rf*t)*adjusted


def strike_from_delta(target, spot, t, rd, rf, vol, call=True, convention="spot"):
    """Strike with the given delta. Premium-adjusted call deltas are not monotone in strike.

    For those the strike on the upper branch, above the delta maximum, is returned:
    the market choice for out-of-the-money calls.
    """
    _check(spot, t, vol)
    if convention not in CONVENTIONS:
        raise ValueError(f"Unknown delta convention. Use one of {', '.join(CONVENTIONS)}")
    sign = 1 if call else -1
    forward = fx_forward(spot, t, rd, rf)
    w = vol*sqrt(t)
    scale = exp(-rf*t) if convention in ("spot", "premium_adjusted_spot") else 1.
    unit = target/scale
    if not 0 < sign*unit < 1:
        raise ValueError("Delta lies outside the attainable range for this convention")
    if convention in ("spot", "forward"):
        return forward*exp(-sign*ndtri(sign*unit)*w + w*w/2)

    def error(log_k):
        return delta(spot, exp(log_k), t, rd, rf, vol, call, convention) - target
    simple = log(forward) - sign*ndtri(sign*unit)*w + w*w/2
    if not call:
        # The premium-adjusted put delta is monotone and below the unadjusted one in magnitude.
        lo, hi = simple, log(forward) + 10*w
        if error(lo)*error(hi) > 0:
            lo = log(forward) - 10*w
        return exp(brentq(error, lo, hi, xtol=1e-14))
    peak = minimize_scalar(lambda x: -delta(spot, exp(x), t, rd, rf, vol, True, convention),
                           bounds=(log(forward) - 10*w, log(forward) + 10*w), method="bounded",
                           options=dict(xatol=1e-12))
    if -peak.fun < target:
        raise ValueError("Premium-adjusted call delta never reaches this level")
    return exp(brentq(error, peak.x, simple, xtol=1e-14))


def atm_strike(spot, t, rd, rf, vol, convention="delta_neutral", premium_adjusted=False):
    """At-the-money forward, or the delta-neutral straddle strike."""
    _check(spot, t, vol)
    if convention not in ATM:
        raise ValueError(f"Unknown ATM convention. Use one of {', '.join(ATM)}")
    forward = fx_forward(spot, t, rd, rf)
    if convention == "forward":
        return forward
    return forward*exp((-.5 if premium_adjusted else .5)*vol*vol*t)

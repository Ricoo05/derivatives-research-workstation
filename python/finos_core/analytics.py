"""European options with continuously compounded flat rates and yields."""
from math import exp, log, sqrt, pi
import numpy as np
from scipy.optimize import brentq, bisect
from scipy.special import ndtr
from . import Contract, price

class UnidentifiableVolatility(ValueError):
    """The quote fixes no volatility to the requested relative accuracy.

    upper is the largest volatility whose time value stays within the
    rounding resolution of the quote, so every volatility in [0, upper]
    reproduces it. It is None when the time value is resolved but its rounding
    still leaves the volatility imprecise.
    """

    def __init__(self, message, upper):
        super().__init__(message)
        self.upper = upper


# Relative volatility accuracy that rounding of the quote must permit.
IDENTIFICATION_TOLERANCE = 1e-6


def implied_vol(target, s, k, t, r, q, call=True, method="brent", *, intrinsic="raise"):
    """Invert a Black-Scholes-Merton price for its volatility.

    The time value is inverted on the out-of-the-money side of put-call parity.
    A quote equal to its lower bound (intrinsic value or zero) is reproduced by
    every volatility up to some positive level, so it identifies no volatility.
    By default that raises UnidentifiableVolatility, a ValueError. With
    intrinsic="zero" it returns 0.0, the infimum of the consistent set and the
    previous behaviour. A positive time value too close to the rounding
    resolution of the quote, which is 4 ulp of max(quote, intrinsic), raises
    UnidentifiableVolatility when that rounding moves the volatility by more than
    IDENTIFICATION_TOLERANCE relative.
    """
    if method not in ("brent", "bisection", "newton"):
        raise ValueError("Unknown inversion method")
    if intrinsic not in ("raise", "zero"):
        raise ValueError("intrinsic must be 'raise' or 'zero'")
    if t <= 0 or min(s,k) <= 0 or not np.isfinite([target,s,k,t,r,q]).all():
        raise ValueError("Finite inputs, positive maturity, spot and strike required")
    a,b = s*exp(-q*t), k*exp(-r*t)
    lower,upper = (max(a-b,0),a) if call else (max(b-a,0),b)
    if target < lower or target >= upper:
        raise ValueError("Price outside finite implied-volatility bounds")
    otm_call = a <= b
    # Absolute rounding in the time value: the quote and the subtracted intrinsic value.
    resolution = 4*np.finfo(float).eps*max(target, lower)

    def time_value(v):
        return price(Contract(s,k,t,r,q,v,otm_call))

    def consistent_upper():
        # Largest volatility whose time value is still within the resolution.
        level = max(resolution, np.finfo(float).tiny)
        hi = 1.
        while time_value(hi) <= level:
            hi *= 2
        return brentq(lambda v: time_value(v)-level, 0, hi, xtol=1e-15)

    premium = target - lower
    if premium == 0:
        if intrinsic == "zero":
            return 0.
        bound = consistent_upper()
        raise UnidentifiableVolatility(
            f"The quote equals its {'intrinsic value' if lower else 'zero lower bound'} to floating-point "
            f"resolution. Every volatility up to {bound:.6g} reproduces it.", bound)
    vol = _invert(time_value, premium, a, s, k, t, r, q, method)
    d1 = (log(s/k)+(r-q+.5*vol**2)*t)/(vol*sqrt(t)) if vol > 0 else np.inf
    vega = a*sqrt(t/(2*pi))*exp(-.5*d1*d1) if np.isfinite(d1) else 0.
    if resolution > 0 and not (vega > 0 and resolution/vega <= IDENTIFICATION_TOLERANCE*vol):
        bound = consistent_upper() if resolution >= premium else None
        raise UnidentifiableVolatility(
            f"The time value {premium:.3g} is within rounding of the quote ({resolution:.3g}). "
            f"Volatility near {vol:.6g} is not identified to relative accuracy "
            f"{IDENTIFICATION_TOLERANCE:g}.", bound)
    return vol


def _invert(time_value, premium, a, s, k, t, r, q, method):
    def error(v):
        return time_value(v)-premium
    hi=1.
    while error(hi)<0:
        hi *= 2
    if method=="newton":
        lo,vol=0.,min(.2,hi/2)
        for _ in range(80):
            diff=error(vol)
            if diff == 0:
                return vol
            if diff>0: hi=vol
            else: lo=vol
            d1=(log(s/k)+(r-q+.5*vol**2)*t)/(vol*sqrt(t))
            vega=a*sqrt(t/(2*pi))*exp(-.5*d1**2)
            if hi-lo <= 1e-13:
                return (lo+hi)/2
            step=vol-diff/vega if vega>0 and abs(diff)<vega*(hi-lo) else lo
            vol=step if lo<step<hi else (lo+hi)/2
    return (bisect if method=="bisection" else brentq)(error,0,hi,xtol=1e-13)

def greeks(s,k,t,r,q,v,call=True):
    if min(s,k,t,v)<=0:
        raise ValueError("Smooth Greeks require positive spot, strike, maturity and volatility")
    w=v*sqrt(t)
    d1=(log(s/k)+(r-q)*t)/w+w/2
    d2=d1-w
    dq,dr=exp(-q*t),exp(-r*t)
    density=exp(-d1*d1/2)/sqrt(2*pi)
    sign=1 if call else -1
    delta=sign*dq*ndtr(sign*d1)
    gamma=dq*density/(s*w)
    vega=s*dq*density*sqrt(t)
    drift=(2*(r-q)*t-d2*w)/(2*t*w)
    return dict(delta=delta,gamma=gamma,vega=vega,
                theta=-s*dq*density*v/(2*sqrt(t))+q*s*delta-sign*r*k*dr*ndtr(sign*d2),
                rho=sign*k*t*dr*ndtr(sign*d2),vanna=-dq*density*d2/v,
                volga=vega*d1*d2/v,speed=-gamma*(1+d1/w)/s,
                # Calendar-time decay, like theta: minus the derivative in maturity.
                charm=sign*q*dq*ndtr(sign*d1)-dq*density*drift,
                color=gamma*(q+1/(2*t)+d1*drift),
                zomma=gamma*(d1*d2-1)/v)

def forward(s,k,t,r,q):
    return s*exp(-q*t)-k*exp(-r*t)

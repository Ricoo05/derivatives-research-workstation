"""European options with continuously compounded flat rates and yields."""
from math import exp, log, sqrt, pi
import numpy as np
from scipy.optimize import brentq, bisect
from scipy.special import ndtr
from . import Contract, price

def implied_vol(target, s, k, t, r, q, call=True, method="brent"):
    if method not in ("brent", "bisection", "newton"):
        raise ValueError("Unknown inversion method")
    if t <= 0 or min(s,k) <= 0 or not np.isfinite([target,s,k,t,r,q]).all():
        raise ValueError("Finite inputs, positive maturity, spot and strike required")
    a,b = s*exp(-q*t), k*exp(-r*t)
    lower,upper = (max(a-b,0),a) if call else (max(b-a,0),b)
    if target < lower or target >= upper:
        raise ValueError("Price outside finite implied-volatility bounds")
    if target == lower:
        return 0.
    # Invert the time value on the out-of-the-money side of put-call parity.
    premium = target - lower
    def error(v):
        return price(Contract(s,k,t,r,q,v,a <= b))-premium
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
    return dict(delta=delta,gamma=gamma,vega=vega,
                theta=-s*dq*density*v/(2*sqrt(t))+q*s*delta-sign*r*k*dr*ndtr(sign*d2),
                rho=sign*k*t*dr*ndtr(sign*d2),vanna=-dq*density*d2/v,
                volga=vega*d1*d2/v,speed=-gamma*(1+d1/w)/s)

def forward(s,k,t,r,q):
    return s*exp(-q*t)-k*exp(-r*t)

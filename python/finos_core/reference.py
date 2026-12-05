"""Portable NumPy reference engine. Same units and call signatures as the C++ engine."""
from dataclasses import dataclass
from math import erf,erfc,exp,isfinite,log,sqrt
import numpy as np

@dataclass(frozen=True)
class Contract:
    spot:float
    strike:float
    years:float
    rate:float
    dividend:float
    vol:float
    call:bool
    def __post_init__(self):
        if not all(isfinite(x) for x in vars(self).values()) or min(self.spot,self.strike)<=0 or min(self.years,self.vol)<0:
            raise ValueError("Invalid contract")

def _cdf(x): return .5*erfc(-x/sqrt(2))

def _log_ratio(a,b):
    ratio=a/b
    return log(ratio) if 0<ratio<float("inf") else log(a)-log(b)

def price(c):
    a,b=c.spot*exp(-c.dividend*c.years),c.strike*exp(-c.rate*c.years)
    if not (0<a<float("inf") and 0<b<float("inf")):
        raise ValueError("Discounted inputs outside representable range")
    w=c.vol*sqrt(c.years)
    intrinsic=max(0.,a-b if c.call else b-a)
    if w==0: return intrinsic
    if a==b: return a*erf(w/sqrt(8))
    d=_log_ratio(a,b)/w+w/2
    extrinsic=a*_cdf(d)-b*_cdf(d-w) if a<=b else b*_cdf(w-d)-a*_cdf(-d)
    return intrinsic+max(0.,extrinsic)

def digital(c):
    w=c.vol*sqrt(c.years)
    m=_log_ratio(c.spot,c.strike)+(c.rate-c.dividend)*c.years
    sign=1 if c.call else -1
    return exp(-c.rate*c.years)*(_cdf(sign*(m/w-w/2)) if w else float(sign*m>0))

def monte_carlo(c,paths,seed,antithetic,threads):
    if not 4<=paths<=100_000_000 or (antithetic and paths%2) or not 1<=threads<=64:
        raise ValueError("Invalid simulation size")
    count=paths//2 if antithetic else paths
    rng=np.random.default_rng(seed)
    width=c.vol*sqrt(c.years)
    base=c.spot*exp((c.rate-c.dividend-.5*c.vol**2)*c.years)
    sign=1 if c.call else -1
    def payoff(z):
        return exp(-c.rate*c.years)*np.maximum(sign*(base*np.exp(width*z)-c.strike),0)
    mean,m2,n=0.,0.,0
    while n<count:
        batch=min(32768,count-n)
        z=rng.standard_normal(batch)
        obs=(payoff(z)+payoff(-z))/2 if antithetic else payoff(z)
        delta=obs.mean()-mean
        m2+=np.var(obs)*batch+delta**2*n*batch/(n+batch)
        mean+=delta*batch/(n+batch)
        n+=batch
    return float(mean),float(sqrt(m2/(n*(n-1))))

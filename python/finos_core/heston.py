"""Stable-ratio Heston characteristic function and fixed Gauss-Legendre inversion."""
from functools import lru_cache
from time import perf_counter
import numpy as np
from scipy.special import roots_legendre
from scipy.optimize import least_squares
from .analytics import implied_vol

@lru_cache
def nodes(order,cutoff):
    x,w=roots_legendre(order)
    return (x+1)*cutoff/2,w*cutoff/2

def heston_calls(s,strikes,t,r,q,params,order=128,cutoff=180):
    kappa,theta,xi,rho,v0=params
    strikes=np.atleast_1d(strikes).astype(float)
    if min(kappa,theta,xi,v0,s,t)<=0 or abs(rho)>=1 or np.any(strikes<=0):
        raise ValueError("Invalid Heston parameters")
    u,w=nodes(order,cutoff)
    forward=s*np.exp((r-q)*t)
    def cf(z):
        b=kappa-rho*xi*1j*z
        d=np.sqrt(b*b+xi*xi*(z*z+1j*z))
        g=(b-d)/(b+d)
        e=np.exp(-d*t)
        A=kappa*theta/xi**2*((b-d)*t-2*(np.log1p(-g*e)-np.log1p(-g)))
        B=(b-d)/xi**2*(-np.expm1(-d*t))/(1-g*e)
        return np.exp(A+B*v0)
    phase=np.exp(1j*np.outer(np.log(forward/strikes),u))/(1j*u)
    p1=.5+(phase*cf(u-1j)).real@w/np.pi
    p2=.5+(phase*cf(u)).real@w/np.pi
    return np.exp(-r*t)*(forward*p1-strikes*p2)

def surface(s,strikes,tenors,r,q,params):
    prices=np.array([heston_calls(s,strikes,t,r,q,params) for t in tenors])
    fine=np.array([heston_calls(s,strikes,t,r,q,params,192,300) for t in tenors])
    if np.max(np.abs(prices-fine))>2e-6*s:
        raise ValueError("Fourier integration failed refinement check")
    vols=np.array([[implied_vol(p,s,k,t,r,q) for k,p in zip(strikes,row,strict=True)]
                  for t,row in zip(tenors,fine,strict=True)])
    slopes=np.diff(fine,axis=1)/np.diff(strikes)
    # Compare total variance at common forward log-moneyness by interpolation.
    m=np.array([np.log(strikes/(s*np.exp((r-q)*t))) for t in tenors])
    common=np.linspace(max(row.min() for row in m),min(row.max() for row in m),len(strikes))
    total=np.array([np.interp(common,x,row**2*t) for x,row,t in zip(m,vols,tenors,strict=True)])
    checks=dict(monotonicity=int((slopes>1e-9).sum()),convexity=int((np.diff(slopes,axis=1)<-1e-9).sum()),
                calendar=int((np.diff(total,axis=0)<-1e-9).sum()))
    return dict(strikes=list(strikes),tenors=list(tenors),vol=vols.tolist(),prices=fine.tolist(),violations=checks)

def calibrate(s,strikes,tenors,r,q,observed,initial):
    start=perf_counter()
    observed=np.asarray(observed,dtype=float)
    if observed.shape!=(len(tenors),len(strikes)) or not np.isfinite(observed).all():
        raise ValueError("Observed price matrix must match strikes and maturities")
    def residual(x):
        model=np.array([heston_calls(s,strikes,t,r,q,x) for t in tenors])
        return (model-observed).ravel()
    result=least_squares(residual,initial,bounds=([.1,.005,.05,-.95,.005],[8,.25,1.5,.95,.25]),max_nfev=150)
    singular=np.linalg.svd(result.jac,compute_uv=False)
    return dict(parameters=result.x.tolist(),success=bool(result.success),message=result.message,
                evaluations=result.nfev,rmse=float(np.sqrt(np.mean(result.fun**2))),
                residuals=result.fun.reshape(observed.shape).tolist(),seconds=perf_counter()-start,
                condition=float(singular[0]/max(singular[-1],1e-20)))

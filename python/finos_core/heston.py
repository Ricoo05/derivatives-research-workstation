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

def _validate_parameters(params):
    kappa, theta, xi, rho, v0 = params
    if not np.isfinite(params).all() or min(kappa, theta, xi, v0) <= 0 or abs(rho) >= 1:
        raise ValueError("Invalid Heston parameters")


def _forward_cf(z, t, params):
    """Characteristic function of log(S_T / F_0,T) on the selected contour."""
    kappa, theta, xi, rho, v0 = params
    b = kappa - rho*xi*1j*z
    u = z*z + 1j*z
    d = np.sqrt(b*b + xi*xi*u)
    # Rationalize b - d when the subtraction would cancel. The decaying
    # exponential formulation takes the logarithms individually.
    minus = b - d
    right = (b.real > 0) & (np.abs(minus) < 1e-8*np.abs(b))
    minus[right] = -xi*xi*u[right] / (b[right] + d[right])
    stable = right | (np.abs(d*t) < 1e-7)
    constant = np.empty_like(d)
    variance_term = np.empty_like(d)
    regular = ~stable
    g = minus[regular] / (b[regular] + d[regular])
    moved = -np.expm1(-d[regular]*t)
    decayed = g*np.exp(-d[regular]*t)
    constant[regular] = minus[regular]*t - 2*(np.log1p(-decayed) - np.log1p(-g))
    variance_term[regular] = minus[regular]/(xi*xi) * moved/(1 - decayed)
    # χ = (1-exp(-d*t))/d is finite even where the ratio in g is singular.
    # Compute t-χ directly near d=0 to retain the small affine term.
    dt = d[stable]*t
    small = np.abs(dt) < 1e-4
    integral = np.empty_like(dt)
    shortfall = np.empty_like(dt)
    x = dt[small]
    shortfall[small] = t*x*(.5 - x/6 + x*x/24)
    integral[small] = t - shortfall[small]
    integral[~small] = -t*np.expm1(-dt[~small])/dt[~small]
    shortfall[~small] = t - integral[~small]
    shift = .5*minus[stable]*integral
    small = np.abs(shift) < 1e-4
    x = shift[small]
    remainder = np.empty_like(shift)
    remainder[small] = x*x*(.5 - x/3 + x*x/4)
    remainder[~small] = shift[~small] - np.log1p(shift[~small])
    constant[stable] = minus[stable]*shortfall + 2*remainder
    variance_term[stable] = -.5*u[stable]*integral/(1 + shift)
    return np.exp(kappa*theta/(xi*xi)*constant + variance_term*v0)


# Bound on the discarded Fourier tail per unit of forward and strike notional.
TAIL_TOLERANCE = 1e-10
# Largest Gauss-Legendre rule the automatic range extension may use.
MAX_ORDER = 1 << 15
_DOUBLINGS = np.exp2(np.arange(40))


def _extended_rule(order, cutoff, t, params):
    """Double the integration range at fixed node density until the tail is negligible.

    For decreasing |phi|, the integral of |phi(u)|/u over [c, inf) is at most
    log(2) * sum_k |phi(c 2^k)|. Both the P1 and P2 integrands are bounded this way.
    Where the default range already meets the bound the rule is unchanged.
    """
    edges = cutoff*_DOUBLINGS
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        magnitude = np.maximum(np.abs(_forward_cf(edges-1j, t, params)),
                               np.abs(_forward_cf(edges.astype(complex), t, params)))
    magnitude = np.where(np.isfinite(magnitude), magnitude, np.inf)
    # tails[j] bounds the integral beyond the j-th doubled cutoff.
    tails = np.log(2)*np.cumsum(magnitude[::-1])[::-1]/np.pi
    for doubling, tail in enumerate(tails[:-1]):
        if tail <= TAIL_TOLERANCE:
            return order << doubling, cutoff*2**doubling, float(tail)
        if order << (doubling+1) > MAX_ORDER:
            break
    raise ValueError("Heston characteristic function decays too slowly for Fourier inversion "
                     "at this maturity and parameter set")


def heston_calls(s,strikes,t,r,q,params,order=128,cutoff=180):
    """Price European calls by Gauss-Legendre inversion of the Heston characteristic function.

    order and cutoff are the minimum rule. At short maturities the characteristic
    function decays slowly, so the range is doubled at the same node density until
    the truncated tail is below TAIL_TOLERANCE. Prices outside the no-arbitrage
    bounds raise ValueError instead of being returned.
    """
    _validate_parameters(params)
    strikes=np.atleast_1d(strikes).astype(float)
    if (not np.isfinite([s,t,r,q,cutoff]).all() or min(s,t,cutoff)<=0
            or strikes.ndim!=1 or not strikes.size or not np.isfinite(strikes).all()
            or np.any(strikes<=0) or not isinstance(order,(int,np.integer)) or order<2):
        raise ValueError("Invalid Heston parameters")
    order,cutoff,_=_extended_rule(int(order),float(cutoff),t,params)
    u,w=nodes(order,cutoff)
    forward=s*np.exp((r-q)*t)
    phase=np.exp(1j*np.outer(np.log(forward/strikes),u))/(1j*u)
    p1=.5+(phase*_forward_cf(u-1j,t,params)).real@w/np.pi
    p2=.5+(phase*_forward_cf(u,t,params)).real@w/np.pi
    calls=np.exp(-r*t)*(forward*p1-strikes*p2)
    if not np.isfinite(calls).all():
        raise ValueError("Heston transform exceeds numerical range")
    prepaid=s*np.exp(-q*t)
    discounted=strikes*np.exp(-r*t)
    slack=1e-8*np.maximum(prepaid,discounted)
    if np.any(calls<np.maximum(prepaid-discounted,0)-slack) or np.any(calls>prepaid+slack):
        raise ValueError("Heston Fourier prices violate no-arbitrage bounds. Increase the quadrature order.")
    return calls

def surface(s,strikes,tenors,r,q,params):
    strikes,tenors=_quote_grid(strikes,tenors)
    prices=np.array([heston_calls(s,strikes,t,r,q,params) for t in tenors])
    fine=np.array([heston_calls(s,strikes,t,r,q,params,192,300) for t in tenors])
    if np.max(np.abs(prices-fine))>2e-6*s:
        raise ValueError("Fourier integration failed refinement check")
    vols=np.array([[implied_vol(p,s,k,t,r,q) for k,p in zip(strikes,row,strict=True)]
                  for t,row in zip(tenors,fine,strict=True)])
    slopes=np.diff(fine,axis=1)/np.diff(strikes)
    # Compare total variance at common forward log-moneyness by interpolation.
    m=np.array([np.log(strikes/(s*np.exp((r-q)*t))) for t in tenors])
    calendar = None
    left,right=m[:,0].max(),m[:,-1].min()
    if len(tenors)>1 and left <= right:
        # The difference of two linear interpolants attains its minimum at a knot.
        common=np.unique(m[(m>=left)&(m<=right)])
        total=np.array([np.interp(common,x,row**2*t) for x,row,t in zip(m,vols,tenors,strict=True)])
        calendar=int((np.diff(total,axis=0)<-1e-9).sum())
    checks=dict(monotonicity=int((slopes>1e-9).sum()) if len(strikes)>1 else None,
                convexity=int((np.diff(slopes,axis=1)<-1e-9).sum()) if len(strikes)>2 else None,
                calendar=calendar)
    return dict(strikes=list(strikes),tenors=list(tenors),vol=vols.tolist(),prices=fine.tolist(),violations=checks)

def _quote_grid(strikes,tenors):
    axes=[np.asarray(values,dtype=float) for values in (strikes,tenors)]
    for axis in axes:
        if (axis.ndim!=1 or not axis.size or not np.isfinite(axis).all()
                or np.any(axis<=0) or np.any(np.diff(axis)<=0)):
            raise ValueError("Strike and maturity axes must be finite, positive and strictly increasing")
    return axes

def calibrate(s,strikes,tenors,r,q,observed,initial):
    start=perf_counter()
    strikes,tenors=_quote_grid(strikes,tenors)
    observed=np.asarray(observed,dtype=float)
    if observed.shape!=(len(tenors),len(strikes)) or not np.isfinite(observed).all():
        raise ValueError("Observed price matrix must match strikes and maturities")
    if observed.size < 5:
        raise ValueError("Five Heston parameters require at least five independent quotes")
    prepaid=s*np.exp(-q*tenors[:,None])
    intrinsic=np.maximum(prepaid-strikes*np.exp(-r*tenors[:,None]),0)
    if np.any(observed<intrinsic) or np.any(observed>prepaid):
        raise ValueError("Observed call violates European price bounds")
    def residual(x):
        model=np.array([heston_calls(s,strikes,t,r,q,x) for t in tenors])
        return (model-observed).ravel()
    result=least_squares(residual,initial,bounds=([.1,.005,.05,-.95,.005],[8,.25,1.5,.95,.25]),max_nfev=150)
    singular=np.linalg.svd(result.jac,compute_uv=False)
    rank=int(np.linalg.matrix_rank(result.jac))
    refined=np.array([heston_calls(s,strikes,t,r,q,result.x,192,300) for t in tenors])
    fine_residual=refined-observed
    difference=float(np.max(np.abs(fine_residual.ravel()-result.fun)))
    validated=difference<=2e-6*s
    message=result.message if validated else "Fourier prices failed integration refinement at the fitted parameters"
    if rank < 5:
        message+=". Quotes do not identify all five parameter directions."
    return dict(parameters=result.x.tolist(),success=bool(result.success and validated and rank==5),message=message,
                evaluations=result.nfev,rmse=float(np.sqrt(np.mean(fine_residual**2))),
                residuals=fine_residual.tolist(),seconds=perf_counter()-start,rank=rank,
                refinement_error=difference,condition=float(singular[0]/singular[-1]) if rank==5 else None)

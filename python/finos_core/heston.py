"""Stable-ratio Heston characteristic function and composite Gauss-Legendre inversion."""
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


# Target for the estimated Fourier tail beyond the cutoff, per unit of forward and strike.
TAIL_TOLERANCE = 1e-10
# Largest change between a rule and the rule with panels of half the width, relative to the price scale.
ORDER_TOLERANCE = 1e-9
# Largest total node count of the composite rule. A caller's single-panel order may not exceed MAX_PANEL_ORDER.
MAX_ORDER = 1 << 16
MAX_PANEL_ORDER = 2048
_DOUBLINGS = np.exp2(np.arange(40))


def _composite(order, cutoff, panels):
    """Repeat an order-point Gauss-Legendre rule on equal panels of [0, cutoff].

    One panel is the original rule nodes(order, cutoff). More panels keep the
    node generation cost of a single order-point rule.
    """
    x, w = nodes(order, cutoff/panels)
    offsets = np.arange(panels)*(cutoff/panels)
    return (offsets[:, None] + x).ravel(), np.tile(w, panels)


def _extended_rule(order, cutoff, t, params):
    """Return panels and range after doubling the range at fixed node density.

    The range doubles, one panel at a time, until the tail estimate
    log(2) * sum_k |phi(c 2^k)| / pi over dyadic samples beyond c is below
    TAIL_TOLERANCE. It bounds the discarded integral of |phi(u)|/u only where
    |phi| is nonincreasing beyond c. That condition is checked on the same samples,
    and the range keeps growing while it fails. This is numerical evidence, not a
    proof. Heston |phi| decays like a Gaussian at moderate u and exponentially for
    large u when vol of vol is positive. Prices are also checked against the
    no-arbitrage bounds. Where the default range meets the target the rule is unchanged.
    """
    edges = cutoff*_DOUBLINGS
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        magnitude = np.maximum(np.abs(_forward_cf(edges-1j, t, params)),
                               np.abs(_forward_cf(edges.astype(complex), t, params)))
    magnitude = np.where(np.isfinite(magnitude), magnitude, np.inf)
    # tails[j] estimates the integral beyond the j-th doubled cutoff.
    tails = np.log(2)*np.cumsum(magnitude[::-1])[::-1]/np.pi
    # rising[j] is true when |phi| increases anywhere among the samples from j on.
    rising = np.r_[np.maximum.accumulate((np.diff(magnitude) > 0)[::-1])[::-1], False]
    for doubling, tail in enumerate(tails[:-1]):
        if tail <= TAIL_TOLERANCE and not rising[doubling]:
            return 1 << doubling, cutoff*2**doubling, float(tail)
        if order << (doubling+1) > MAX_ORDER:
            break
    raise ValueError("Heston characteristic function decays too slowly for Fourier inversion "
                     "at this maturity and parameter set")


def _inversion(forward, strikes, t, params, order, cutoff, panels):
    u,w=_composite(order,cutoff,panels)
    phase=np.exp(1j*np.outer(np.log(forward/strikes),u))/(1j*u)
    p1=.5+(phase*_forward_cf(u-1j,t,params)).real@w/np.pi
    p2=.5+(phase*_forward_cf(u,t,params)).real@w/np.pi
    return forward*p1-strikes*p2


def heston_calls(s,strikes,t,r,q,params,order=128,cutoff=180):
    """Price European calls by Gauss-Legendre inversion of the Heston characteristic function.

    order and cutoff define the minimum rule: order points on [0, cutoff], order at
    most MAX_PANEL_ORDER. The range grows in panels of that width until the
    estimated truncated tail is below TAIL_TOLERANCE, which matters at short
    maturities. Each panel is then split in half until two successive rules
    agree within ORDER_TOLERANCE of max(F, K). This resolves the phase oscillation
    for strikes far from the forward. The coarser rule of the agreeing pair is
    returned, so results that were already resolved are unchanged. A rule that
    cannot meet either target within MAX_ORDER total nodes raises ValueError.

    Clipping policy: prices within 1e-8 of max(S e^{-qt}, K e^{-rt}) outside the
    European bounds max(S e^{-qt} - K e^{-rt}, 0) <= C <= S e^{-qt} are rounding
    and are clipped onto the bounds. Larger violations raise ValueError.
    """
    _validate_parameters(params)
    strikes=np.atleast_1d(strikes).astype(float)
    if (not np.isfinite([s,t,r,q,cutoff]).all() or min(s,t,cutoff)<=0
            or strikes.ndim!=1 or not strikes.size or not np.isfinite(strikes).all()
            or np.any(strikes<=0) or not isinstance(order,(int,np.integer)) or order<2):
        raise ValueError("Invalid Heston parameters")
    if order>MAX_PANEL_ORDER:
        raise ValueError(f"Heston quadrature order must not exceed {MAX_PANEL_ORDER}")
    order=int(order)
    panels,cutoff,_=_extended_rule(order,float(cutoff),t,params)
    forward=s*np.exp((r-q)*t)
    scale=np.maximum(forward,strikes)
    undiscounted=_inversion(forward,strikes,t,params,order,cutoff,panels)
    while True:
        if 2*panels*order>MAX_ORDER:
            raise ValueError("Heston Fourier inversion did not converge within the quadrature limit. "
                             "Strikes may be too far from the forward.")
        panels*=2
        finer=_inversion(forward,strikes,t,params,order,cutoff,panels)
        if np.all(np.abs(finer-undiscounted)<=ORDER_TOLERANCE*scale):
            break
        undiscounted=finer
    calls=np.exp(-r*t)*undiscounted
    if not np.isfinite(calls).all():
        raise ValueError("Heston transform exceeds numerical range")
    prepaid=s*np.exp(-q*t)
    discounted=strikes*np.exp(-r*t)
    lower=np.maximum(prepaid-discounted,0)
    slack=1e-8*np.maximum(prepaid,discounted)
    if np.any(calls<lower-slack) or np.any(calls>prepaid+slack):
        raise ValueError("Heston Fourier prices violate no-arbitrage bounds")
    return np.clip(calls,lower,prepaid)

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

HESTON_NAMES=("kappa","theta","xi","rho","v0")
HESTON_LOWER=np.array([.1,.005,.05,-.95,.005])
HESTON_UPPER=np.array([8,.25,1.5,.95,.25])
OBJECTIVES=("price","vega","implied_vol")


def _observed_vegas(s,strikes,tenors,r,q,observed):
    """Black-Scholes vega at each quote's implied volatility, for vega-weighted residuals."""
    from .analytics import greeks
    vegas=np.empty_like(observed)
    for i,t in enumerate(tenors):
        for j,k in enumerate(strikes):
            try:
                vol=implied_vol(observed[i,j],s,k,t,r,q)
            except ValueError as exc:
                raise ValueError(f"Quote at strike {k:g} and maturity {t:g} identifies no implied volatility. "
                                 "Use the price objective or remove the quote.") from exc
            vegas[i,j]=greeks(s,k,t,r,q,vol)["vega"]
    return vegas


def calibrate(s,strikes,tenors,r,q,observed,initial,*,objective="price",method="trf",starts=1,seed=0,
              spreads=None,holdout=None,max_evaluations=150):
    """Fit Heston parameters to a call price grid and report fit diagnostics.

    objective: "price" residuals in currency (default), "vega" price residuals divided
    by Black-Scholes vega at each quote's implied volatility, which approximates
    implied-volatility errors, or "implied_vol" exact model-minus-quote implied vols.
    method: "trf" (bounded trust region, default), "lm" (Levenberg-Marquardt on a
    logistic transform of the box), "lbfgsb" or "nelder_mead".
    starts: the initial point plus starts-1 scrambled Sobol points in the box.
    spreads: optional bid-ask widths. Residuals are divided by them.
    holdout: optional boolean mask of quotes excluded from fitting and reported out of sample.
    The default arguments reproduce the original single-start price fit.
    """
    start=perf_counter()
    strikes,tenors=_quote_grid(strikes,tenors)
    observed=np.asarray(observed,dtype=float)
    if observed.shape!=(len(tenors),len(strikes)) or not np.isfinite(observed).all():
        raise ValueError("Observed price matrix must match strikes and maturities")
    if objective not in OBJECTIVES:
        raise ValueError(f"Unknown objective. Use one of {', '.join(OBJECTIVES)}")
    mask=np.zeros(observed.shape,bool) if holdout is None else np.asarray(holdout,bool)
    if mask.shape!=observed.shape:
        raise ValueError("Holdout mask must match the quote grid")
    if np.count_nonzero(~mask) < 5:
        raise ValueError("Five Heston parameters require at least five independent quotes")
    prepaid=s*np.exp(-q*tenors[:,None])
    intrinsic=np.maximum(prepaid-strikes*np.exp(-r*tenors[:,None]),0)
    if np.any(observed<intrinsic) or np.any(observed>prepaid):
        raise ValueError("Observed call violates European price bounds")
    weights=np.ones(observed.shape)
    if spreads is not None:
        spreads=np.asarray(spreads,dtype=float)
        if spreads.shape!=observed.shape or not np.all(np.isfinite(spreads)&(spreads>0)):
            raise ValueError("Bid-ask spreads must be positive and match the quote grid")
        weights=1/spreads
    if objective=="vega":
        weights=weights/_observed_vegas(s,strikes,tenors,r,q,observed)
    observed_vols=None
    if objective=="implied_vol":
        observed_vols=np.array([[implied_vol(p,s,k,t,r,q) for k,p in zip(strikes,row)]
                                for t,row in zip(tenors,observed)])
    fitted=~mask

    def model_prices(x,order=128,cutoff=180):
        return np.array([heston_calls(s,strikes,t,r,q,x,order,cutoff) for t in tenors])

    def errors(prices):
        if objective=="implied_vol":
            vols=np.array([[implied_vol(p,s,k,t,r,q,intrinsic="zero") for k,p in zip(strikes,row)]
                           for t,row in zip(tenors,prices)])
            return (vols-observed_vols)*weights
        return (prices-observed)*weights

    def residual(x):
        return errors(model_prices(x))[fitted]

    default=objective=="price" and method=="trf" and starts==1 and spreads is None and holdout is None
    if default:
        # Unchanged original path: identical solver call and diagnostics.
        result=least_squares(residual,initial,bounds=(HESTON_LOWER,HESTON_UPPER),max_nfev=max_evaluations)
        x,success,termination,nfev,jac,attempts,iterations=(result.x,result.success,str(result.message),
                                                            result.nfev,result.jac,None,None)
    else:
        from .calibration import fit
        found=fit(residual,initial,HESTON_LOWER,HESTON_UPPER,method=method,starts=starts,seed=seed,
                  max_evaluations=max_evaluations)
        x,success,termination,nfev,jac,iterations=(found.parameters,found.success,found.message,
                                                    found.evaluations,found.jacobian,found.iterations)
        attempts=[vars(a) for a in found.attempts]
    from .calibration import diagnostics
    report=diagnostics(residual,x,HESTON_LOWER,HESTON_UPPER,list(HESTON_NAMES))
    if jac is not None:
        singular=np.linalg.svd(jac,compute_uv=False)
        rank=int(np.linalg.matrix_rank(jac))
        condition=float(singular[0]/singular[-1]) if rank==5 else None
    else:
        rank,condition=report["rank"],report["condition"]
    refined=model_prices(x,192,300)
    fine_residual=refined-observed
    difference=float(np.max(np.abs(refined-model_prices(x))))
    validated=difference<=2e-6*s
    message=termination if validated else "Fourier prices failed integration refinement at the fitted parameters"
    if rank < 5:
        message+=". Quotes do not identify all five parameter directions."
    kappa,theta,xi=x[0],x[1],x[2]
    in_sample=fine_residual[fitted]
    out_sample=fine_residual[mask]
    return dict(parameters=x.tolist(),success=bool(success and validated and rank==5),message=message,
                evaluations=int(nfev),rmse=float(np.sqrt(np.mean(in_sample**2))),
                residuals=fine_residual.tolist(),seconds=perf_counter()-start,rank=rank,
                refinement_error=difference,condition=condition,
                parameter_names=list(HESTON_NAMES),objective=objective,method=method,termination=termination,
                iterations=iterations,starts=attempts,
                objective_rmse=float(np.sqrt(np.mean(errors(refined)[fitted]**2))),
                out_of_sample_rmse=float(np.sqrt(np.mean(out_sample**2))) if out_sample.size else None,
                holdout_count=int(mask.sum()),
                standard_errors=report["standard_errors"],correlation=report["correlation"],
                weakly_identified=report["weakly_identified"],active_bounds=report["active_bounds"],
                degrees_of_freedom=report["degrees_of_freedom"],
                feller=dict(value=float(2*kappa*theta-xi*xi),satisfied=bool(2*kappa*theta>=xi*xi)),
                bounds=dict(lower=HESTON_LOWER.tolist(),upper=HESTON_UPPER.tolist()))

"""Single-underlying, single-currency option book. Loss is minus change in value."""
from math import ceil,exp
import numpy as np
from scipy.special import ndtr, xlogy, xlog1py
from scipy.stats import chi2, norm
from . import Contract,price
from .analytics import greeks

def mark(spots,k,t,r,q,v,call):
    spots=np.asarray(spots)
    sign=1 if call else -1
    a,b=spots*np.exp(-q*t),k*np.exp(-r*t)
    if t==0 or v==0: return np.maximum(sign*(a-b),0)
    w=v*np.sqrt(t)
    d1=np.log(a/b)/w+w/2
    return sign*(a*ndtr(sign*d1)-b*ndtr(sign*(d1-w)))

def tail(losses,confidence):
    """Empirical inverse-CDF VaR and integrated quantile ES, including fractional atoms."""
    x=np.sort(np.asarray(losses))
    if x.ndim!=1 or len(x)<2 or not 0<confidence<1 or not np.isfinite(x).all():
        raise ValueError("Finite one-dimensional losses and confidence in (0,1) required")
    i=ceil(len(x)*confidence)-1
    mass=len(x)*(1-confidence)
    return float(x[i]),float((x[i]*(mass-(len(x)-i-1))+x[i+1:].sum())/mass)

def var_backtest(losses, forecasts, confidence):
    """Test consecutive, one-step VaR forecasts against their realized losses."""
    losses = np.asarray(losses, dtype=float)
    forecasts = np.asarray(forecasts, dtype=float)
    if (losses.ndim != 1 or losses.shape != forecasts.shape or losses.size < 3
            or not np.isfinite(losses).all() or not np.isfinite(forecasts).all()
            or not 0 < confidence < 1):
        raise ValueError("At least three matching finite losses and forecasts and confidence in (0,1) required")

    hits = (losses > forecasts).astype(int)
    transitions = np.bincount(2 * hits[:-1] + hits[1:], minlength=4).reshape(2, 2)
    expected_rate = 1 - confidence

    def log_likelihood(counts, probability):
        misses, exceptions = counts
        return xlogy(exceptions, probability) + xlog1py(misses, -probability)

    def test(log_alt, log_null, degrees):
        statistic = max(0.0, float(2 * (log_alt - log_null)))
        return {"statistic": statistic, "p_value": float(chi2.sf(statistic, degrees))}

    counts = np.bincount(hits, minlength=2)
    observed_rate = float(hits.mean())
    coverage = test(log_likelihood(counts, observed_rate),
                    log_likelihood(counts, expected_rate), 1)
    independence = conditional = None
    if np.all(transitions.sum(axis=1) > 0) and np.all(transitions.sum(axis=0) > 0):
        pooled = transitions.sum(axis=0)
        fitted = sum(log_likelihood(row, row[1] / row.sum()) for row in transitions)
        independence = test(fitted, log_likelihood(pooled, pooled[1] / pooled.sum()), 1)
        # Both likelihoods condition on the same first observation.
        conditional = test(fitted, log_likelihood(pooled, expected_rate), 2)

    return {
        "observations": int(hits.size),
        "exceptions": counts[1].item(),
        "exception_indices": np.flatnonzero(hits).tolist(),
        "expected_exceptions": hits.size * expected_rate,
        "transitions": transitions.tolist(),
        "unconditional_coverage": coverage,
        "independence": independence,
        "conditional_coverage": conditional,
    }


def book(s,r,q,v,positions):
    rows=[]
    for item in positions:
        k,t,call,qty=item["strike"],item["years"],item["call"],item["quantity"]
        unit=price(Contract(s,k,t,r,q,v,call))
        g=greeks(s,k,t,r,q,v,call)
        rows.append(dict(**item,unit=unit,value=qty*unit,delta=g["delta"]*qty,gamma=g["gamma"]*qty,vega=g["vega"]*qty,rho=g["rho"]*qty))
    return rows

def risk(s,r,q,v,positions,shocks,days,confidence,spot_shock,vol_shock):
    rows=book(s,r,q,v,positions)
    pnl=np.zeros(len(shocks))
    changes=[]
    for row in rows:
        k,t,call,qty=row["strike"],row["years"],row["call"],row["quantity"]
        horizon=days/252
        if horizon>t: raise ValueError("Risk horizon exceeds a position maturity")
        pnl+=qty*mark(s*np.exp(shocks),k,t-horizon,r,q,v,call)-row["value"]
        stressed=qty*price(Contract(s*(1+spot_shock),k,t,r,q,v+vol_shock,call))
        changes.append(stressed-row["value"])
    var,es=tail(-pnl,confidence)
    delta=sum(row["delta"] for row in rows)
    exposure=abs(s*delta)*np.std(shocks,ddof=1)
    return dict(rows=rows,npv=sum(row["value"] for row in rows),delta=delta,var=var,es=es,
                delta_normal_var=float(norm.ppf(confidence)*exposure),losses=(-pnl).tolist(),impact=changes,
                scenario_pnl=sum(changes),approximation=sum(row["delta"]*s*spot_shock+
                .5*row["gamma"]*(s*spot_shock)**2+row["vega"]*vol_shock for row in rows))

def hedge(s,k,t,r,q,v,realized,steps,count,seed,cost_bps,call=True):
    """One short option hedged with stock. Continuous yield credited at left-point spot."""
    rng=np.random.default_rng(seed)
    dt=t/steps
    sign=1 if call else -1
    spot=np.full(count,s,dtype=float)
    cash=np.full(count,price(Contract(s,k,t,r,q,v,call)))
    stock=np.zeros(count)
    costs=np.zeros(count)
    trace=[]
    for j in range(steps+1):
        remaining=(steps-j)*dt
        if j:
            cash=cash*np.exp(r*dt)+stock*spot*np.expm1(q*dt)
            spot=spot*np.exp((r-q-.5*realized**2)*dt+realized*np.sqrt(dt)*rng.standard_normal(count))
        liability=mark(spot,k,remaining,r,q,v,call)
        target=np.zeros(count)
        if remaining:
            w=v*np.sqrt(remaining)
            d1=(np.log(spot/k)+(r-q)*remaining)/w+w/2
            target=sign*np.exp(-q*remaining)*ndtr(sign*d1)
        trade=target-stock
        fee=np.abs(trade)*spot*cost_bps/10000
        costs+=fee
        cash-=trade*spot+fee
        stock=target
        residual=cash+stock*spot-liability
        trace.append([j*dt,spot[0],liability[0],stock[0],cash[0],costs[0],residual[0]])
    return dict(trace=trace,errors=residual.tolist(),mean=float(residual.mean()),rms=float(np.sqrt(np.mean(residual**2))),
                mean_cost=float(costs.mean()),loss95=tail(-residual,.95)[0])

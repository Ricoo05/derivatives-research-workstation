"""Fixed- and floating-strike European lookbacks under flat GBM."""
from dataclasses import dataclass
from math import exp, expm1, log, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.special import erfcx, log_ndtr

from ._path_mc import log_ratio, monitoring_grid, normal_interval, simulation_size


@dataclass(frozen=True)
class LookbackEstimate:
    value: float
    standard_error: float
    confidence_interval: tuple[float, float] | None
    mean_extremum: float
    paths: int
    observations: int
    monitoring: str
    monitoring_dates: int


def _setup(s, t, r, q, v, call, strike, prior_extremum):
    if not np.isfinite([s, t, r, q, v]).all() or s <= 0 or min(t, v) < 0:
        raise ValueError("Require finite market inputs, positive spot and nonnegative maturity and volatility")
    if strike is not None and (not np.isfinite(strike) or strike <= 0):
        raise ValueError("Fixed strike must be finite and positive")
    # A fixed call or a floating put needs the maximum, the other two the minimum.
    side = 1 if call == (strike is not None) else -1
    history = s if prior_extremum is None else prior_extremum
    if not np.isfinite(history) or history <= 0 or side*(history-s) < 0:
        raise ValueError("Prior extremum must be positive and on the appropriate side of spot")
    width = v*sqrt(t)
    drift = (r-q)*t - .5*width**2
    if not np.isfinite([width, drift]).all():
        raise ValueError("Lookback model exceeds the numerical range")
    return side, side*log_ratio(history, s), drift, width


def _payoff(terminal, extremum, side, strike_log, log_prepaid):
    if strike_log is None:
        high, low = (extremum, terminal) if side == 1 else (terminal, extremum)
    else:
        high, low = (extremum, strike_log) if side == 1 else (strike_log, extremum)
    return np.exp(log_prepaid+high)*(-np.expm1(np.minimum(low-high, 0.)))


def _bridge_maximum(terminal, width, exponential):
    """Invert the maximum of a variance-width² bridge from zero to terminal."""
    bridge = width*np.sqrt(2*exponential)
    denominator = np.hypot(terminal,bridge)+np.abs(terminal)
    ratio = np.divide(bridge, denominator, out=np.zeros_like(bridge), where=denominator>0)
    # Rationalized root avoids subtracting two large, nearly equal values.
    return np.maximum(terminal, 0.) + .5*bridge*ratio


def _tail_integral(lower, drift, history, width, side, log_scale):
    """Integrate an exponential payoff against the tail of an adjusted maximum.

    Arguments lower, drift and history are in units of width. Under the
    reflected law the maximum is enlarged by a terminal observation plus
    the history offset, which is zero for an ordinary running maximum.
    """
    def integrand(z):
        reflected = z+history+drift
        if drift > 0:
            # Combine the Gaussian exponent with the reflection weight before
            # evaluation, avoiding cancellation near large positive drift.
            image = -.5*((z-drift)+history)**2 - 2*drift*history + log(.5*erfcx(reflected/sqrt(2.)))
        else:
            image = 2*drift*z + log_ndtr(-reflected)
        log_tail = np.logaddexp(log_ndtr(drift+history-z), image)
        return exp(log_scale + side*width*z + min(0., log_tail))

    # Split where the normal tails and the exponential tilt change scale.
    # The short first interval also resolves near-deterministic negative drift.
    transition = max(0., drift+history)
    peak = transition + max(0., side*width)
    local_scale = 1/max(1., width, 2*max(-drift, 0.), lower-peak)
    candidates = [lower+40*local_scale, transition-8, transition, peak, peak+12]
    boundaries = [lower, *sorted({x for x in candidates if x > lower}), np.inf]
    value = error = 0.
    for a, b in zip(boundaries[:-1],boundaries[1:],strict=True):
        piece, reported = quad(integrand, a, b, epsabs=0., epsrel=2e-9)
        value += piece
        error += reported
    if error > 2e-8*value:
        raise ArithmeticError("Lookback price quadrature did not meet its error tolerance")
    return value


def continuous_lookback_price(s, t, r, q, v, call=True, *, strike=None, prior_extremum=None):
    """Price a continuously monitored lookback by integrating extremum tails.

    With no strike, the call uses the minimum and the put uses the maximum
    as its floating strike. The inception spot and any prior relevant
    extremum are included.
    """
    side, history, drift, width = _setup(s, t, r, q, v, call, strike, prior_extremum)
    log_spot_pv = log(s)-r*t
    strike_log = None if strike is None else log_ratio(strike,s)
    if not width:
        extremum = side*max(history,side*drift)
        return float(_payoff(drift,extremum,side,strike_log,log_spot_pv))
    if strike_log is not None:
        baseline = float(_payoff(0.,side*history,side,strike_log,log_spot_pv))
        lower = max(history,side*strike_log)/width
        return baseline+_tail_integral(lower,side*drift/width,0.,width,side,log_spot_pv+log(width))

    # Under the stock numeraire, reverse log returns relative to expiry.
    # The prior extremum then corresponds to the reversed endpoint plus a shift.
    reversed_drift = -side*(drift+width**2)
    return _tail_integral(0.,reversed_drift/width,history/width,width,side,log(s)-q*t+log(width))


def lookback_mc(
    s, t, r, q, v, call=True, *, strike=None, prior_extremum=None, monitoring_times=None,
    paths=65_536, seed=42, antithetic=True,
):
    """Simulate an exact continuous extremum or spot values at discrete dates."""
    side, history, drift, width = _setup(s, t, r, q, v, call, strike, prior_extremum)
    dts = monitoring_grid(t, monitoring_times)
    paths, seed = simulation_size(paths, seed, antithetic)
    mode = "continuous" if dts is None else "discrete"
    dates = 0 if dts is None else dts.size
    strike_log = None if strike is None else log_ratio(strike, s)
    log_spot_pv = log(s)-r*t
    if not width:
        extremum = side*max(history,side*drift)
        exact = float(_payoff(drift,extremum,side,strike_log,log_spot_pv))
        return LookbackEstimate(exact, 0., (exact,exact), s*exp(extremum), 0, 0, mode, dates)

    pair_size = 2 if antithetic else 1
    count = paths//pair_size
    rng = np.random.default_rng(seed)
    if dts is not None:
        step_drift, step_width = (drift/t)*dts, v*np.sqrt(dts)
    done = positives = 0
    mean = mean_extremum = sum_squares = 0.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        while done < count:
            batch = min(count-done,16_384)
            if dts is None:
                z = width*rng.standard_normal(batch)
                terminal = drift + (np.stack((z,-z)) if antithetic else z[None,:])
                u = (rng.integers(0,2**52,batch)+.5)*2.**-52
                e = -np.log1p(-u)
                exponential = np.stack((e,-np.log(u))) if antithetic else e[None,:]
                oriented = np.maximum(history,_bridge_maximum(side*terminal,width,exponential))
            else:
                terminal = np.zeros((pair_size,batch))
                oriented = np.full_like(terminal,history)
                for step, scale in zip(step_drift,step_width,strict=True):
                    z = scale*rng.standard_normal(batch)
                    terminal[0] += step+z
                    if antithetic:
                        terminal[1] += step-z
                    np.maximum(oriented,side*terminal,out=oriented)
            extremum = side*oriented
            discounted = _payoff(terminal,extremum,side,strike_log,log_spot_pv).mean(axis=0)
            delta = discounted.mean()-mean
            total = done+batch
            sum_squares += batch*discounted.var()+delta**2*done*batch/total
            mean += delta*batch/total
            mean_extremum += ((s*np.exp(extremum)).mean()-mean_extremum)*batch/total
            positives += np.count_nonzero(discounted)
            done = total

    value = float(mean)
    se = sqrt(sum_squares/(done*(done-1)))
    return LookbackEstimate(value,se,normal_interval(value,se,positives),float(mean_extremum),paths,count,mode,dates)

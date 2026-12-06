"""Single-barrier, zero-rebate European options under flat GBM."""
from dataclasses import dataclass
from math import exp, expm1, log, log1p, sqrt
from operator import index

import numpy as np
from scipy.integrate import quad
from scipy.special import log_ndtr

from . import Contract, price


@dataclass(frozen=True)
class BarrierPrices:
    knock_out: float
    knock_in: float
    vanilla: float


@dataclass(frozen=True)
class BarrierPayoffEstimate:
    value: float
    standard_error: float
    confidence_interval: tuple[float, float] | None


@dataclass(frozen=True)
class BarrierSimulation:
    knock_out: BarrierPayoffEstimate
    knock_in: BarrierPayoffEstimate
    vanilla_estimate: float
    survival_probability: float
    paths: int
    observations: int
    monitoring: str
    monitoring_dates: int


def _log_ratio(x, y):
    if abs(x-y) <= .5*y:
        return log1p((x-y)/y)
    return log(x)-log(y)


def _setup(s, k, t, r, q, v, level, direction, call):
    if (not np.isfinite([s, k, t, r, q, v, level]).all() or min(s, k, level) <= 0
            or min(t, v) < 0 or direction not in ("down", "up")):
        raise ValueError("Require finite market inputs, positive barrier, spot and strike, and up or down direction")
    side = 1 if direction == "down" else -1
    width = v*sqrt(t)
    drift = (r-q)*t - .5*width**2
    if not np.isfinite([width, drift]).all():
        raise ValueError("Barrier model exceeds the numerical range")
    return side, _log_ratio(level, s), drift, width, price(Contract(s, k, t, r, q, v, call))


def _log_difference(a, b):
    """Log(exp(a) - exp(b)) for nonnegative differences."""
    if b >= a:
        return -np.inf
    return a + log(-expm1(b-a))


def _log_normal_interval(left, right, center, width):
    a, b = (left-center)/width, (right-center)/width
    if a >= 0:
        return _log_difference(float(log_ndtr(-a)), float(log_ndtr(-b)))
    return _log_difference(float(log_ndtr(b)), float(log_ndtr(a)))


def _log_payoff(left, right, mean, width, log_spot_pv, log_strike_pv, call):
    if left >= right:
        return -np.inf
    variance = width*width
    stock = log_spot_pv + mean + variance/2 + _log_normal_interval(left, right, mean+variance, width)
    strike = log_strike_pv + _log_normal_interval(left, right, mean, width)
    return _log_difference(stock, strike) if call else _log_difference(strike, stock)


def _near_touch_payoff(left, right, mean, width, barrier, log_strike, log_spot_pv, log_strike_pv, call):
    """Integrate the positive killed density when reflected legs nearly cancel."""
    za, zb = (left-mean)/width, (right-mean)/width
    # Include the centers of the two tilted normal densities and their tails.
    lo, hi = max(za, -14.), min(zb, width+14.)
    if lo >= hi:
        return 0.
    log_norm = .5*log(2*np.pi)

    def integrand(z):
        x = mean+width*z
        surviving = -expm1(min(0., 2*(barrier/width)*((x-barrier)/width)))
        if call:
            payoff_density = exp(log_spot_pv+x-.5*z*z-log_norm)*(-expm1(min(log_strike-x, 0.)))
        else:
            payoff_density = exp(log_strike_pv-.5*z*z-log_norm)*(-expm1(min(x-log_strike, 0.)))
        return surviving*payoff_density

    return quad(integrand, lo, hi, epsabs=0., epsrel=1e-9)[0]


def continuous_barrier_price(s, k, t, r, q, v, level, call=True, *, direction="down"):
    """Return knock-out, knock-in and vanilla values using reflected Gaussian laws.

    Touching at time zero or at maturity counts as a hit. All payments are
    at maturity and the contract has no rebate.
    """
    side, barrier, drift, width, vanilla = _setup(s, k, t, r, q, v, level, direction, call)
    if side*barrier >= 0 or (not width and side*(drift-barrier) <= 0):
        return BarrierPrices(0., vanilla, vanilla)
    if not width or not vanilla:
        return BarrierPrices(vanilla, 0., vanilla)

    log_strike = _log_ratio(k, s)
    log_spot_pv, log_strike_pv = log(s)-r*t, log(k)-r*t
    payoff_lo, payoff_hi = (log_strike, np.inf) if call else (-np.inf, log_strike)
    if side == 1:
        safe = max(payoff_lo, barrier), payoff_hi
        crossed = payoff_lo, min(payoff_hi, barrier)
    else:
        safe = payoff_lo, min(payoff_hi, barrier)
        crossed = max(payoff_lo, barrier), payoff_hi

    def leg(interval, mean):
        return _log_payoff(*interval, mean, width, log_spot_pv, log_strike_pv, call)

    if safe[0] >= safe[1]:
        return BarrierPrices(0., vanilla, vanilla)
    safe_payoff = leg(safe, drift)
    image = 2*(drift/width)*(barrier/width) + leg(safe, drift + 2*barrier)
    outside = leg(crossed, drift)
    if np.isfinite(safe_payoff) and image >= safe_payoff-1e-7:
        knock_out = _near_touch_payoff(*safe, drift, width, barrier, log_strike, log_spot_pv, log_strike_pv, call)
    else:
        knock_out = exp(_log_difference(safe_payoff, image))
    knock_in = exp(float(np.logaddexp(image, outside)))

    # Price the smaller leg directly to retain precision in the tails.
    if knock_out <= knock_in:
        knock_out = min(knock_out, vanilla)
        return BarrierPrices(knock_out, vanilla-knock_out, vanilla)
    knock_in = min(knock_in, vanilla)
    return BarrierPrices(vanilla-knock_in, knock_in, vanilla)


def _monitoring_grid(t, monitoring_times):
    if monitoring_times is None:
        return None
    dates = np.asarray(monitoring_times, dtype=float)
    if (dates.ndim != 1 or not 1 <= dates.size <= 1024 or not np.isfinite(dates).all()
            or dates[0] <= 0 or abs(dates[-1]-t) > 4*np.finfo(float).eps*t
            or np.any(np.diff(dates) <= 0) or (dates.size > 1 and dates[-2] >= t)):
        raise ValueError("Monitoring dates must be strictly increasing future times ending at maturity")
    return np.diff(np.r_[0., dates[:-1], t])


def _sample_estimate(value, standard_error, positives):
    value, standard_error = float(value), float(standard_error)
    if positives < 30 or standard_error <= 0:
        interval = None
    else:
        radius = 1.959963984540054*standard_error
        interval = (value-radius, value+radius)
    return BarrierPayoffEstimate(value, standard_error, interval)


def barrier_mc(
    s, k, t, r, q, v, level, call=True, *, direction="down", monitoring_times=None,
    paths=65_536, seed=42, antithetic=True,
):
    """Use exact GBM on discrete dates or conditional survival for continuous monitoring."""
    side, barrier, drift, width, vanilla = _setup(s, k, t, r, q, v, level, direction, call)
    dts = _monitoring_grid(t, monitoring_times)
    monitoring = "continuous" if dts is None else "discrete"
    date_count = 0 if dts is None else dts.size
    try:
        paths, seed = index(paths), index(seed)
    except TypeError as exc:
        raise ValueError("Path count and seed must be integers") from exc
    if not 64 <= paths <= 10_000_000 or seed < 0 or (antithetic and paths % 2):
        raise ValueError("Require 64–10 million paths, a nonnegative seed and even antithetic path counts")

    touched = side*barrier >= 0
    if touched or not width:
        survives = not touched and side*(drift-barrier) > 0
        out, inn = (vanilla, 0.) if survives else (0., vanilla)
        return BarrierSimulation(BarrierPayoffEstimate(out, 0., (out,out)), BarrierPayoffEstimate(inn, 0., (inn,inn)),
                                 vanilla, float(survives), 0, 0, monitoring, date_count)

    sign = 1 if call else -1
    discount = exp(-r*t)
    rng = np.random.default_rng(seed)
    pair_size = 2 if antithetic else 1
    count = paths//pair_size
    if dts is not None:
        step_drift = (drift/t)*dts
        step_width = v*np.sqrt(dts)
    done = 0
    mean = np.zeros(3)
    sum_squares = np.zeros(3)
    positives = np.zeros(3, dtype=int)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        while done < count:
            batch = min(count-done, 16_384)
            if dts is None:
                shock = width*rng.standard_normal(batch)
                returns = drift + (np.stack((shock,-shock)) if antithetic else shock[None, :])
                exponent = 2*(barrier/width)*((returns-barrier)/width)
                exponent = np.minimum(0., exponent)
                survive, hit = -np.expm1(exponent), np.exp(exponent)
            else:
                returns = np.zeros((pair_size,batch))
                survive = np.ones(returns.shape,dtype=bool)
                for step, scale in zip(step_drift, step_width, strict=True):
                    shock = scale*rng.standard_normal(batch)
                    returns[0] += step+shock
                    if antithetic:
                        returns[1] += step-shock
                    survive &= side*(returns-barrier) > 0
                hit = ~survive
            payoff = discount*np.maximum(sign*(s*np.exp(returns)-k), 0.)
            values = np.stack(((payoff*survive).mean(axis=0), (payoff*hit).mean(axis=0), survive.mean(axis=0)))
            delta = values.mean(axis=1) - mean
            new_count = done + batch
            sum_squares += batch*values.var(axis=1) + delta**2*done*batch/new_count
            mean += delta*batch/new_count
            positives += np.count_nonzero(values, axis=1)
            done = new_count

    se = np.sqrt(sum_squares/(done*(done-1)))
    out = _sample_estimate(mean[0], se[0], positives[0])
    inn = _sample_estimate(mean[1], se[1], positives[1])
    return BarrierSimulation(out, inn, out.value+inn.value, float(mean[2]), paths, count, monitoring, date_count)

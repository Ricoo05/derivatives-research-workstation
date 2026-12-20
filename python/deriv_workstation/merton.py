"""European option pricing under a risk-neutral compound Poisson jump model."""
from dataclasses import dataclass
from math import exp, expm1, floor, log

import numpy as np
from scipy.special import erf, log_ndtr, ndtr
from scipy.stats import poisson


@dataclass(frozen=True)
class MertonJumps:
    """Annual jump intensity and mean and standard deviation of log jump size."""
    intensity: float = .6
    mean_log_jump: float = -.12
    jump_vol: float = .25

    def __post_init__(self):
        if (not np.isfinite([self.intensity, self.mean_log_jump, self.jump_vol]).all()
                or min(self.intensity, self.jump_vol) < 0):
            raise ValueError("Require finite jump parameters and nonnegative intensity and jump volatility")


@dataclass(frozen=True)
class MertonSeries:
    prices: np.ndarray
    truncation_bound: np.ndarray
    jump_count_range: tuple[int, int]
    omitted_probability: float


def _jump_terms(t, jumps):
    """Poisson means in the risk-neutral and stock measures, and log drift adjustment."""
    ordinary = jumps.intensity * t
    if ordinary == 0 or (jumps.mean_log_jump == 0 and jumps.jump_vol == 0):
        return 0., 0., 0., 0.
    log_multiplier = jumps.mean_log_jump + .5*jumps.jump_vol**2
    if abs(log_multiplier) < .5:
        compensator = ordinary*expm1(log_multiplier)
        stock = ordinary + compensator
    else:
        stock = exp(log(ordinary) + log_multiplier)
        compensator = stock - ordinary
    if not np.isfinite([ordinary, stock, compensator]).all():
        raise ValueError("Merton jump moments exceed the floating-point range")
    return ordinary, stock, compensator, log_multiplier


def _poisson_window(mean, tolerance):
    if not mean:
        return np.array([0]), np.array([1.]), 0.
    if mean >= 2**53:
        raise ValueError("Poisson mean exceeds the supported jump-count range")
    cut = tolerance/2
    low = int(poisson.ppf(cut, mean))
    high = int(poisson.isf(cut, mean))
    # Verify the actual tails to account for quantile rounding.
    if poisson.cdf(low-1, mean) > cut:
        low -= 1
    if poisson.sf(high, mean) > cut:
        high += 1
    omitted = float(poisson.cdf(low-1, mean) + poisson.sf(high, mean))
    if omitted > tolerance or high-low >= 65_536 or high >= 2**53:
        raise ValueError("Poisson window cannot meet the tolerance within the supported series size")

    # Recurrence anchored at the mode avoids starting at an underflowed p(0)
    # and loss of precision in log(n!) for large counts.
    counts = np.arange(low, high+1)
    mode = floor(mean)
    probs = np.ones(counts.size)
    below, above = counts < mode, counts > mode
    probs[below] = np.cumprod((counts[below]+1)[::-1]/mean)[::-1]
    probs[above] = np.cumprod(mean/counts[above])
    probs *= (1-omitted)/probs.sum()
    return counts, probs, omitted


def _normalized_black(moneyness, width):
    """Conditional payoff as a fraction of the stock leg for calls or strike leg for puts."""
    normalized = -np.expm1(-np.maximum(moneyness, 0.))
    random = width > 0
    ratio = moneyness[random]
    spread = width[random, None]
    with np.errstate(over="ignore"):
        standardized = ratio/spread
    first = log_ndtr(standardized + spread/2)
    second = log_ndtr(standardized - spread/2) - ratio
    log_ratio = np.zeros_like(first)
    np.subtract(second, first, out=log_ratio, where=np.isfinite(first))
    values = -np.exp(first)*np.expm1(np.minimum(log_ratio, 0.))
    normalized[random] = np.where(ratio == 0, erf(spread/np.sqrt(8.)), values)
    return normalized


def merton_series(s, strikes, t, r, q, v, jumps, call=True, *, tail_tolerance=1e-12):
    """Price strikes at one maturity and bound the omitted Poisson payoff.

    tail_tolerance is a fraction of the prepaid stock for calls and of the
    discounted strike for puts. The bound covers truncation of the series.
    """
    strikes = np.atleast_1d(strikes).astype(float)
    if (not np.isfinite([s, t, r, q, v, tail_tolerance]).all() or s <= 0 or min(t, v) < 0
            or strikes.ndim != 1 or not strikes.size or not np.isfinite(strikes).all()
            or np.any(strikes <= 0) or not 1e-14 <= tail_tolerance <= .1):
        raise ValueError("Require finite market inputs, positive spot and strikes, and a tail tolerance in [1e-14, 0.1]")
    sign = 1. if call else -1.
    if t == 0:
        return MertonSeries(np.maximum(sign*(s-strikes), 0.), np.zeros_like(strikes), (0, 0), 0.)

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        ordinary, stock, compensator, log_multiplier = _jump_terms(t, jumps)
        counts, weights, omitted = _poisson_window(stock if call else ordinary, tail_tolerance)
        log_spot_pv = log(s) - q*t
        log_strike_pv = np.log(strikes) - r*t
        prepaid, discounted = np.exp(log_spot_pv), np.exp(log_strike_pv)
        scale = np.full(strikes.shape, prepaid) if call else discounted
        lower = np.maximum(sign*(prepaid-discounted), 0.)

        diffusion_width = v*np.sqrt(t)
        # Batch the strike axis to bound storage when jump counts are high.
        width = np.hypot(diffusion_width, np.sqrt(counts)*jumps.jump_vol) if ordinary else np.array([diffusion_width])
        shifts = counts*log_multiplier - compensator
        normalized = np.empty(strikes.size)
        strike_batch = max(1, 262_144//counts.size)
        for start in range(0, strikes.size, strike_batch):
            subset = slice(start, start + strike_batch)
            moneyness = sign*(log_spot_pv - log_strike_pv[subset] + shifts[:, None])
            normalized[subset] = weights @ _normalized_black(moneyness, width)
        prices = np.clip(normalized*scale, lower, scale)
    return MertonSeries(prices, omitted*scale, (int(counts[0]), int(counts[-1])), omitted)



def merton_delta(spots, strike, t, r, q, v, jumps, call=True, *, tail_tolerance=1e-12):
    """Spot derivative of the Poisson-mixture price, using the stock-measure weights.

    The absolute delta truncation bound is the omitted stock-measure mass times exp(-q*t).
    Use the midpoint of the one-sided deltas at any deterministic exercise boundary.
    """
    spots = np.asarray(spots, dtype=float)
    if (not np.isfinite([strike, t, r, q, v, tail_tolerance]).all() or strike <= 0 or min(t, v) < 0
            or not np.all(np.isfinite(spots) & (spots > 0)) or not 1e-14 <= tail_tolerance <= .1):
        raise ValueError("Require valid spot, market and Poisson tolerance inputs for Merton delta")
    sign = 1. if call else -1.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        _, stock, compensator, log_multiplier = _jump_terms(t, jumps)
        counts, weights, _ = _poisson_window(stock, tail_tolerance)
        width = np.hypot(v*np.sqrt(t), np.sqrt(counts)*jumps.jump_vol)
        log_moneyness = np.log(spots.ravel()) - log(strike) + (r-q)*t
        shifts = counts*log_multiplier - compensator
        delta = np.empty(log_moneyness.size)
        batch = max(1, 262_144//counts.size)
        for start in range(0, delta.size, batch):
            subset = slice(start, start+batch)
            conditional = sign*(log_moneyness[subset] + shifts[:, None])
            deterministic = (conditional > 0) + .5*(conditional == 0)
            with np.errstate(over="ignore"):
                standardized = np.divide(conditional, width[:, None], out=np.zeros_like(conditional),
                                         where=width[:, None] > 0) + sign*width[:, None]/2
            prob = np.where(width[:, None] > 0, ndtr(standardized), deterministic)
            delta[subset] = sign*np.exp(-q*t)*np.einsum("i,ij->j", weights, prob)
    return float(delta[0]) if spots.ndim == 0 else delta.reshape(spots.shape)

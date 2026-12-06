"""Independent scrambled Sobol estimates for risk-neutral GBM payoffs."""
from dataclasses import dataclass
from heapq import heappop, heappush
from math import exp, sqrt
from operator import index

import numpy as np
from scipy.special import ndtri, stdtrit
from scipy.stats import qmc

from .basket import _arithmetic_payoff, _basket_inputs


@dataclass(frozen=True)
class SobolSettings:
    points_per_scramble: int = 4096
    scrambles: int = 16
    seed: int = 42
    confidence_level: float = .95

    def __post_init__(self):
        try:
            points, scrambles, seed = map(index, (self.points_per_scramble, self.scrambles, self.seed))
        except TypeError as exc:
            raise ValueError("Sobol points, scrambles and seed must be integers") from exc
        if not 16 <= points <= 2**20 or points & (points-1):
            raise ValueError("Points per scramble must be a power of two from 16 to 1048576")
        if not 8 <= scrambles <= 64 or points*scrambles > 2**24 or seed < 0:
            raise ValueError("Require 8–64 scrambles, at most 16777216 total points and a nonnegative seed")
        if not .5 <= self.confidence_level <= .999:
            raise ValueError("Confidence level must be between 0.5 and 0.999")


@dataclass(frozen=True)
class SobolEstimate:
    value: float
    standard_error: float
    confidence_interval: tuple[float, float] | None
    confidence_level: float
    points_per_scramble: int
    valuation_paths: int
    replicate_values: tuple[float, ...]


def _exact(value, settings):
    value = float(value)
    return SobolEstimate(value, 0., (value, value), settings.confidence_level, 0, 0, ())


def _sobol_estimate(dimensions, payoff, settings):
    points = index(settings.points_per_scramble)
    replicates = index(settings.scrambles)
    means = np.empty(replicates)
    # Draw complete, contiguous prefixes of length 2^m. Batching changes
    # storage only, since batches come from the same scramble in sequence.
    capacity = 262_144//dimensions
    batch = min(points, 1 << (capacity.bit_length()-1))
    seeds = np.random.SeedSequence(index(settings.seed)).spawn(replicates)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for i, seed in enumerate(seeds):
            sampler = qmc.Sobol(dimensions, scramble=True, bits=52, rng=np.random.default_rng(seed))
            total = 0.
            for _ in range(points//batch):
                uniforms = sampler.random(batch)
                # Transform midpoints of the 52-bit cells to stay strictly
                # inside (0, 1) without discarding or resampling a point.
                uniforms += 2.**-53
                ndtri(uniforms, out=uniforms)
                total += payoff(uniforms).sum()
            means[i] = total/points
    value = float(means.mean())
    se = float(means.std(ddof=1)/sqrt(replicates)) if np.ptp(means) > 0 else 0.
    interval = None
    if se > 0 and np.count_nonzero(means) > replicates//2:
        width = float(stdtrit(replicates-1, (1+settings.confidence_level)/2)*se)
        interval = value-width, value+width
    return SobolEstimate(value, se, interval, settings.confidence_level, points, points*replicates,
                         tuple(map(float, means)))


def _validate_market(s, k, t, r, q, v):
    if not np.isfinite([s, k, t, r, q, v]).all() or min(s, k) <= 0 or min(t, v) < 0:
        raise ValueError("Require finite inputs, positive spot and strike, and nonnegative maturity and volatility")


def european_rqmc(s, k, t, r, q, v, call=True, *, settings=SobolSettings()):
    """Price a European vanilla under exact terminal GBM."""
    _validate_market(s, k, t, r, q, v)
    sign = 1 if call else -1
    if not t:
        return _exact(max(0., sign*(s-k)), settings)
    discount = exp(-r*t)
    width = v*sqrt(t)
    location = (r-q)*t - .5*width**2
    if not width:
        return _exact(discount*max(0., sign*(s*exp(location)-k)), settings)

    def payoff(z):
        return discount*np.maximum(sign*(s*np.exp(location+width*z[:, 0])-k), 0.)

    return _sobol_estimate(1, payoff, settings)


def basket_rqmc(model, weights, strike, t, call=True, *, settings=SobolSettings()):
    """Price an arithmetic basket with Sobol dimensions ordered by variance."""
    weights, _, active = _basket_inputs(model, weights, strike, t)
    quantities = weights[active]
    location = (model._log_spots + model._drift*t)[active]
    discount = exp(-model.rate*t)
    sign = 1 if call else -1
    if not t:
        return _exact(max(0., sign*(model._spots[active] @ quantities-strike)), settings)
    if not np.any(model._vols[active]):
        return _exact(discount*max(0., sign*(np.exp(location) @ quantities-strike)), settings)

    active_diffusion = model._diffusion[active]
    vectors, singular_values, _ = np.linalg.svd(active_diffusion, full_matrices=False)
    tolerance = np.finfo(float).eps*max(active_diffusion.shape)*singular_values[0]
    keep = singular_values > tolerance
    factor = vectors[:, keep]*(singular_values[keep]*sqrt(t))

    def payoff(z):
        return _arithmetic_payoff(location + z @ factor.T, quantities, strike, sign, discount)

    return _sobol_estimate(factor.shape[1], payoff, settings)


def _bridge_schedule(times):
    """Generate conditional interpolation nodes in descending available variance."""
    grid = np.r_[0., times]
    queue = []
    result = []

    def enqueue(left, right):
        if right-left < 2:
            return
        midpoint = grid[left] + .5*(grid[right]-grid[left])
        index_at = int(np.searchsorted(grid, midpoint))
        middle = min((max(left+1, min(right-1, j)) for j in (index_at-1, index_at)),
                     key=lambda j: abs(grid[j]-midpoint))
        fraction = (grid[middle]-grid[left])/(grid[right]-grid[left])
        variance = fraction*(grid[right]-grid[middle])
        heappush(queue, (-variance, middle, left, right, fraction))

    enqueue(0, len(times))
    while queue:
        variance, middle, left, right, fraction = heappop(queue)
        result.append((middle, left, right, fraction, sqrt(-variance)))
        enqueue(left, middle)
        enqueue(middle, right)
    return result


def _bridge_values(z, end_time, plan):
    values = np.empty((len(z), z.shape[1]+1))
    values[:, 0] = 0.
    values[:, -1] = sqrt(end_time)*z[:, 0]
    for i, (middle, left, right, fraction, sigma) in enumerate(plan, start=1):
        values[:, middle] = (1-fraction)*values[:, left] + fraction*values[:, right] + sigma*z[:, i]
    return values[:, 1:]


def asian_rqmc(s, k, times, r, q, v, call=True, *, settings=SobolSettings(), bridge=True):
    """Price an equally weighted arithmetic Asian over up to 256 future fixings.

    The payoff settles on the last fixing date. Time zero is excluded.
    """
    fixings = np.asarray(times, dtype=float)
    if (fixings.ndim != 1 or not 1 <= fixings.size <= 256 or not np.isfinite(fixings).all()
            or fixings[0] <= 0 or np.any(np.diff(fixings) <= 0)):
        raise ValueError("Fixing times must be finite, positive and strictly increasing with 1–256 dates")
    maturity = float(fixings[-1])
    _validate_market(s, k, maturity, r, q, v)
    sign = 1 if call else -1
    discount = exp(-r*maturity)
    location = (r-q-.5*v*v)*fixings
    if v == 0:
        return _exact(discount*max(0., sign*(s*np.exp(location).mean()-k)), settings)
    if fixings.size == 1:
        return european_rqmc(s, k, maturity, r, q, v, call, settings=settings)
    plan = _bridge_schedule(fixings) if bridge else None
    widths = np.sqrt(np.diff(np.r_[0., fixings]))

    def payoff(z):
        brownian = _bridge_values(z, maturity, plan) if plan is not None else np.cumsum(z*widths, axis=1)
        average = s*np.exp(location + v*brownian).mean(axis=1)
        return discount*np.maximum(sign*(average-k), 0.)

    return _sobol_estimate(fixings.size, payoff, settings)

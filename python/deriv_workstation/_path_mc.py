"""Shared conventions for path-dependent Monte Carlo."""
from math import log, log1p
from operator import index

import numpy as np


def log_ratio(x, y):
    if abs(x-y) <= .5*y:
        return log1p((x-y)/y)
    return log(x)-log(y)


def monitoring_grid(t, monitoring_times):
    if monitoring_times is None:
        return None
    dates = np.asarray(monitoring_times, dtype=float)
    if (dates.ndim != 1 or not 1 <= dates.size <= 1024 or not np.isfinite(dates).all()
            or dates[0] <= 0 or abs(dates[-1]-t) > 4*np.finfo(float).eps*t
            or np.any(np.diff(dates) <= 0) or (dates.size > 1 and dates[-2] >= t)):
        raise ValueError("Monitoring dates must be strictly increasing future times ending at maturity")
    return np.diff(np.r_[0., dates[:-1], t])


def simulation_size(paths, seed, antithetic):
    try:
        paths, seed = index(paths), index(seed)
    except TypeError as exc:
        raise ValueError("Path count and seed must be integers") from exc
    if not 64 <= paths <= 10_000_000 or seed < 0 or (antithetic and paths % 2):
        raise ValueError("Require 64–10 million paths, a nonnegative seed and even antithetic path counts")
    return paths, seed


def normal_interval(value, standard_error, positives):
    if positives < 30 or standard_error <= 0:
        return None
    radius = 1.959963984540054*standard_error
    return value-radius, value+radius

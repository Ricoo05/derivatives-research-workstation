"""Correlated geometric Brownian motion with exact time-grid transitions."""
from math import sqrt
from operator import index

import numpy as np


def correlation_factor(correlation):
    """Return a factor F such that F Fᵀ reproduces the input correlation."""
    matrix = np.array(correlation, dtype=float, copy=True)
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
            or not 1 <= matrix.shape[0] <= 256 or not np.isfinite(matrix).all()):
        raise ValueError("Require a finite, square correlation matrix for 1–256 assets")
    entry_tolerance = 64*np.finfo(float).eps
    if (np.max(np.abs(matrix - matrix.T)) > entry_tolerance
            or np.max(np.abs(np.diag(matrix) - 1)) > entry_tolerance
            or np.max(np.abs(matrix)) > 1 + entry_tolerance):
        raise ValueError("Correlation must be symmetric, have unit diagonal and have entries in [-1, 1]")
    matrix = (matrix + matrix.T)*.5
    np.fill_diagonal(matrix, 1.)
    values, vectors = np.linalg.eigh(matrix)
    tolerance = entry_tolerance*values[-1]
    if values[0] < -tolerance:
        raise ValueError("Correlation matrix is not positive semidefinite")
    if values[0] > tolerance:
        return np.linalg.cholesky(matrix)

    retained = values > tolerance
    factor = vectors[:, retained]*np.sqrt(values[retained])
    # Restore unit marginal variances after dropping roundoff-sized modes.
    return factor/np.linalg.norm(factor, axis=1, keepdims=True)


class CorrelatedGBM:
    """Flat common rate and per-asset dividend yields and volatilities."""

    def __init__(self, spots, rate, dividends, vols, correlation):
        spot, dividend, vol = [np.array(x, dtype=float, copy=True) for x in (spots, dividends, vols)]
        if (spot.ndim != 1 or not 1 <= spot.size <= 256 or spot.shape != dividend.shape or spot.shape != vol.shape
                or not np.isfinite(rate) or not all(np.isfinite(x).all() for x in (spot, dividend, vol))
                or np.any(spot <= 0) or np.any(vol < 0)):
            raise ValueError("Require aligned asset vectors, positive spots and nonnegative volatilities")
        factor = correlation_factor(correlation)
        if factor.shape[0] != spot.size:
            raise ValueError("Correlation dimension must match the asset vectors")
        self._rate = float(rate)
        self._spots = spot
        self._log_spots = np.log(spot)
        self._dividends = dividend
        self._vols = vol
        with np.errstate(over="raise", invalid="raise"):
            self._drift = self.rate - dividend - .5*vol**2
            self._diffusion = vol[:, None]*factor

    @property
    def rate(self):
        return self._rate

    @property
    def assets(self):
        return self._spots.size

    @property
    def rank(self):
        """Numerical rank of the input correlation."""
        return self._diffusion.shape[1]

    def _shock(self, rng, count, horizon):
        return (rng.standard_normal((count, self.rank)) @ self._diffusion.T)*sqrt(horizon)

    def _terminal_logs(self, t, rng, count):
        return self._log_spots + (self._drift*t + self._shock(rng, count, t))

    @staticmethod
    def _check_horizon(t):
        if not np.isfinite(t) or t < 0:
            raise ValueError("Maturity must be finite and nonnegative")

    def _check_storage(self, t, count, steps=0):
        self._check_horizon(t)
        try:
            count, steps = index(count), index(steps)
        except TypeError as exc:
            raise ValueError("Path and step counts must be integers") from exc
        if count < 1 or steps < 0 or (steps+1)*count*self.assets > 16_000_000:
            raise ValueError("Require positive path count, nonnegative steps and at most 16 million spot values")
        return count, steps

    def terminal_spots(self, t, count, seed):
        """Return terminal spots as [path, asset] without a time-history array."""
        count, _ = self._check_storage(t, count)
        if t == 0:
            return np.broadcast_to(self._spots, (count, self.assets)).copy()
        with np.errstate(over="raise", invalid="raise"):
            return np.exp(self._terminal_logs(t, np.random.default_rng(seed), count))

    def paths(self, t, steps, count, seed):
        """Return exact grid spots as [time, path, asset], including time zero."""
        count, steps = self._check_storage(t, count, steps)
        if steps == 0:
            raise ValueError("A path history requires at least one time step")
        result = np.empty((steps+1, count, self.assets))
        if t == 0:
            result[:] = self._spots
            return result
        result[0] = self._spots
        rng = np.random.default_rng(seed)
        dt = t/steps
        log_spot = np.broadcast_to(self._log_spots, (count, self.assets)).copy()
        with np.errstate(over="raise", invalid="raise"):
            for observation in result[1:]:
                log_spot += self._drift*dt + self._shock(rng, count, dt)
                np.exp(log_spot, out=observation)
        return result

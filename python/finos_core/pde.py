"""Spot-aligned Black–Scholes finite differences with flat continuous carry."""
from operator import index

import numpy as np
from scipy.linalg import solve_banded

from . import Contract, price


def european_pde(s, k, t, r, q, v, call=True, n=200, steps=150, method="cn"):
    return _pde(s, k, t, r, q, v, call, n, steps, method, american=False)


def american_pde(s, k, t, r, q, v, call=True, n=400, steps=400):
    """Price continuous exercise with backward Euler on an even, spot-aligned grid.

    Rates, dividend yield and volatility are annual decimals. Maturity is in years.
    n counts log-spot intervals and steps counts time intervals.
    """
    return _pde(s, k, t, r, q, v, call, n, steps, "implicit", american=True)


def _exercise_envelope(spots, strike, horizon, rate, yield_, sign):
    """Best discounted intrinsic value on a deterministic path over [0, horizon]."""
    def exercise(time):
        return sign * (spots * np.exp(-yield_ * time) - strike * np.exp(-rate * time))

    best = np.maximum(0, np.maximum(exercise(0), exercise(horizon)))
    if np.sign(rate) == np.sign(yield_) and rate != yield_:
        log_ratio = np.log(spots) - np.log(strike) + np.log(abs(yield_)) - np.log(abs(rate))
        stationary_time = np.clip(log_ratio / (yield_ - rate), 0, horizon)
        best = np.maximum(best, exercise(stationary_time))
    return best


def _obstacle_step(band, rhs, payoff, previous, strike):
    """Solve min(Au-b, u-payoff)=0 by policy iteration."""
    value = previous
    tolerance = 2e-12 * (strike + np.abs(rhs))
    for _ in range(len(rhs) + 2):
        continuation = band[1] * value - rhs
        continuation[:-1] += band[0, 1:] * value[1:]
        continuation[1:] += band[2, :-1] * value[:-1]
        exercise = value - payoff
        if np.all(np.abs(np.minimum(continuation, exercise)) <= tolerance):
            return value

        # Exercising rows impose u[i] = payoff[i]. SciPy stores the upper
        # diagonal one column to the right of its matrix row.
        active = exercise < continuation
        policy = band.copy()
        policy[1, active] = 1
        policy[0, 1:] *= ~active[:-1]
        policy[2, :-1] *= ~active[1:]
        value = solve_banded((1, 1), policy, np.where(active, payoff, rhs), check_finite=False)
    raise ArithmeticError("American exercise policy failed its complementarity residual check")


def _pde(s, k, t, r, q, v, call, n, steps, method, american):
    if not np.isfinite([s, k, t, r, q, v]).all() or min(s, k) <= 0 or min(t, v) < 0:
        raise ValueError("Require finite inputs, positive spot and strike, and nonnegative maturity and volatility")
    try:
        n, steps = index(n), index(steps)
    except TypeError as exc:
        raise ValueError("Spatial and time interval counts must be integers") from exc
    if min(n, steps) < 2 or n % 2:
        raise ValueError("Require at least two intervals in each dimension and an even spatial grid")
    weight = {"explicit": 0., "implicit": 1., "cn": .5}[method]
    sign = 1 if call else -1
    if not t:
        return float(max(sign * (s - k), 0))
    if max(-q * t, -r * t) > np.log(np.finfo(float).max):
        raise ValueError("Discount factor exceeds the floating-point range")
    if not v:
        if american:
            with np.errstate(over="raise", invalid="raise"):
                return float(_exercise_envelope(np.asarray(s), k, t, r, q, sign))
        return price(Contract(s, k, t, r, q, v, call))

    drift = r - q - .5 * v * v
    radius = max(1., abs(np.log(k) - np.log(s)) + abs(drift) * t + 8 * v * np.sqrt(t))
    log_spot = np.log(s)
    if log_spot + radius >= np.log(np.finfo(float).max) or log_spot - radius <= np.log(np.finfo(float).tiny):
        raise ValueError("Spatial domain exceeds the representable log-spot grid")
    spots = np.exp(log_spot + np.linspace(-radius, radius, n + 1))
    spots[n // 2] = s
    u = np.maximum(sign * (spots - k), 0.)
    payoff = u[1:-1].copy() if american else None
    ends = spots[[0, -1]]
    h = 2 * radius / n
    a = .5 * (v * v / h**2 - drift / h)
    b = -v * v / h**2 - r
    c = .5 * (v * v / h**2 + drift / h)
    if min(a, c) < 0:
        raise ValueError("Refine spatial mesh for drift-dominated coefficients")
    dt = t / steps
    if american and 1 + dt * r <= 0:
        raise ValueError("Refine time grid for a diagonally dominant American exercise step")
    if weight == 0 and 1 + dt * b < 0:
        raise ValueError("Explicit stability condition failed")

    def advance(u, tau, dt, w):
        rhs = u[1:-1].copy()
        if w != 1:
            rhs += (1 - w) * dt * (a * u[:-2] + b * u[1:-1] + c * u[2:])
        if american:
            boundary = _exercise_envelope(ends, k, tau, r, q, sign)
        else:
            boundary = np.maximum(sign * (ends * np.exp(-q * tau) - k * np.exp(-r * tau)), 0)
        rhs[0] += w * dt * a * boundary[0]
        rhs[-1] += w * dt * c * boundary[1]
        if w:
            band = np.empty((3, n - 1))
            band[0, :] = -w * dt * c
            band[1, :] = 1 - w * dt * b
            band[2, :] = -w * dt * a
            if american:
                rhs = _obstacle_step(band, rhs, payoff, u[1:-1], k)
            else:
                rhs = solve_banded((1, 1), band, rhs, check_finite=False)
        return np.r_[boundary[0], rhs, boundary[1]]

    with np.errstate(over="raise", invalid="raise"):
        for i in range(steps):
            if method == "cn" and i < 2:
                u = advance(u, (i + .5) * dt, dt / 2, 1)
                u = advance(u, (i + 1) * dt, dt / 2, 1)
            else:
                u = advance(u, (i + 1) * dt, dt, weight)
    return float(u[n // 2])

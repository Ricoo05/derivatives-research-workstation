"""Out-of-sample least-squares Monte Carlo for vanilla GBM exercise policies."""
from dataclasses import dataclass
from math import exp, sqrt
from operator import index

import numpy as np
from scipy.special import ndtr

from . import Contract, price


@dataclass(frozen=True)
class LSMEstimate:
    value: float
    standard_error: float
    confidence_interval: tuple[float, float] | None
    raw_standard_error: float
    training_paths: int
    valuation_paths: int
    exercise_steps: int
    fitted_dates: int
    early_exercise_fraction: float
    positive_payoffs: int
    control_coefficient: float
    method: str


def _exact(value, steps, method, *, fraction=0., training_paths=0, fitted_dates=0):
    return LSMEstimate(
        value=float(value), standard_error=0., confidence_interval=(float(value), float(value)),
        raw_standard_error=0., training_paths=training_paths, valuation_paths=0,
        exercise_steps=steps, fitted_dates=fitted_dates, early_exercise_fraction=fraction,
        positive_payoffs=0, control_coefficient=0., method=method,
    )


@dataclass(frozen=True)
class _Continuation:
    low: float
    high: float
    coefficients: np.ndarray

    def __call__(self, spot):
        # Hold the fitted value at the edge of the training range for tail paths.
        x = 2 * (np.clip(spot, self.low, self.high) - self.low) / (self.high - self.low) - 1
        return np.polynomial.polynomial.polyval(x, self.coefficients)


def _advance(spot, rng, drift, diffusion):
    return spot * np.exp(drift + diffusion * rng.standard_normal(spot.size))


def _european_floors(strike, rate, yield_, vol, sign, remaining):
    """At each exercise date, holding until expiry is a feasible alternative."""
    log_strike = np.log(strike)

    def floor(time):
        width = vol * sqrt(time)
        stock_discount, strike_pv = exp(-yield_ * time), strike * exp(-rate * time)
        log_carry = (rate - yield_) * time

        def european(spot):
            with np.errstate(divide="ignore"):
                d1 = (np.log(spot) - log_strike + log_carry) / width + width / 2
            return sign * (
                spot * stock_discount * ndtr(sign * d1) - strike_pv * ndtr(sign * (d1 - width))
            )

        return european

    return [floor(time) for time in remaining]


def _exercise(rule, floor, spot, intrinsic):
    return intrinsic > floor(spot) + np.maximum(rule(spot), 0.)


def _train(spots, discounts, payoff, floors):
    terminal = discounts[-1] * payoff(spots[-1])
    cash = terminal.copy()
    policy = [None] * len(discounts)
    for i in range(len(discounts) - 2, -1, -1):
        immediate = payoff(spots[i])
        itm = np.flatnonzero(immediate > 0)
        # Avoid fitting a quadratic to a thin or degenerate cross section.
        if itm.size < 16:
            continue
        observed = spots[i, itm]
        low, high = observed.min(), observed.max()
        if low == high:
            continue
        x = 2 * (observed - low) / (high - low) - 1
        basis = np.polynomial.polynomial.polyvander(x, 2)
        # Regress the incremental cash flow over holding to expiry. The
        # conditional mean of the terminal leg is known from Black–Scholes.
        target = (cash[itm] - terminal[itm]) / discounts[i]
        coefficients, _, rank, _ = np.linalg.lstsq(basis, target, rcond=None)
        if rank != 3:
            continue
        policy[i] = _Continuation(low, high, coefficients)
        exercise = itm[_exercise(policy[i], floors[i], observed, immediate[itm])]
        cash[exercise] = discounts[i] * immediate[exercise]
    return policy, cash, terminal


def _value_policy(policy, start, discounts, payoff, floors, rng, drift, diffusion, count, beta, european):
    """Run the locked policy in forward time and merge batch moments."""
    done = early_exercises = positive_payoffs = 0
    mean = np.zeros(2)
    sum_squares = np.zeros(2)
    while done < count:
        batch = min(count - done, 32_768)
        spot = np.full(batch, start, dtype=float)
        cash = np.zeros(batch)
        alive = np.ones(batch, dtype=bool)
        for discount, continuation, floor in zip(discounts[:-1], policy[:-1], floors):
            spot = _advance(spot, rng, drift, diffusion)
            if continuation is None:
                continue
            immediate = payoff(spot)
            itm = np.flatnonzero(alive & (immediate > 0))
            exercise = itm[_exercise(continuation, floor, spot[itm], immediate[itm])]
            cash[exercise] = discount * immediate[exercise]
            alive[exercise] = False
        early_exercises += batch - np.count_nonzero(alive)

        spot = _advance(spot, rng, drift, diffusion)
        terminal = discounts[-1] * payoff(spot)
        cash[alive] = terminal[alive]
        positive_payoffs += np.count_nonzero(cash)
        observations = np.stack((cash - beta * (terminal - european), cash))
        batch_mean = observations.mean(axis=1)
        delta = batch_mean - mean
        total = done + batch
        sum_squares += batch * observations.var(axis=1) + delta**2 * done * batch / total
        mean += delta * batch / total
        done = total
    return (
        float(mean[0]), np.sqrt(sum_squares / (done * (done - 1))),
        float(early_exercises / count), int(positive_payoffs),
    )


def longstaff_schwartz(
    s, k, t, r, q, v, call=True, *, steps=50, training_paths=32_768, valuation_paths=65_536, seed=42
):
    """Price a vanilla option with exercise at 0, T/steps, ..., T.

    Uses exact GBM transitions with flat annual decimal rates, dividend yield
    and volatility. The confidence interval measures valuation sampling error
    conditional on the trained policy and is omitted for sparse payoffs.
    Analytic and deterministic cases report zero simulated paths.
    """
    if not np.isfinite([s, k, t, r, q, v]).all() or min(s, k) <= 0 or min(t, v) < 0:
        raise ValueError("Require finite inputs, positive spot and strike, and nonnegative maturity and volatility")
    try:
        steps, training_paths, valuation_paths, seed = map(index, (steps, training_paths, valuation_paths, seed))
    except TypeError as exc:
        raise ValueError("Steps, path counts and seed must be integers") from exc
    if not 1 <= steps <= 512 or not 16 <= training_paths or training_paths * steps > 16_000_000:
        raise ValueError("Require 1–512 exercise steps, at least 16 training paths and at most 16 million training points")
    if not 32 <= valuation_paths <= 10_000_000 or seed < 0:
        raise ValueError("Require 32–10 million valuation paths and a nonnegative seed")

    sign = 1 if call else -1

    def payoff(spot):
        return np.maximum(sign * (spot - k), 0.)

    intrinsic = max(0., sign * (s - k))
    if not t:
        return _exact(intrinsic, steps, "expired")

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        dates = np.linspace(0., t, steps + 1)
        if not v:
            cash = np.maximum(sign * (s * np.exp(-q * dates) - k * np.exp(-r * dates)), 0.)
            best = int(np.argmax(cash))
            value = float(cash[best])
            fraction = float(best < steps and value > 0)
            return _exact(value, steps, "deterministic", fraction=fraction)

        european = price(Contract(s, k, t, r, q, v, call))
        if (call and r >= 0 >= q) or (not call and q >= 0 >= r) or steps == 1:
            value = max(european, intrinsic)
            fraction = float(intrinsic > 0 and intrinsic >= european)
            return _exact(value, steps, "analytical", fraction=fraction)

        training_seed, valuation_seed = np.random.SeedSequence(seed).spawn(2)
        rng = np.random.default_rng(training_seed)
        dt = t / steps
        drift, diffusion = (r - q - .5 * v**2) * dt, v * sqrt(dt)
        discounts = np.exp(-r * dates[1:])
        floors = _european_floors(k, r, q, v, sign, t - dates[1:-1])
        spots = np.empty((steps, training_paths))
        current = np.full(training_paths, s, dtype=float)
        for row in spots:
            current = _advance(current, rng, drift, diffusion)
            row[:] = current
        policy, training_cash, training_terminal = _train(spots, discounts, payoff, floors)
        del spots
        fitted_dates = sum(rule is not None for rule in policy)
        if intrinsic > 0 and intrinsic >= max(float(training_cash.mean()), european):
            return _exact(
                intrinsic, steps, "immediate_exercise", fraction=1.,
                training_paths=training_paths, fitted_dates=fitted_dates,
            )

        # Estimate the coefficient on the training stream so the holdout
        # observations are IID conditional on both the policy and coefficient.
        centered = training_terminal - training_terminal.mean()
        variance = np.mean(centered**2)
        beta = float(np.mean((training_cash - training_cash.mean()) * centered) / variance) if variance else 0.
        value, errors, fraction, positive_payoffs = _value_policy(
            policy, s, discounts, payoff, floors, np.random.default_rng(valuation_seed),
            drift, diffusion, valuation_paths, beta, european,
        )
    se, raw_se = map(float, errors)
    width = 1.959963984540054 * se
    interval = (value - width, value + width) if positive_payoffs >= 30 and se > 0 else None
    return LSMEstimate(
        value, se, interval, raw_se, training_paths, valuation_paths,
        steps, fitted_dates, fraction, positive_payoffs, beta, "longstaff_schwartz",
    )

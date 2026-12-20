"""European arithmetic and geometric baskets under correlated GBM."""
from dataclasses import dataclass
from math import exp, log, sqrt
from operator import index

import numpy as np

from . import Contract, price


@dataclass(frozen=True)
class BasketEstimate:
    value: float
    standard_error: float
    confidence_interval: tuple[float, float] | None
    raw_value: float
    raw_standard_error: float
    valuation_paths: int
    observations: int
    pilot_paths: int
    geometric_reference: float
    control_coefficient: float
    method: str


def _basket_inputs(model, weights, strike, t):
    model._check_horizon(t)
    weights = np.asarray(weights, dtype=float)
    if (weights.shape != (model.assets,) or not np.isfinite(weights).all() or np.any(weights < 0)
            or not np.any(weights > 0) or not np.isfinite(strike) or strike <= 0):
        raise ValueError("Require nonnegative asset quantities with positive total and a positive strike")
    total = float(weights.sum())
    if not np.isfinite(total):
        raise ValueError("Basket weight sum exceeds the floating-point range")
    return weights, total, weights > 0


def _geometric_price(model, weights, total, strike, t, call):
    proportions = weights/total
    mean_log = log(total) + proportions @ (model._log_spots + model._drift*t)
    exposure = proportions @ model._diffusion
    variance_rate = float(exposure @ exposure)
    forward = exp(mean_log + .5*variance_rate*t)
    return price(Contract(forward, strike, t, model.rate, model.rate, sqrt(variance_rate), call))


def geometric_basket_price(model, weights, strike, t, call=True):
    """Price G = sum(weights) × product(S_i ** normalized_weights_i)."""
    weights, total, _ = _basket_inputs(model, weights, strike, t)
    return _geometric_price(model, weights, total, strike, t, call)


def _arithmetic_payoff(log_spots, quantities, strike, sign, discount):
    return discount*np.maximum(sign*(np.exp(log_spots) @ quantities - strike), 0.)


def _path_counts(paths, pilot, antithetic):
    try:
        paths, pilot = index(paths), index(pilot)
    except TypeError as exc:
        raise ValueError("Valuation and pilot path counts must be integers") from exc
    if not 64 <= paths <= 10_000_000 or not 64 <= pilot <= 65_536:
        raise ValueError("Require 64–10 million valuation paths and 64–65,536 pilot paths")
    if antithetic and (paths % 2 or pilot % 2):
        raise ValueError("Antithetic path counts must be even")
    return paths, pilot


def arithmetic_basket_mc(
    model, weights, strike, t, call=True, *, paths=65_536, seed=42, antithetic=True,
    control=True, pilot_paths=4096,
):
    """Estimate the payoff on sum(weight_i × S_i) with independent batches.

    The default geometric control coefficient is fitted on pilot draws and
    frozen before valuation. Antithetic pairs count as one observation each.
    """
    n, pilot_paths = _path_counts(paths, pilot_paths, antithetic)
    weights, total, active = _basket_inputs(model, weights, strike, t)
    geo_reference = _geometric_price(model, weights, total, strike, t, call)
    sign = 1 if call else -1
    discount = exp(-model.rate*t)
    if t == 0 or not np.any(model._vols[active]):
        spots = model._spots[active]*np.exp((model.rate-model._dividends[active])*t)
        exact = discount*max(0., sign*(weights[active] @ spots - strike))
        return BasketEstimate(exact, 0., (exact, exact), exact, 0., 0, 0, 0, geo_reference, 0., "deterministic")
    if np.count_nonzero(active) == 1:
        asset = int(np.flatnonzero(active)[0])
        contract = Contract(weights[asset]*model._spots[asset], strike, t, model.rate,
                            model._dividends[asset], model._vols[asset], call)
        exact = price(contract)
        return BasketEstimate(exact, 0., (exact, exact), exact, 0., 0, 0, 0, geo_reference, 0., "analytical")

    pair_size = 2 if antithetic else 1
    location = (model._log_spots + model._drift*t)[active]
    quantities = weights[active]
    geometric_weights = quantities/total
    log_total = log(total)
    pilot_seed, valuation_seed = np.random.SeedSequence(seed).spawn(2)

    def payoff(log_spots, use_control):
        arithmetic = _arithmetic_payoff(log_spots, quantities, strike, sign, discount)
        geometric = None
        if use_control:
            geo_spot = np.exp(log_total + log_spots @ geometric_weights)
            geometric = discount*np.maximum(sign*(geo_spot-strike), 0.)
        return arithmetic, geometric

    def draw(rng, size, use_control):
        shock = model._shock(rng, size, t)[:, active]
        arithmetic, geometric = payoff(location + shock, use_control)
        if antithetic:
            mirror, mirror_geo = payoff(location - shock, use_control)
            arithmetic = .5*(arithmetic + mirror)
            if use_control:
                geometric = .5*(geometric + mirror_geo)
        return arithmetic, geometric

    beta = 0.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if control:
            pilot, geometric = draw(np.random.default_rng(pilot_seed), pilot_paths//pair_size, True)
            # Sparse pilot controls produce unstable ratios, so use raw MC.
            centered = geometric - geometric.mean()
            variance = np.mean(centered**2)
            if np.count_nonzero(geometric) >= 30 and variance > 0:
                beta = float(np.mean((pilot-pilot.mean())*centered)/variance)

        rng = np.random.default_rng(valuation_seed)
        done = positives = 0
        mean = np.zeros(2)
        sum_squares = np.zeros(2)
        observations = n//pair_size
        batch_limit = min(16_384, 262_144//model.assets)
        while done < observations:
            batch = min(observations-done, batch_limit)
            raw, geometric = draw(rng, batch, beta != 0.)
            adjusted = raw - beta*(geometric-geo_reference) if beta else raw
            sample = np.stack((adjusted, raw))
            delta = sample.mean(axis=1) - mean
            new_count = done + batch
            sum_squares += batch*sample.var(axis=1) + delta**2*done*batch/new_count
            mean += delta*batch/new_count
            positives += np.count_nonzero(raw)
            done = new_count

    value, raw_value = map(float, mean)
    se, raw_se = map(float, np.sqrt(sum_squares/(done*(done-1))))
    width = 1.959963984540054*se
    interval = (value-width, value+width) if positives >= 30 and se > 0 else None
    return BasketEstimate(value, se, interval, raw_value, raw_se, n, observations,
                          pilot_paths if control else 0, geo_reference, beta, "monte_carlo")

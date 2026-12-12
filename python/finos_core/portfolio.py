"""Same-currency multi-asset option portfolio risk under physical return shocks."""

from dataclasses import dataclass
from math import sqrt
from operator import index

import numpy as np
from scipy.stats import norm

from .multiasset import correlation_factor
from .risk import book, mark, tail


@dataclass(frozen=True)
class EquityRiskAsset:
    name: str
    spot: float
    dividend: float
    volatility: float

    def __post_init__(self):
        if (not self.name.strip() or not np.isfinite([self.spot, self.dividend, self.volatility]).all()
                or min(self.spot, self.volatility) <= 0):
            raise ValueError("Require asset names, positive spots and quote volatilities, and finite yields")


def estimate_covariance(log_returns, *, method="sample", decay=.94, shrinkage=0.):
    """Estimate daily covariance and optionally shrink cross-covariances toward zero."""
    returns = np.asarray(log_returns, dtype=float)
    if (returns.ndim != 2 or returns.shape[0] < 2 or not 1 <= returns.shape[1] <= 256
            or not np.isfinite(returns).all()):
        raise ValueError("Require a finite return matrix with at least two daily observations")
    if not (np.isfinite([decay, shrinkage]).all() and 0 < decay < 1 and 0 <= shrinkage <= 1):
        raise ValueError("Decay must be in (0,1) and shrinkage in [0,1]")
    with np.errstate(over="raise", invalid="raise"):
        if method == "sample":
            residuals = returns-returns.mean(axis=0)
            covariance = residuals.T @ residuals/(len(returns)-1)
        elif method == "ewma":
            weights = np.power(decay, np.arange(len(returns)-1, -1, -1))
            scaled = returns*np.sqrt(weights/weights.sum())[:, None]
            covariance = scaled.T @ scaled
        else:
            raise ValueError("Unknown covariance estimation method")
        return (1-shrinkage)*covariance + shrinkage*np.diag(np.diag(covariance))


def _factorize(covariance):
    active = np.diag(covariance) > 0
    corr = np.eye(len(active))
    if not np.any(active):
        return np.empty((len(active), 0)), corr
    std = np.sqrt(np.diag(covariance)[active])
    # Divide one scale at a time to avoid intermediate underflow in the product.
    active_block = covariance[np.ix_(active, active)] / std[:, None] / std
    corr[np.ix_(active, active)] = (active_block + active_block.T)/2
    np.fill_diagonal(corr, 1.)
    factor = correlation_factor(corr[np.ix_(active, active)])
    full = np.zeros((len(active), factor.shape[1]))
    full[active] = std[:, None]*factor
    return full, corr


def es_components(position_losses, confidence):
    """Return portfolio VaR, ES and additive contributions with symmetric tie allocation."""
    losses = np.asarray(position_losses, dtype=float)
    if losses.ndim != 2 or losses.shape[1] < 1 or not np.isfinite(losses).all():
        raise ValueError("Require a finite path-by-position loss matrix")
    total = losses.sum(axis=1)
    var, es = tail(total, confidence)
    above, ties = total > var, total == var
    mass = len(total)*(1-confidence)
    partial = np.clip((mass-np.count_nonzero(above))/np.count_nonzero(ties), 0., 1.)
    weights = np.where(above, 1., np.where(ties, partial, 0.))/mass
    return var, es, weights @ losses


def multiasset_portfolio_risk(assets, rate, positions, log_returns, *, days=1, confidence=.975,
                             method="sample", decay=.94, shrinkage=0., paths=8192, seed=42):
    """Estimate physical return covariance and revalue each option on common shocks.

    Positions use integer zero-based asset indices. All values use the same reporting
    currency. The annual quote volatility used for repricing is supplied separately
    from the daily physical returns used to estimate the shock covariance.
    """
    assets, positions = tuple(assets), tuple(positions)
    try:
        days, paths = index(days), index(paths)
    except TypeError as exc:
        raise ValueError("Days and path count must be integers") from exc
    if (not 1 <= len(assets) <= 256 or len({asset.name.strip() for asset in assets}) != len(assets)
            or not positions or days < 1 or paths < 2 or paths*(len(positions)+len(assets)) > 4_000_000
            or not np.isfinite(rate) or not 0 < confidence < 1):
        raise ValueError("Require distinct assets, positions, a positive risk horizon and a supported path count")
    horizon = days/252
    if any(not 0 <= index(position["asset"]) < len(assets) or position["years"] < horizon for position in positions):
        raise ValueError("Invalid underlying index or a position matures before the risk horizon")
    cov = estimate_covariance(log_returns, method=method, decay=decay, shrinkage=shrinkage)
    if cov.shape != (len(assets), len(assets)):
        raise ValueError("Return columns must match the assets")
    factor, corr = _factorize(cov)
    gaussian = np.random.default_rng(seed).standard_normal((paths, factor.shape[1]))
    shocks = gaussian @ factor.T * sqrt(days)
    decomposition = np.empty((paths, len(positions)))
    rows = []
    exposures = np.zeros(len(assets))
    for j, position in enumerate(positions):
        i = position["asset"]
        asset = assets[i]
        row = book(asset.spot, rate, asset.dividend, asset.volatility, [position])[0]
        exposures[i] += row["delta"]*asset.spot
        with np.errstate(over="raise", invalid="raise"):
            scenario_spots = asset.spot*np.exp(shocks[:, i])
            stressed = position["quantity"] * mark(
                scenario_spots, position["strike"], position["years"]-horizon, rate,
                asset.dividend, asset.volatility, position["call"],
            )
        decomposition[:, j] = row["value"]-stressed
        rows.append(row)
    total = decomposition.sum(axis=1)
    var, es, component = es_components(decomposition, confidence)
    gross = sum(abs(row["value"]) for row in rows)
    for j, row in enumerate(rows):
        row["component_es"] = float(component[j])
        row["incremental_es"] = es-tail(total-decomposition[:, j], confidence)[1]
    breakdown = []
    for i, asset in enumerate(assets):
        indices = [j for j, row in enumerate(rows) if row["asset"] == i]
        lost = decomposition[:, indices].sum(axis=1)
        breakdown.append(dict(
            name=asset.name, value=sum(rows[j]["value"] for j in indices),
            gross_npv_share=sum(abs(rows[j]["value"]) for j in indices)/gross if gross else None,
            delta_dollars=float(exposures[i]), component_es=float(component[indices].sum()),
            incremental_es=es-tail(total-lost, confidence)[1],
        ))
    active = np.diag(cov) > 0
    reported_corr = [[float(corr[i, j]) if active[i] and active[j] else None
                      for j in range(len(assets))] for i in range(len(assets))]
    return dict(
        value=sum(row["value"] for row in rows), var=var, es=es, losses=total.tolist(),
        delta_normal_var=float(norm.ppf(confidence)*np.linalg.norm(exposures @ factor)*sqrt(days)),
        rows=rows, assets=breakdown, covariance=cov.tolist(), correlation=reported_corr,
        rank=factor.shape[1], observations=len(log_returns), confidence=confidence, days=days,
    )

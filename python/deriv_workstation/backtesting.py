"""Walk-forward one-day portfolio loss forecasts on observed log returns."""

from math import sqrt
from operator import index

import numpy as np
from scipy.stats import norm

from .risk import book, mark, tail, var_backtest


def portfolio_backtest(spot, rate, dividend, quote_volatility, positions, log_returns, *,
                       window=252, confidence=.975, decay=.94, samples=4096, seed=42):
    """Forecast one-day VaR and ES on a fixed-position, constant-maturity option book.

    Each date reopens the specified portfolio from that date's observed spot.
    Its realized one-day loss holds those options, with their maturities aged one
    business day. All forecasts use only the preceding observed returns.
    """
    returns = np.asarray(log_returns, dtype=float)
    try:
        window, samples = index(window), index(samples)
    except TypeError as exc:
        raise ValueError("Lookback and Monte Carlo sample counts must be integers") from exc
    if (not np.isfinite([spot, rate, dividend, quote_volatility, confidence, decay]).all()
            or min(spot, quote_volatility) <= 0 or not 0 < confidence < 1 or not 0 < decay < 1):
        raise ValueError("Require a positive spot and quote volatility, finite rates, and confidence and decay in (0,1)")
    if (returns.ndim != 1 or not np.isfinite(returns).all() or window < 2
            or returns.size < window+3 or not 2 <= samples <= 100_000):
        raise ValueError("Require a finite return series with a lookback, three test days and a valid sample count")
    horizon = 1/252
    positions = tuple(positions)
    aged = [{**position, "years": position["years"]-horizon} for position in positions]
    if not aged or any(item["years"] <= 0 for item in aged):
        raise ValueError("Each portfolio position must have more than one business day to maturity")

    def revalue(spots):
        return sum(item["quantity"] * mark(spots, item["strike"], item["years"], rate,
                                           dividend, quote_volatility, item["call"]) for item in aged)

    methods = {name: {"var": [], "es": []}
               for name in ("historical", "delta_normal", "delta_gamma", "monte_carlo")}
    losses = []
    daily_volatility = []
    z_score = norm.ppf(confidence)
    tail_score = norm.pdf(z_score)/(1-confidence)
    # Reuse the same standard draws across forecasts and across full and approximate revaluation.
    normals = np.random.default_rng(seed).standard_normal(samples)
    variance = float(np.mean(returns[:window]**2))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        observed_spot = np.exp(np.log(spot) + np.r_[0., np.cumsum(returns)])
        if np.any(observed_spot <= 0):
            raise ValueError("Observed spot path exceeds floating-point range")
        realized_marks = revalue(observed_spot[window+1:])
        for offset, day in enumerate(range(window, returns.size)):
            current_spot = float(observed_spot[day])
            initial = book(current_spot, rate, dividend, quote_volatility, positions)
            aged_book = book(current_spot, rate, dividend, quote_volatility, aged)
            current_value = sum(row["value"] for row in initial)
            age_loss = current_value - float(revalue(np.array([current_spot]))[0])
            delta = sum(row["delta"] for row in aged_book)
            gamma = sum(row["gamma"] for row in aged_book)
            loss_sigma = abs(delta*current_spot)*sqrt(variance)
            daily_volatility.append(sqrt(variance))
            methods["delta_normal"]["var"].append(float(age_loss + z_score*loss_sigma))
            methods["delta_normal"]["es"].append(float(age_loss + tail_score*loss_sigma))

            historical_spots = current_spot*np.exp(returns[day-window:day])
            log_moves = sqrt(variance)*normals
            increments = current_spot*np.expm1(log_moves)
            for method, scenarios in (
                ("historical", current_value - revalue(historical_spots)),
                ("delta_gamma", age_loss - delta*increments - .5*gamma*increments**2),
                ("monte_carlo", current_value - revalue(current_spot*np.exp(log_moves))),
            ):
                var, es = tail(scenarios, confidence)
                methods[method]["var"].append(var)
                methods[method]["es"].append(es)
            losses.append(float(current_value - realized_marks[offset]))
            variance = decay*variance + (1-decay)*returns[day]**2

    for data in methods.values():
        data["coverage"] = var_backtest(losses, data["var"], confidence)
    return dict(
        day_indices=list(range(window, returns.size)), losses=losses, methods=methods,
        forecast_spot=observed_spot[window:-1].tolist(), daily_volatility=daily_volatility,
        confidence=confidence, window=window, decay=decay, samples=samples,
    )

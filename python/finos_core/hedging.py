"""Paired, self-financing stock hedge experiments on Merton jump-diffusion paths."""

from math import exp, sqrt
from operator import index

import numpy as np

from .analytics import implied_vol
from .merton import MertonJumps, merton_delta, merton_series
from .processes import paths
from .risk import tail


def _metrics(pnl, fees, financed_fees, confidence):
    var, expected_shortfall = tail(-pnl, confidence)
    return dict(
        errors=pnl.tolist(), mean=float(pnl.mean()), rms=float(np.sqrt(np.mean(pnl**2))),
        gross_rms=float(np.sqrt(np.mean((pnl+financed_fees)**2))),
        mean_cost=float(np.mean(fees)), mean_financed_cost=float(np.mean(financed_fees)),
        loss_var=var, loss_es=expected_shortfall,
    )


def _paired_summary(gap):
    mean = float(gap.mean())
    se = float(gap.std(ddof=1)/sqrt(gap.size))
    return dict(mean=mean, standard_error=se, confidence_interval=[mean-1.96*se, mean+1.96*se])


def _rebalance(spot, times, strike, rate, dividend, diffusion_vol, proxy_vol,
               jumps, call, premium, transaction_cost, confidence):
    # Rows are the matched Merton and the premium-matched Black–Scholes strategies.
    cash = np.full((2, spot.shape[1]), premium)
    stock = np.zeros_like(cash)
    fees = np.zeros_like(cash)
    financed_fees = np.zeros_like(cash)
    trace = []
    maturity = float(times[-1])
    proxy = MertonJumps(0.)
    for index, (time, level) in enumerate(zip(times, spot, strict=True)):
        if index:
            elapsed = float(time-times[index-1])
            funding = exp(rate*elapsed)
            cash *= funding
            financed_fees *= funding
            # Dividend reinvestment grows the ex-dividend shares held between trades.
            stock *= exp(dividend*elapsed)
        remaining = maturity - float(time)
        if remaining:
            matched = merton_delta(level, strike, remaining, rate, dividend, diffusion_vol, jumps, call)
            black = merton_delta(level, strike, remaining, rate, dividend, proxy_vol, proxy, call)
            target = np.stack((matched, black))
        else:
            target = np.zeros_like(stock)
        trade = target - stock
        fee = np.abs(trade) * level * transaction_cost
        cash -= trade*level + fee
        fees += fee
        financed_fees += fee
        stock = target
        mark = (premium if index == 0 else float(merton_series(
            float(level[0]), strike, remaining, rate, dividend, diffusion_vol, jumps, call,
        ).prices[0]))
        first_path_pnl = cash[:, 0] + stock[:, 0]*level[0] - mark
        trace.append(dict(time=float(time), spot=float(level[0]), liability=mark,
                          shares=stock[:, 0].tolist(), cash=cash[:, 0].tolist(),
                          fees=fees[:, 0].tolist(), pnl=first_path_pnl.tolist()))
    payoff = np.maximum((1 if call else -1)*(spot[-1]-strike), 0.)
    pnl = cash - payoff
    return dict(
        matched=_metrics(pnl[0], fees[0], financed_fees[0], confidence),
        proxy=_metrics(pnl[1], fees[1], financed_fees[1], confidence),
        paired_pnl_gap=_paired_summary(pnl[1]-pnl[0]),
        paired_squared_error_gap=_paired_summary(pnl[1]**2-pnl[0]**2),
        trace=trace,
    )


def hedge_model_comparison(s, k, t, r, q, v, jumps, *, frequencies=(12, 48, 192),
                           count=8192, seed=42, cost_bps=0., confidence=.95, call=True):
    """Compare unhedged, matched Merton delta, and Black–Scholes delta on identical paths.

    Both hedge books sell the same option at the same Merton premium. The proxy vol
    matches that premium at inception and remains constant. Proportional cost in bp
    is assessed on active stock trades, including liquidation. The continuous yield
    is reinvested between hedge times. Every frequency must divide the finest grid.
    """
    try:
        grid = tuple(sorted({index(n) for n in frequencies}))
        count = index(count)
    except TypeError as exc:
        raise ValueError("Rebalancing intervals and path count must be integers") from exc
    if not grid or grid[0] <= 0 or any(grid[-1] % n for n in grid):
        raise ValueError("Each positive rebalancing frequency must divide the finest grid")
    if count < 2 or (grid[-1]+1)*count > 4_000_000:
        raise ValueError("Hedging requires at least two paths and at most four million path nodes")
    if (not isinstance(jumps, MertonJumps) or not np.isfinite([s, k, t, r, q, v, cost_bps, confidence]).all()
            or min(s, k, t) <= 0 or min(v, cost_bps) < 0 or not 0 < confidence < 1):
        raise ValueError("Invalid model-comparison market, transaction costs or confidence inputs")
    premium = float(merton_series(s, k, t, r, q, v, jumps, call).prices[0])
    has_jumps = jumps.intensity > 0 and (jumps.mean_log_jump != 0 or jumps.jump_vol != 0)
    proxy_vol = implied_vol(premium, s, k, t, r, q, call) if has_jumps else v
    spot = paths(s, t, r, q, v, grid[-1], count, seed, "Merton", jumps)[0]
    times = np.linspace(0., t, grid[-1]+1)
    cost = cost_bps/10000
    runs = []
    for steps in grid:
        stride = grid[-1]//steps
        run = _rebalance(spot[::stride], times[::stride], k, r, q, v, proxy_vol,
                         jumps, call, premium, cost, confidence)
        runs.append(dict(steps=steps, **run))
    payoff = np.maximum((1 if call else -1)*(spot[-1]-k), 0.)
    full_costs = np.zeros_like(payoff)
    unhedged = _metrics(premium*exp(r*t)-payoff, full_costs, full_costs, confidence)
    return dict(premium=premium, proxy_vol=proxy_vol, paths=count, confidence=confidence,
                unhedged=unhedged, runs=runs)

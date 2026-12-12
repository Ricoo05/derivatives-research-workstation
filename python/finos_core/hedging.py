"""Paired self-financing stock and option hedge experiments."""

from dataclasses import dataclass
from math import exp, pi, sqrt
from operator import index

import numpy as np
from scipy.special import ndtr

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


@dataclass(frozen=True)
class HedgeOption:
    strike: float
    years: float
    call: bool = True

    def __post_init__(self):
        if not np.isfinite([self.strike, self.years]).all() or min(self.strike, self.years) <= 0:
            raise ValueError("Hedge option strike and maturity must be positive and finite")


@dataclass(frozen=True)
class HedgeExecution:
    stock_half_spread_bps: float = 0.
    option_half_spread_bps: float = 0.
    slippage_bps: float = 0.

    def __post_init__(self):
        values = (self.stock_half_spread_bps, self.option_half_spread_bps, self.slippage_bps)
        if not np.all(np.isfinite(values)) or min(values) < 0:
            raise ValueError("Half-spreads and slippage must be finite and nonnegative")


def _option_quote(spot, vol, strike, remaining, rate, dividend, call):
    sign = 1 if call else -1
    if remaining == 0:
        zero = np.zeros_like(spot)
        return np.maximum(sign*(spot-strike), 0), zero, zero, zero
    sqrtt = sqrt(remaining)
    scale = vol*sqrtt
    log_moneyness = np.log(spot) - np.log(strike) + (rate-dividend)*remaining
    d1 = log_moneyness/scale + scale/2
    d2 = d1 - scale
    dividend_discount = exp(-dividend*remaining)
    prepaid = spot*dividend_discount
    strike_pv = strike*exp(-rate*remaining)
    intrinsic = np.maximum(sign*(prepaid-strike_pv), 0)
    value = np.clip(sign*(prepaid*ndtr(sign*d1)-strike_pv*ndtr(sign*d2)),
                    intrinsic, prepaid if call else strike_pv)
    discounted_density = dividend_discount * np.exp(-.5*d1**2)/sqrt(2*pi)
    return (value, sign*dividend_discount*ndtr(sign*d1),
            discounted_density/(spot*scale), spot*discounted_density*sqrtt)


def _limited_ratio(required, sensitivity, floor, limit):
    available = sensitivity > floor
    max_exposure = limit*sensitivity
    numerator = np.clip(required, -max_exposure, max_exposure)
    units = np.divide(numerator, sensitivity, out=np.zeros_like(required), where=available)
    limited = (np.abs(required) > max_exposure) | (~available & (np.abs(required) > floor))
    return units, limited


def _quote_targets(sensitivities, spot, option_limit, maturities):
    # Assets are stock, short-maturity hedge option, long-maturity hedge option.
    # Strategy order matches the returned statistics and synchronized ledger.
    delta, gamma, vega = sensitivities
    target = np.zeros((4, 3, spot.size))
    target[1, 1], gamma_limited = _limited_ratio(gamma[0], gamma[1], 1e-12/spot, option_limit)
    target[2, 1], vega_limited = _limited_ratio(vega[0], vega[1], 1e-12*spot, option_limit)
    # Vega = S^2 * vol * remaining * gamma. Solve in gamma units.
    liability_time, near_time, far_time = maturities
    near_fraction = (far_time-liability_time)/(far_time-near_time)
    target[3, 1], near_limited = _limited_ratio(
        gamma[0]*near_fraction, gamma[1], 1e-12/spot, option_limit,
    )
    target[3, 2], far_limited = _limited_ratio(
        gamma[0]*(1-near_fraction), gamma[2], 1e-12/spot, option_limit,
    )
    target[:, 0] = delta[0] - target[:, 1]*delta[1] - target[:, 2]*delta[2]
    return target, (0, gamma_limited.sum().item(), vega_limited.sum().item(),
                    (near_limited | far_limited).sum().item())


def hedge_greeks_comparison(s, liability, near, far, r, q, heston, *, execution=HedgeExecution(),
                            steps=48, count=8192, seed=42, confidence=.975, option_limit=20.):
    """Replay delta, delta–gamma, delta–vega and combined hedges on shared Heston paths.

    Synthetic option quotes use Black–Scholes with the same observed volatility
    for all strikes and expiries at each time. This isolates the response to a
    moving quote volatility. Both hedging options outlive the short liability
    and have distinct maturities. All holdings are liquidated when it settles.
    """
    try:
        steps, count = index(steps), index(count)
    except TypeError as exc:
        raise ValueError("Step and path counts must be integers") from exc
    if steps < 1 or count < 2 or (steps+1)*count > 4_000_000:
        raise ValueError("Require positive steps, at least two paths and at most four million path nodes")
    if not (0 < liability.years < near.years < far.years):
        raise ValueError("The liability must expire before both distinctly ordered hedge options")
    if (not np.isfinite([s, r, q, confidence, option_limit]).all() or min(s, option_limit) <= 0
            or not 0 < confidence < 1):
        raise ValueError("Invalid hedge inputs or option limit")
    maturities = np.array([liability.years, near.years, far.years])
    spot, variance = paths(s, liability.years, r, q, 0., steps, count, seed, "Heston", heston, scheme="qe_m")
    times = np.linspace(0., liability.years, steps+1)
    quoted_vol = np.sqrt(np.maximum(variance, 1e-8))
    spread_rates = np.array([execution.stock_half_spread_bps, execution.option_half_spread_bps,
                             execution.option_half_spread_bps]) / 10_000
    slippage_rate = execution.slippage_bps / 10_000
    cash = np.zeros((4, count))
    stock_and_options = np.zeros((4, 3, count))
    spreads = np.zeros_like(cash)
    slippage = np.zeros_like(cash)
    financed = np.zeros_like(cash)
    limited_counts = np.zeros(4, dtype=int)
    trace = []
    for step, (time, level, vol) in enumerate(zip(times, spot, quoted_vol, strict=True)):
        if step:
            elapsed = float(time-times[step-1])
            funding = exp(r*elapsed)
            cash *= funding
            financed *= funding
            stock_and_options[:, 0] *= exp(q*elapsed)
        remaining = maturities-time
        quotes, deltas, gammas, vegas = np.stack([
            _option_quote(level, vol, option.strike, left, r, q, option.call)
            for option, left in zip((liability, near, far), remaining, strict=True)
        ]).transpose(1, 0, 2)
        if step == 0:
            premium = float(quotes[0, 0])
            cash.fill(premium)
        if step < steps:
            targets, limited = _quote_targets((deltas, gammas, vegas), level, option_limit, maturities)
            limited_counts += limited
        else:
            targets = np.zeros_like(stock_and_options)
        marks = np.vstack((level, quotes[1:]))
        trade = targets-stock_and_options
        turnover = np.abs(trade)*marks
        spread_fee = np.sum(turnover*spread_rates[:, None], axis=1)
        slippage_fee = np.sum(turnover, axis=1)*slippage_rate
        trade_cost = spread_fee+slippage_fee
        cash -= np.sum(trade*marks, axis=1) + trade_cost
        spreads += spread_fee
        slippage += slippage_fee
        financed += trade_cost
        stock_and_options = targets

        def residual(greek, stock_greek=0):
            return (targets[:, 0, 0]*stock_greek + targets[:, 1:, 0] @ greek[1:, 0] - greek[0, 0]).tolist()

        pnl = cash[:, 0]+targets[:, :, 0] @ marks[:, 0]-quotes[0, 0]
        trace.append(dict(
            time=float(time), spot=float(level[0]), volatility=float(vol[0]), liability=float(quotes[0, 0]),
            option_marks=quotes[1:, 0].tolist(), positions=targets[:, :, 0].tolist(),
            cash=cash[:, 0].tolist(), pnl=pnl.tolist(),
            cumulative_cost=(spreads[:, 0]+slippage[:, 0]).tolist(),
            delta=residual(deltas, 1), gamma=residual(gammas), vega=residual(vegas),
        ))
    pnl = cash-quotes[0]
    names = ("delta", "delta_gamma", "delta_vega", "delta_gamma_vega")
    strategies = {}
    for ix, name in enumerate(names):
        strategies[name] = dict(
            **_metrics(pnl[ix], spreads[ix]+slippage[ix], financed[ix], confidence),
            mean_spread=float(np.mean(spreads[ix])), mean_slippage=float(np.mean(slippage[ix])),
            limited_rebalances=int(limited_counts[ix]),
            paired_squared_error_vs_delta=_paired_summary(pnl[ix]**2-pnl[0]**2),
        )
    zeros = np.zeros(count)
    unhedged = _metrics(premium*exp(r*liability.years)-quotes[0], zeros, zeros, confidence)
    return dict(premium=premium, paths=count, confidence=confidence, steps=steps,
                strategies=strategies, unhedged=unhedged, trace=trace)

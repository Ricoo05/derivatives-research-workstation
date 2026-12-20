from dataclasses import asdict
from functools import lru_cache

import numpy as np
from scipy.special import ndtr
from deriv_workstation import Contract,price,monte_carlo
from deriv_workstation.analytics import greeks
from deriv_workstation.backtesting import portfolio_backtest
from deriv_workstation.basket import arithmetic_basket_mc
from deriv_workstation.barrier import barrier_mc,continuous_barrier_price
from deriv_workstation.multiasset import CorrelatedGBM
from deriv_workstation.fft import bsm_fft,heston_fft,merton_fft
from deriv_workstation.merton import merton_series
from deriv_workstation.heston import surface,calibrate,heston_calls
from deriv_workstation.hedging import HedgeExecution,HedgeOption,hedge_greeks_comparison,hedge_model_comparison
from deriv_workstation.lsm import longstaff_schwartz
from deriv_workstation.lookback import continuous_lookback_price,lookback_mc
from deriv_workstation.portfolio import EquityRiskAsset,multiasset_portfolio_risk
from deriv_workstation.processes import paths
from deriv_workstation.pde import american_pde,european_pde
from deriv_workstation.risk import risk,hedge
from deriv_workstation.rqmc import SobolSettings,asian_rqmc,basket_rqmc,european_rqmc
from deriv_workstation.sabr import SABRParameters,calibrate_sabr,sabr_implied_volatility
from deriv_workstation.stress import MarketStress,scenario_matrix
from deriv_workstation.sensitivities import digital_greeks, mc_sensitivities
from deriv_workstation.ssvi import SSVISurface,calibrate_ssvi,check_static_arbitrage
from .schemas import Settings,HestonParameters

def grid(s):
    return s*np.linspace(.82,1.18,13),[.25,.5,.75,1.,1.5,2.]

@lru_cache
def snapshot():
    c=Settings(calibration_initial=HestonParameters(kappa=1.5,theta=.06,xi=.4,rho=-.4,v0=.035))
    strikes,tenors=grid(c.spot)
    observations=surface(c.spot,strikes,tenors,c.rate,c.dividend,c.heston)
    return dict(id=c.snapshot,provenance="Synthetic simulation data",currency="USD",
                settings=c.model_dump(),chain=observations)

def sabr_calibration(config):
    forward, maturity = 100., 1.
    strikes = np.linspace(70., 130., 13)
    reference = SABRParameters(2., .5, .45, -.45)
    quote_adjustments_bp = np.array([1, -2, 0, 1, -1, 1, -1, 2, 0, -2, 1, -1, 1])
    quotes = sabr_implied_volatility(forward, strikes, maturity, reference) + quote_adjustments_bp * 1e-4
    initial = SABRParameters(
        config.initial_atm_scale * forward**(1 - config.beta),
        config.beta, config.initial_nu, config.initial_rho,
    )
    fit = calibrate_sabr(forward, strikes, maturity, quotes, beta=config.beta, initial=initial)
    return dict(
        model="SABR", snapshot="SYN-SABR-01", forward=forward, maturity=maturity,
        strikes=strikes.tolist(), observed_volatilities=quotes.tolist(), initial=asdict(initial),
        **asdict(fit),
    )


def ssvi_surface(quote_set):
    k = np.linspace(-.36, .36, 13)
    tenors = np.array([.25, .5, 1., 2., 3.])
    reference = SSVISurface(tenors, [.012, .022, .042, .080, .118], .70, -.52)
    observed = reference.implied_volatility(k, tenors[:, None])
    snapshot_id = "SYN-SSVI-01"
    if quote_set == "distorted":
        snapshot_id = "SYN-SSVI-02"
        observed[1, 7] += .055
        observed[2, 7] -= .045
    fit = calibrate_ssvi(k, tenors, observed)
    observed_checks = check_static_arbitrage(k, tenors, tenors[:, None] * observed**2)
    fitted_checks = check_static_arbitrage(k, tenors, fit.surface.total_variance(k, tenors[:, None]))
    plot_tenors = np.sort(np.concatenate((tenors, (tenors[1:] + tenors[:-1]) / 2)))
    return dict(
        model="SSVI", snapshot=snapshot_id, log_moneyness=k.tolist(), tenors=tenors.tolist(),
        plot_tenors=plot_tenors.tolist(),
        plot_vol=fit.surface.implied_volatility(k, plot_tenors[:, None]).tolist(),
        observed_volatilities=observed.tolist(), observed_checks=asdict(observed_checks),
        fitted_checks=asdict(fitted_checks), **asdict(fit),
    )


def european_grid(vol, years):
    """Limit the log-price step to 0.04 over the workstation input range."""
    width = vol * np.sqrt(years)
    radius = 8 * width + .5 * width**2
    n = max(200, 2 * int(np.ceil(radius / .04)))
    return dict(n=n, steps=max(150, n//2))


def pricing(c):
    args=c.spot,c.strike,c.years,c.rate,c.dividend,c.vol,c.call
    contract=Contract(*args)
    exact=price(contract)
    # One independent observation is the mean of the +Z and -Z payoffs.
    # For an OTM option the two exercise events are disjoint.
    width = c.vol * np.sqrt(c.years)
    d2 = (np.log(c.spot/c.strike) + (c.rate-c.dividend)*c.years)/width - width/2
    hit_probability = min(1., 2 * ndtr(d2 if c.call else -d2))
    runs=[]
    for n in sorted({1024, max(1024,c.paths//16//2*2), max(1024,c.paths//4//2*2),c.paths}):
        value,se=monte_carlo(contract,n,c.seed,True,4)
        expected_hits = float(n/2 * hit_probability)
        reliable = expected_hits >= 30 and se > 0
        runs.append(dict(paths=n, value=value, se=se, expected_positive_pairs=expected_hits,
                         low=value-1.96*se if reliable else None, high=value+1.96*se if reliable else None))
    x=np.linspace(c.spot*.65,c.spot*1.35,71)
    curve=[price(Contract(s,*args[1:])) for s in x]
    mesh = european_grid(c.vol, c.years)
    result = dict(analytical=exact,pde=european_pde(*args, **mesh),pde_grid=mesh,
                  mc=runs[-1],convergence=runs,greeks=greeks(*args),
                  spots=x.tolist(),curve=curve,payoff=np.maximum((1 if c.call else -1)*(x-c.strike),0).tolist())
    if c.mc_sensitivities is not None:
        result["mc_sensitivities"] = mc_greeks(c)
    return result


def mc_greeks(c):
    m = c.mc_sensitivities
    side = "call" if c.call else "put"
    payoff = side if m.payoff == "vanilla" else f"digital_{side}"
    estimate = mc_sensitivities(c.spot, c.strike, c.years, c.rate, c.dividend, c.vol, payoff=payoff,
                                method=m.method, paths=m.paths, seed=c.seed, bump=m.bump)
    if m.payoff == "vanilla":
        exact = greeks(c.spot, c.strike, c.years, c.rate, c.dividend, c.vol, c.call)
        estimate["reference"] = dict(price=price(Contract(c.spot, c.strike, c.years, c.rate, c.dividend, c.vol, c.call)),
                                     delta=exact["delta"], gamma=exact["gamma"], vega=exact["vega"])
    else:
        estimate["reference"] = digital_greeks(c.spot, c.strike, c.years, c.rate, c.dividend, c.vol, c.call)
    return estimate

def american_pricing(c):
    args = c.spot, c.strike, c.years, c.rate, c.dividend, c.vol, c.call
    grids = [
        dict(spatial_intervals=size, time_steps=size, value=american_pde(*args, n=size, steps=size))
        for size in (400, 800)
    ]
    result = dict(
        exercise_style="american",
        method="backward_euler_policy_iteration",
        value=grids[-1]["value"],
        european_reference=price(Contract(*args)),
        intrinsic=max(0.0, (1 if c.call else -1) * (c.spot - c.strike)),
        grid_refinement=grids,
    )
    if c.american_mc is not None:
        result["lsm"] = asdict(longstaff_schwartz(*args, seed=c.seed, **c.american_mc.model_dump()))
    return result


def fft_comparison(c):
    config = c.fft
    strikes = c.strike * np.linspace(.8, 1.2, 41)
    args = c.spot, strikes, c.years, c.rate, c.dividend
    diagnostics = {}
    if config.model == "Merton":
        solver, model_args = merton_fft, (c.vol, c.jumps)
        series = merton_series(*args, *model_args, c.call)
        reference = series.prices
        diagnostics = dict(
            jump_count_range=series.jump_count_range,
            max_truncation_bound=float(np.max(series.truncation_bound)),
        )
    elif config.model == "Heston":
        solver, model_args = heston_fft, (c.heston,)
        coarse = heston_calls(*args, c.heston, order=320, cutoff=600)
        reference = heston_calls(*args, c.heston, order=448, cutoff=900)
        if np.max(np.abs(coarse-reference)) > 2e-6*c.spot:
            raise ValueError("Heston reference quadrature failed its refinement check")
        if not c.call:
            reference += strikes*np.exp(-c.rate*c.years) - c.spot*np.exp(-c.dividend*c.years)
    else:
        solver, model_args = bsm_fft, (c.vol,)
        reference = np.array([
            price(Contract(c.spot, strike, c.years, c.rate, c.dividend, c.vol, c.call)) for strike in strikes
        ])

    grids = [
        (config.points, .0625),
        (2*config.points, .0625),
        (4*config.points, .03125),
    ]
    computed = [
        solver(*args, *model_args, c.call, n=points, frequency_step=step, damping=config.damping)
        for points, step in grids
    ]
    baseline, fine, wide = computed
    return dict(
        model=config.model, strikes=strikes.tolist(), prices=baseline.tolist(), reference=reference.tolist(),
        grids=[dict(points=points, frequency_step=step) for points, step in grids],
        max_reference_difference=float(np.max(np.abs(baseline - reference))),
        max_cutoff_difference=float(np.max(np.abs(baseline - fine))),
        max_period_difference=float(np.max(np.abs(fine - wide))),
        **diagnostics,
    )

def sobol_settings(config, seed):
    return SobolSettings(**config.model_dump(), seed=seed)


def asian_pricing(c):
    schedule = np.linspace(0., c.years, c.asian.fixings+1)[1:]
    estimate = asian_rqmc(
        c.spot, c.strike, schedule, c.rate, c.dividend, c.vol, c.call,
        settings=sobol_settings(c.asian.sobol,c.seed), bridge=c.asian.bridge,
    )
    return dict(sobol=asdict(estimate), fixing_times=schedule.tolist(), bridge=c.asian.bridge)


def basket_pricing(c):
    assets = c.basket.assets
    spots = np.array([a.spot for a in assets])
    model = CorrelatedGBM(
        spots, c.rate, [a.dividend for a in assets], [a.vol for a in assets], c.basket.correlation,
    )
    weights = [a.quantity for a in assets]
    estimate = arithmetic_basket_mc(
        model, weights, c.strike, c.years, c.call, paths=c.paths, seed=c.seed,
    )
    # A separate joint realization illustrates the asset moves on the time grid.
    sample = model.paths(c.years, 64, 1, c.seed + 1)[:, 0, :]
    result = dict(
        estimate=asdict(estimate), correlation_rank=model.rank,
        times=np.linspace(0, c.years, 65).tolist(),
        spot_paths=(100*sample/spots).T.tolist(),
    )

    if c.sobol is not None:
        result["sobol"] = asdict(basket_rqmc(
            model, weights, c.strike, c.years, c.call, settings=sobol_settings(c.sobol,c.seed),
        ))
    return result


def future_monitoring_times(config, years):
    return (np.linspace(0., years, config.dates+1)[1:].tolist()
            if config.monitoring == "discrete" else None)


def lookback_pricing(c):
    config = c.lookback
    args = c.spot, c.years, c.rate, c.dividend, c.vol, c.call
    fixed = config.strike_type == "fixed"
    terms = {"strike": c.strike if fixed else None, "prior_extremum": config.prior_extremum}
    times = future_monitoring_times(config, c.years)
    continuous = continuous_lookback_price(*args, **terms)
    simulation = lookback_mc(*args, **terms, monitoring_times=times, paths=c.paths, seed=c.seed)
    return dict(
        continuous=continuous, simulation=asdict(simulation), monitoring_times=times,
        strike_type=config.strike_type, extremum="maximum" if fixed == c.call else "minimum",
        prior_extremum=config.prior_extremum if config.prior_extremum is not None else c.spot,
    )


def barrier_pricing(c):
    config = c.barrier
    args = c.spot, c.strike, c.years, c.rate, c.dividend, c.vol, config.level, c.call
    times = future_monitoring_times(config, c.years)
    continuous = continuous_barrier_price(*args, direction=config.direction)
    simulation = barrier_mc(
        *args, direction=config.direction, monitoring_times=times, paths=c.paths, seed=c.seed,
    )
    return dict(continuous=asdict(continuous), simulation=asdict(simulation), monitoring_times=times)


def execute(module,c,market_snapshot=None):
    if module == 'lookback':
        return lookback_pricing(c)
    if module == "barrier":
        return barrier_pricing(c)
    if module == "asian":
        return asian_pricing(c)
    if module == "basket":
        return basket_pricing(c)
    if module=="pricing":
        if c.exercise_style=="american":
            if c.mc_sensitivities is not None:
                raise ValueError("Monte Carlo sensitivities apply to the European contract only")
            return american_pricing(c)
        result = pricing(c)
        if c.fft is not None:
            result["fft"] = fft_comparison(c)
        if c.sobol is not None:
            result["sobol"] = asdict(european_rqmc(
                c.spot, c.strike, c.years, c.rate, c.dividend, c.vol, c.call,
                settings=sobol_settings(c.sobol,c.seed),
            ))
        return result
    strikes,tenors=grid(c.spot)
    if module=="surface":
        if c.ssvi_quotes is not None:
            return ssvi_surface(c.ssvi_quotes)
        return surface(c.spot,strikes,tenors,c.rate,c.dividend,c.heston)
    if module=="calibration":
        if c.sabr_calibration is not None:
            return sabr_calibration(c.sabr_calibration)
        data = market_snapshot if market_snapshot is not None else snapshot()
        base, chain = data["settings"], data["chain"]
        initial = (c.calibration_initial or c).heston
        options = {}
        if c.heston_calibration is not None:
            h = c.heston_calibration
            options = dict(objective=h.objective, method=h.method, starts=h.starts, seed=h.seed,
                           max_evaluations=h.max_evaluations)
            if h.holdout_every:
                shape = (len(chain["tenors"]), len(chain["strikes"]))
                mask = np.zeros(shape, bool)
                mask[:, h.holdout_every - 1::h.holdout_every] = True
                options["holdout"] = mask
        result = calibrate(base["spot"], chain["strikes"], chain["tenors"], base["rate"],
                           base["dividend"], chain["prices"], initial, **options)
        if market_snapshot is not None:
            result.update(snapshot=data["id"], provenance=data["provenance"], symbol=data["symbol"])
        return result
    if module == "risk" and c.multiasset_risk is not None:
        if c.risk_backtest is not None:
            raise ValueError("Select one risk study")
        config = c.multiasset_risk
        assets = (EquityRiskAsset("SYN-A", 100., .012, .20),
                  EquityRiskAsset("SYN-B", 88., .018, .31),
                  EquityRiskAsset("SYN-C", 124., .006, .18))
        physical = np.array([.22, .30, .17]) / np.sqrt(252)
        correlation = np.array([[1., .55, .25], [.55, 1., .35], [.25, .35, 1.]])
        tape = np.random.default_rng(438).multivariate_normal(
            np.zeros(3), correlation*physical[:, None]*physical, size=504,
        )
        result = multiasset_portfolio_risk(
            assets, c.rate, [p.model_dump() for p in config.positions], tape, days=c.days,
            confidence=c.confidence, method=config.method, decay=config.decay,
            shrinkage=config.shrinkage, seed=c.seed,
        )
        return dict(model="Multi-asset risk", snapshot="SYN-MULTI-01", **result)
    if module == "risk" and c.risk_backtest is not None:
        config = c.risk_backtest
        # Keep the return tape and its stress dates fixed across lookback and test windows.
        returns = np.random.default_rng(1806).standard_normal(756) * (c.physical_vol / np.sqrt(252))
        stress = slice(708, 726)
        returns[stress] *= 2.5
        offset = returns.size - config.window - config.observations
        opening_spot = c.spot * float(np.exp(returns[:offset].sum()))
        result = portfolio_backtest(
            opening_spot, c.rate, c.dividend, c.vol, [p.model_dump() for p in c.positions],
            returns[offset:], window=config.window, confidence=c.confidence,
            decay=config.decay, seed=c.seed,
        )
        result["day_indices"] = [day + offset for day in result["day_indices"]]
        return dict(model="VaR backtest", snapshot="SYN-EQ-BT-01", stress_start=stress.start,
                    stress_end=stress.stop, **result)
    if module == "scenario" and c.stress_matrix is not None:
        stresses = [MarketStress(row.name, row.spot_pct/100, row.vol_points/100, row.rate_bps/10000)
                    for row in c.stress_matrix]
        result = scenario_matrix(c.spot, c.rate, c.dividend, c.vol, [p.model_dump() for p in c.positions], stresses)
        return dict(model="Stress matrix", **result)
    if module in ("risk","scenario"):
        rng=np.random.default_rng(c.seed)
        # Physical log-return scenarios: zero mean log return, constant annual physical volatility.
        shocks=rng.normal(0,c.physical_vol*np.sqrt(c.days/252),4096)
        return risk(c.spot,c.rate,c.dividend,c.vol,[p.model_dump() for p in c.positions],shocks,
                    c.days,c.confidence,c.shock,c.vol_shock)
    if module=="hedging":
        if c.greek_hedge is not None:
            if c.hedge_comparison is not None:
                raise ValueError("Select one hedging study")
            config = c.greek_hedge
            liability = HedgeOption(c.strike, c.years, c.call)
            near = HedgeOption(c.strike*config.near_strike_ratio, c.years+config.near_extension)
            far = HedgeOption(c.strike*config.far_strike_ratio, c.years+config.far_extension)
            execution = HedgeExecution(config.stock_half_spread_bps, config.option_half_spread_bps,
                                       config.slippage_bps)
            study = hedge_greeks_comparison(
                c.spot, liability, near, far, c.rate, c.dividend, c.heston,
                execution=execution, steps=c.steps, count=config.paths, seed=c.seed,
                confidence=c.confidence, option_limit=config.option_limit,
            )
            return dict(model="Greek hedge comparison", hedge_options=[asdict(near), asdict(far)], **study)
        config = c.hedge_comparison
        if config is not None:
            base = config.base_intervals
            study = hedge_model_comparison(
                c.spot, c.strike, c.years, c.rate, c.dividend, c.vol, c.jumps,
                frequencies=(base, 4*base, 16*base), count=config.paths, seed=c.seed,
                cost_bps=c.costs, confidence=c.confidence, call=c.call,
            )
            return dict(model="Merton hedge comparison", **study)
        return hedge(c.spot,c.strike,c.years,c.rate,c.dividend,c.vol,c.physical_vol,c.steps,1024,c.seed,c.costs,c.call)
    if module!="workbench": raise ValueError("Unknown research module")
    scheme = c.heston_scheme if c.model == "Heston" else "exact"
    parameters = c.jumps if c.model == "Merton" else c.heston
    spot,var=paths(c.spot,c.years,c.rate,c.dividend,c.vol,c.steps,1024,c.seed,c.model,parameters,scheme=scheme)
    return dict(simulation_scheme=scheme,times=np.linspace(0,c.years,c.steps+1).tolist(),paths=spot[:,:12].T.tolist(),
                variance=var[:,:12].T.tolist(),terminal=spot[-1].tolist(),mean=spot.mean(axis=1).tolist(),
                quantiles=np.quantile(spot,[.05,.95],axis=1).tolist(),surface=surface(c.spot,strikes,tenors,c.rate,c.dividend,c.heston),
                pricing=pricing(c))

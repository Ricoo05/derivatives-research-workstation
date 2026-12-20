"""Generate clean notebook sources, or execute each in a fresh local kernel."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import nbformat as nb
from nbclient import NotebookClient

SETUP = """from pathlib import Path
import sys

root = next(path for path in [Path.cwd(), *Path.cwd().parents]
            if (path / 'pyproject.toml').is_file() and (path / 'research' / 'studies.py').is_file())
sys.path.insert(0, str(root))"""

NOTEBOOKS = [
    ("black-scholes","Black–Scholes validation","Compare discounted terminal integration with the analytical price.",
     """from scipy.integrate import quad
from scipy.stats import norm
from math import exp, log
from deriv_workstation import ENGINE, Contract, price
boundary = (log(105/100)-.03+.2**2/2)/.2
integral = quad(lambda z: exp(-.04)*max(100*exp(.03-.2**2/2+.2*z)-105,0)*norm.pdf(z), boundary, 12)[0]
value = price(Contract(100,105,1,.04,.01,.2,True))
assert abs(value-integral) < 1e-11
print(ENGINE, value, integral, abs(value-integral))"""),
    ("monte-carlo","Monte Carlo convergence","Compare empirical pricing RMSE over 24 seeded replications.",
     """from research.studies import mc_study
rows = mc_study([1024,4096,16384,65536])
for row in rows:
    if not row['antithetic']:
        print(row)
assert rows[-2]['rmse'] < rows[0]['rmse']"""),
    ("variance-reduction","Antithetic variance reduction","Hold terminal path count fixed. Standard errors use independent antithetic pairs.",
     """from research.studies import mc_study
plain, anti = mc_study([65536])
print('Variance ratio (plain / antithetic)', (plain['mean_se']/anti['mean_se'])**2)
assert anti['mean_se'] < plain['mean_se']"""),
    ("heston","Heston stochastic volatility","Inspect risk-neutral terminal moments and full-truncation variance.",
     """import numpy as np
from deriv_workstation.processes import paths
from research.studies import PARAMS, SEED
spots, variance = paths(100,1,.035,.012,.2,96,4096,SEED,"Heston",PARAMS)
target = 100*np.exp(.035-.012)
error = abs(spots[-1].mean()-target)
assert error < 5*spots[-1].std(ddof=1)/np.sqrt(spots.shape[1])
assert np.min(variance) >= 0
print('Mean spot, theoretical forward, mean terminal variance', spots[-1].mean(),target,variance[-1].mean())"""),
    ("pde","Crank–Nicolson grid refinement","Increase space and time resolution together and compare with the analytical price.",
     """from research.studies import pde_study
rows = pde_study([40,80,160,320,640])
for n,error in rows:
    print(f'{n:4} | {error:.8f}')
assert rows[-1][1] < .001"""),
    ("calibration","Heston calibration","Fit noiseless synthetic quotes from displaced initial parameters and inspect local conditioning.",
     """from backend.workflows import execute
from backend.schemas import Settings, HestonParameters
settings = Settings(calibration_initial=HestonParameters(kappa=1.5,theta=.06,xi=.4,rho=-.4,v0=.035))
fit = execute('calibration',settings)
assert fit['success'] and fit['rank']==5 and fit['evaluations']>1
print({k:fit[k] for k in ('parameters','evaluations','rmse','condition','refinement_error')})"""),
    ("volatility","Implied volatility surface","Compare smiles, term structure and sampled static-arbitrage diagnostics.",
     """from backend.workflows import snapshot
import numpy as np
chain = snapshot()['chain']
iv = np.asarray(chain['vol'])
assert np.all(iv>0)
print('At-the-money IV by tenor', list(zip(chain['tenors'],iv[:,iv.shape[1]//2])))
print('Sampled violations', chain['violations'])"""),
    ("risk-backtest","Portfolio risk backtest","Use only the preceding 250 synthetic daily returns at each forecast date. The hypothetical book is rolled to constant maturity.",
     """from research.studies import rolling_backtest
from deriv_workstation.risk import var_backtest
rows, exceptions, expected = rolling_backtest()
assert len(rows)==750 and (rows[:,2]>=rows[:,1]).all()
result = var_backtest(rows[:,0], rows[:,1], .975)
assert result['exceptions'] == exceptions
print(f'Exceptions {exceptions}/{len(rows)}, nominal expectation {expected:.2f}')
print('Consecutive transitions (rows: prior hit, columns: current hit)', result['transitions'])
for name in ('unconditional_coverage', 'independence', 'conditional_coverage'):
    print(name, result[name])"""),
    ("hedging","Dynamic delta hedging","Compare frictionless replication and 5 bps costs on identical simulated paths.",
     """from deriv_workstation.risk import hedge
settings = (100,100,1,.035,0,.2,.2,96,4096,42)
free = hedge(*settings,0)
paid = hedge(*settings,5)
assert paid['mean'] < free['mean'] and paid['trace'][-1][3]==0
for case in (free,paid):
    print({k:case[k] for k in ('mean','rms','mean_cost','loss95')})"""),
    ("exotic-monitoring","Barrier and lookback monitoring","Measure the gap between continuous and scheduled monitoring for European path-dependent options.",
     """from deriv_workstation.barrier import barrier_mc, continuous_barrier_price
from deriv_workstation.lookback import lookback_mc, continuous_lookback_price
barrier = (100, 100, .2, .1, 0, .3, 97)
barrier_ref = continuous_barrier_price(*barrier, direction='down').knock_out
barrier_mc_estimate = barrier_mc(*barrier, direction='down', paths=65536,
    monitoring_times=[.2*i/50 for i in range(1, 51)]).knock_out
lookback = (100, .5, .1, 0, .3, False)
lookback_ref = continuous_lookback_price(*lookback, prior_extremum=110)
lookback_mc_estimate = lookback_mc(*lookback, prior_extremum=110, paths=65536,
    monitoring_times=[.5*i/40 for i in range(1, 41)])
assert barrier_ref < barrier_mc_estimate.value
assert lookback_ref > lookback_mc_estimate.value
print('Barrier knock-out, continuous and discrete', barrier_ref, barrier_mc_estimate.value)
print('Floating lookback put, continuous and discrete', lookback_ref, lookback_mc_estimate.value)"""),
    ("sabr-ssvi","SABR and SSVI calibration","Compare a fixed-beta smile fit with a constrained multi-expiry surface fit.",
     """from backend.schemas import Settings, SABRCalibrationSettings
from backend.workflows import execute
sabr = execute('calibration', Settings(sabr_calibration=SABRCalibrationSettings()))
ssvi = execute('surface', Settings(ssvi_quotes='distorted'))
assert sabr['success'] and sabr['rank'] == 3
assert ssvi['observed_checks']['convexity_violations'] > 0
assert not any(ssvi['fitted_checks'].values())
print('SABR quote RMSE in volatility bp', 10000*sabr['rmse'])
print('SSVI quote RMSE in volatility bp', 10000*ssvi['rmse'])
print('Observed violations', ssvi['observed_checks'])"""),
    ("model-hedging","Hedging under jumps and time-varying volatility","Separate a pricing-model comparison from hedging sensitivities with traded options.",
     """from deriv_workstation.hedging import HedgeExecution, HedgeOption, hedge_greeks_comparison, hedge_model_comparison
from deriv_workstation.merton import MertonJumps
jump = hedge_model_comparison(100, 100, 1, .035, .012, .2, MertonJumps(.8, -.22, .28),
                              frequencies=(12, 48, 192), count=8192, cost_bps=5)
for run in jump['runs']:
    print(run['steps'], run['matched']['rms'], run['proxy']['rms'])
greeks = hedge_greeks_comparison(100, HedgeOption(100, 1), HedgeOption(99, 1.35), HedgeOption(103, 2),
    .035, .012, (2, .04, .35, -.65, .05), execution=HedgeExecution(1, 15, 2), count=4096)
assert greeks['strategies']['delta_vega']['rms'] < greeks['strategies']['delta']['rms']
assert all(not any(units) for units in greeks['trace'][-1]['positions'])
for name, row in greeks['strategies'].items():
    print(name, row['rms'], row['mean_cost'], row['loss_es'])"""),
    ("portfolio-risk","Walk-forward risk and expected-shortfall allocation","Reproduce four VaR forecasts and reconcile a correlated portfolio tail to its component positions.",
     """from backend.schemas import MultiAssetRiskSettings, RiskBacktestSettings, Settings
from backend.workflows import execute
backtest = execute('risk', Settings(risk_backtest=RiskBacktestSettings()))
assert len(backtest['losses']) == 252
for method, forecast in backtest['methods'].items():
    print(method, forecast['coverage']['exceptions'], forecast['coverage']['expected_exceptions'])
positions = [
    dict(asset=0, strike=100, years=1, quantity=10),
    dict(asset=1, strike=88, years=.75, call=False, quantity=-6),
    dict(asset=2, strike=124, years=1.5, call=False, quantity=3),
]
risk = execute('risk', Settings(multiasset_risk=MultiAssetRiskSettings(method='ewma', positions=positions)))
assert abs(sum(row['component_es'] for row in risk['assets'])-risk['es']) < 1e-10
print('Full revaluation VaR and ES', risk['var'], risk['es'])
for asset in risk['assets']:
    print(asset['name'], asset['component_es'], asset['incremental_es'])"""),
    ("scenario-attribution","Combined scenario attribution","Apply joint spot, quote volatility and rate shocks and reconcile marginal contributions.",
     """from backend.schemas import Settings, StressCase
from backend.workflows import execute
scenarios = [StressCase(name='Joint selloff', spot_pct=-12, vol_points=8, rate_bps=-75),
             StressCase(name='Rate repricing', rate_bps=125)]
report = execute('scenario', Settings(stress_matrix=scenarios))
for case in report['scenarios']:
    assert abs(sum(case['factor_contribution'])-case['pnl']) < 1e-10
    assert abs(sum(row['pnl'] for row in case['instruments'])-case['pnl']) < 1e-10
    print(case['name'], 'full P&L and Greek estimate', case['pnl'], case['approximation'])
    print('Spot, volatility and rate contribution', case['factor_contribution'])"""),
    ("heston-short-maturity","Heston short maturities","Check the adaptive composite Gauss–Legendre rule against the Black–Scholes limit and a Fourier-cosine reference at maturities from one day to one week.",
     """import numpy as np
from deriv_workstation import Contract, price
from deriv_workstation.heston import heston_calls
from tests.test_model_risk import cosine_puts
params = [2., .04, .35, -.65, .05]
strikes = np.array([96., 99., 100., 101., 104.])
for t in (1/365, 1/252, 1/52):
    calls = heston_calls(100., strikes, t, .035, .012, params)
    puts = cosine_puts(100., strikes, t, .035, .012, params, 2048)
    oracle = puts + 100*np.exp(-.012*t) - strikes*np.exp(-.035*t)
    error = np.max(np.abs(calls - oracle))
    assert error < 1e-10
    print(f'T = {t:.5f}: max difference from cosine reference {error:.2e} USD')
# With vanishing vol of vol and v0 = theta, Heston reduces to Black-Scholes with vol sqrt(theta).
limit = [5., .04, 1e-4, 0., .04]
far = np.array([5., 50., 100., 200., 2000.])
calls = heston_calls(100., far, .25, .03, .01, limit)
bsm = np.array([price(Contract(100., k, .25, .03, .01, .2, True)) for k in far])
assert np.all(np.abs(calls - bsm) <= 1e-8*np.maximum(100., far) + 1e-6)
print('Far-strike errors against the Black-Scholes limit', np.abs(calls - bsm))"""),
    ("fft-interpolation","FFT strike-interpolation guard","Show that coarse Carr–Madan grids are rejected at short maturities and how many points each maturity needs.",
     """from deriv_workstation.fft import bsm_fft
from deriv_workstation import Contract, price
strikes = [90., 100., 110.]
needed = {}
for years in (.02, .05, .1, .25, 1.):
    for points in (2048, 4096, 8192, 16384, 32768):
        try:
            values = bsm_fft(100., strikes, years, .03, .01, .2, n=points)
        except ValueError as exc:
            assert 'interpolation' in str(exc)
            continue
        needed[years] = points
        exact = [price(Contract(100., k, years, .03, .01, .2, True)) for k in strikes]
        print(f'T = {years:<5} needs {points:>6} points; max error {max(abs(a - b) for a, b in zip(values, exact)):.2e}')
        break
assert needed[.02] >= needed[1.]
unguarded = bsm_fft(100., strikes, .02, .03, .01, .2, n=2048, interpolation_tolerance=None)
print('Unguarded 2048-point prices at T = 0.02 (convergence studies only)', unguarded)"""),
    ("implied-vol-identification","Implied volatility identification","Distinguish quotes that fix a volatility from quotes at intrinsic value or within rounding of it.",
     """from deriv_workstation import Contract, price
from deriv_workstation.analytics import UnidentifiableVolatility, implied_vol
deep_put = price(Contract(100, 300, .1, 0, 0, .3, False))
print('Deep in-the-money put quote', deep_put)
try:
    implied_vol(deep_put, 100, 300, .1, 0, 0, False)
    raise AssertionError('expected the quote to be rejected')
except UnidentifiableVolatility as exc:
    assert exc.upper >= .3
    print('Rejected:', exc)
print('Legacy result with intrinsic="zero":', implied_vol(deep_put, 100, 300, .1, 0, 0, False, intrinsic='zero'))
tiny = price(Contract(100, 300, .1, 0, 0, .3, True))
for method in ('brent', 'bisection', 'newton'):
    vol = implied_vol(tiny, 100, 300, .1, 0, 0, True, method)
    assert abs(vol - .3) < 1e-9
    print(f'{method}: {tiny:.3e} USD call inverts to {vol:.12f}')"""),
    ("calibration-diagnostics","Calibration objectives and diagnostics","Compare objectives and optimizers on a noisy synthetic chain, then read standard errors, correlations, holdout error and identification flags.",
     """import numpy as np
from deriv_workstation.heston import HESTON_NAMES, calibrate, surface
strikes = 100*np.linspace(.82, 1.18, 9)
tenors = np.array([.25, .5, 1., 2.])
truth = (2., .04, .35, -.65, .05)
clean = np.array(surface(100, strikes, tenors, .03, .01, truth)['prices'])
rng = np.random.default_rng(5)
noisy = np.clip(clean + rng.normal(0, .01, clean.shape), 0, None)
holdout = np.zeros(clean.shape, bool)
holdout[:, 1::3] = True
start = (1.5, .06, .4, -.4, .035)
for options in (dict(), dict(objective='vega'), dict(objective='implied_vol'), dict(method='lm'), dict(starts=4)):
    fit = calibrate(100, strikes, tenors, .03, .01, noisy, start, holdout=holdout, **options)
    assert fit['success'], fit['message']
    print(options or 'default', 'params', np.round(fit['parameters'], 4),
          f"in-sample {fit['rmse']:.4f} out-of-sample {fit['out_of_sample_rmse']:.4f} USD, {fit['evaluations']} evaluations")
fit = calibrate(100, strikes, tenors, .03, .01, noisy, start, holdout=holdout)
for name, value, error in zip(HESTON_NAMES, fit['parameters'], fit['standard_errors']):
    print(f'{name:>6} {value:9.5f} ± {error:.5f}')
print('Largest |correlation|', max(abs(c) for i, row in enumerate(fit['correlation']) for j, c in enumerate(row) if i != j))
print('Weakly identified', fit['weakly_identified'], 'Active bounds', fit['active_bounds'], 'Feller', fit['feller'])"""),
    ("mc-greeks","Monte Carlo Greeks","Compare pathwise, likelihood-ratio and finite-difference estimators with closed form, including a digital payoff where the pathwise method fails.",
     """from deriv_workstation.analytics import greeks
from deriv_workstation.sensitivities import digital_greeks, mc_sensitivities
args = (100, 105, .8, .03, .01, .22)
exact = greeks(*args, True)
for method in ('pathwise', 'likelihood_ratio', 'finite_difference'):
    est = mc_sensitivities(*args, method=method, paths=400_000, seed=11)
    for name in ('delta', 'gamma', 'vega'):
        if est[name] is None:
            print(f'{method:>17} {name}: unavailable ({est["unavailable"][name]})')
            continue
        z = (est[name]['value'] - exact[name])/est[name]['standard_error']
        print(f'{method:>17} {name}: {est[name]["value"]:.5f} ± {est[name]["standard_error"]:.5f} (exact {exact[name]:.5f}, z = {z:+.2f})')
        if method != 'finite_difference':
            assert abs(z) < 4.5
digital = digital_greeks(*args, True)
lr = mc_sensitivities(*args, payoff='digital_call', method='likelihood_ratio', paths=600_000, seed=7)
for name in ('price', 'delta', 'vega'):
    assert abs(lr[name]['value'] - digital[name]) < 4.5*lr[name]['standard_error']
    print('digital', name, lr[name]['value'], digital[name])
print('Closed-form charm, color, zomma', exact['charm'], exact['color'], exact['zomma'])"""),
    ("market-data-parquet","Market snapshots and Parquet","Import a USD call chain, verify its content ID and round-trip it through Parquet.",
     """import csv, io
from backend.market_data import ChainImport, build_snapshot, parquet_available
from backend.workflows import snapshot
market = snapshot()
chain, settings = market['chain'], market['settings']
stream = io.StringIO()
writer = csv.writer(stream)
writer.writerow(['years', 'strike', 'call_price'])
for t, row in zip(chain['tenors'], chain['prices']):
    writer.writerows((t, k, p) for k, p in zip(chain['strikes'], row))
spec = ChainImport(symbol='DEMO', source='Synthetic notebook chain', as_of='2026-12-20T15:00:00+00:00',
                   spot=settings['spot'], rate=settings['rate'], dividend=settings['dividend'], csv=stream.getvalue())
first, again = build_snapshot(spec), build_snapshot(spec)
assert first['id'] == again['id']
print('Content ID', first['id'], 'provenance', first['provenance'])
if parquet_available():
    from backend.market_data import snapshot_from_parquet, snapshot_to_parquet
    data = snapshot_to_parquet(first)
    assert snapshot_from_parquet(data) == first
    print(f'Parquet round trip verified, {len(data)} bytes')
else:
    print('Parquet skipped: install the optional pyarrow extra')"""),
    ("benchmark-scaling","Benchmark memory and scaling","Read the measured benchmark artifact and its fitted time and memory exponents.",
     """import json
data = json.loads((root/'benchmarks'/'results.json').read_text(encoding='utf-8'))
print('Measured on', data['platform'], data['processor'], 'Python', data['python'], 'engine', data['engine'])
for row in data['rows']:
    print(f"{row['workload']:<46} {row['count']:>9,} {row['median_ms']:>10.3f} ms {row.get('peak_traced_mib', float('nan')):>7.1f} MiB")
for fit in data.get('scaling', []):
    print(f"{fit['workload']:<46} time ~ n^{fit['time_exponent']:.2f}  memory ~ n^{fit.get('memory_exponent', float('nan')):.2f}")
assert data['rows'] and all(row['median_ms'] > 0 for row in data['rows'])"""),
    ("rates-curves","Rates: curves, bonds, swaps and caps","Bootstrap a single curve, then price bonds, swaps and caps and measure key-rate risk.",
     """from deriv_workstation.rates import (Deposit, Swap, bond_price, bond_risk, bond_yield, bootstrap, cap_price,
                               key_rate_dv01, par_swap_rate, swap_value)
quotes = [Deposit(.25, .031), Deposit(.5, .033), Swap(1, .035), Swap(2, .037, 2), Swap(3, .038, 2),
          Swap(5, .039), Swap(7, .0395), Swap(10, .04)]
curve = bootstrap(quotes)
for q in quotes:
    print(f'{type(q).__name__:<7} {q.maturity:>5} quote {q.rate:.4%} zero {curve.zero(q.maturity):.4%} DF {curve.discount(q.maturity):.6f}')
    if isinstance(q, Swap):
        assert abs(par_swap_rate(curve, q.maturity, q.frequency) - q.rate) < 1e-12
price = bond_price(curve, 6, .045)
ytm = bond_yield(price, 6, .045)
risk = bond_risk(6, .045, ytm)
print(f'6y 4.5% bond: price {price:.6f}, yield {ytm:.6%}, modified duration {risk["modified_duration"]:.4f}, convexity {risk["convexity"]:.4f}')
for row in key_rate_dv01(quotes, lambda c: swap_value(c, 7, .0395, notional=1e7)):
    print('7y payer swap key-rate DV01', row['maturity'], round(row['dv01'], 2))
cap = cap_price(curve, 5, .04, .25)
floor = cap_price(curve, 5, .04, .25, floor=True)
normal = cap_price(curve, 5, .04, .009, model='normal')
print('5y 4% cap (Black 25%)', cap['value'], 'floor', floor['value'], 'cap (normal 90bp)', normal['value'])"""),
    ("fx-options","FX options and delta conventions","Price Garman–Kohlhagen options and convert between strikes and the four market delta conventions.",
     """from deriv_workstation.fx import CONVENTIONS, atm_strike, delta, fx_forward, garman_kohlhagen, strike_from_delta
spot, t, rd, rf, vol = 1.0850, .75, .042, .028, .095
forward = fx_forward(spot, t, rd, rf)
print('Forward', forward)
for convention in CONVENTIONS:
    call = strike_from_delta(.25, spot, t, rd, rf, vol, True, convention)
    put = strike_from_delta(-.25, spot, t, rd, rf, vol, False, convention)
    assert abs(delta(spot, call, t, rd, rf, vol, True, convention) - .25) < 1e-12
    print(f'{convention:<26} 25-delta call strike {call:.6f}  put strike {put:.6f}')
for pa in (False, True):
    k = atm_strike(spot, t, rd, rf, vol, premium_adjusted=pa)
    print('Delta-neutral straddle strike', 'premium-adjusted' if pa else 'unadjusted', k,
          'call premium', garman_kohlhagen(spot, k, t, rd, rf, vol, True))"""),
    ("credit-cva","Credit: CDS bootstrap and CVA","Bootstrap hazard rates from CDS spreads, then compute unilateral CVA for an FX forward from a simulated exposure profile.",
     """import numpy as np
from deriv_workstation.credit import bootstrap_hazards, cds_legs, cva
from deriv_workstation.rates import flat_curve
discount = flat_curve(.035)
quotes = [(1, .006), (3, .009), (5, .012), (7, .0135), (10, .015)]
credit = bootstrap_hazards(discount, quotes, recovery=.4)
for (maturity, spread), hazard in zip(quotes, credit.hazards):
    legs = cds_legs(discount, credit, maturity)
    assert abs(legs['par_spread'] - spread) < 1e-12
    print(f'{maturity:>3}y spread {spread:.2%} hazard {hazard:.4%} survival {credit.survival(maturity):.4f}')
# Expected positive exposure of a 5y FX forward (long foreign) under GBM, simulated at quarterly dates.
spot, strike, maturity, rd, rf, vol = 1.0, 1.05, 5., .035, .02, .1
times = np.linspace(0, maturity, 21)
z = np.random.default_rng(1).standard_normal((times.size, 100_000))
exposure = []
for t, draws in zip(times, z):
    s = spot*np.exp((rd - rf - vol*vol/2)*t + vol*np.sqrt(t)*draws)
    value = s*np.exp(-rf*(maturity - t)) - strike*np.exp(-rd*(maturity - t))
    exposure.append(np.maximum(value, 0).mean())
result = cva(discount, credit, times, np.array(exposure)*1e7, recovery=.4)
print(f'CVA on 10m notional: {result["cva"]:,.2f}')
assert result['cva'] > 0"""),
    ("conventions-multicurve","Calendars and multi-curve construction","Build an OIS discount curve and a 3M projection curve with business-day calendars, then measure the term basis and the effect of the discounting choice.",
     """from datetime import date
from deriv_workstation.conventions import Calendar, schedule, year_fraction
from deriv_workstation.multicurve import (Conventions, DepositQuote, FRAQuote, OISQuote, SwapQuote, basis, bootstrap_ois,
                                   bootstrap_projection, fra_dates, ois_par_rate, swap_par_rate)
calendar = Calendar('us_settlement', 'target')
dates = schedule(date(2026, 1, 15), date(2028, 6, 30), 6, calendar)
print('Joint-calendar schedule', [d.isoformat() for d in dates])
print('ACT/360 accruals', [round(year_fraction(a, b, 'act360'), 6) for a, b in zip(dates[:-1], dates[1:])])
reference = date(2026, 3, 16)
conv = Conventions(calendar=('us_settlement',))
ois = [OISQuote(m, r) for m, r in [(1, .043), (3, .0428), (6, .042), (12, .0405), (24, .0385), (60, .0375), (120, .0385)]]
discount = bootstrap_ois(reference, ois, conv)
projection = bootstrap_projection(discount, DepositQuote(.0455), [FRAQuote(3, .0448), FRAQuote(6, .044)],
                                  [SwapQuote(y, r) for y, r in [(2, .0405), (5, .0396), (10, .0406)]], conv)
assert all(abs(ois_par_rate(discount, q.months, conv) - q.rate) < 1e-13 for q in ois)
for months in (3, 6):
    start, end = fra_dates(reference, months, conv)
    print(f'{months}x{months + 3} basis {1e4*basis(discount, projection, start, end, conv):.2f} bp')
print('10y par rate: dual curve', swap_par_rate(discount, projection, 10, conv),
      'single curve', swap_par_rate(projection, projection, 10, conv))
try:
    import QuantLib as ql
except ImportError:
    print('QuantLib comparison skipped: QuantLib not installed')
else:
    print('QuantLib', ql.__version__, 'is available; tests/test_multicurve.py compares both curves to 2e-12')"""),
    ("fx-smile","FX vanna-volga smile","Build a smile from ATM, 25-delta risk reversal and broker butterfly quotes, and compare with the first-order approximation.",
     """import numpy as np
from deriv_workstation.fx_smile import FXSmile
smile = FXSmile(1.085, .75, .042, .028, .095, -.012, .0035, 'premium_adjusted_spot', 'market')
print('Smile strangle implied by the broker strangle', smile.smile_butterfly)
for row in smile.strikes_and_vols():
    assert abs(smile.vol(row['strike']) - row['vol']) < 1e-12
    print(row)
lo, hi = smile.pillars[0][0], smile.pillars[2][0]
for k in np.linspace(lo*.95, hi*1.05, 9):
    print(f'K {k:.4f}  vanna-volga {smile.vol(k):.5f}  first order {smile.first_order_vol(k):.5f}')"""),
    ("exposure-wrong-way","Exposure profiles and wrong-way CVA","Simulate Hull-White swap and FX forward exposure, check them against closed forms and measure wrong-way risk.",
     """import numpy as np
from deriv_workstation.credit import HazardCurve
from deriv_workstation.exposure import (HullWhite, cva_wrong_way, fx_forward_discounted_ee, fx_forward_values,
                                 jamshidian_payer_swaption, payer_swap_values, profile)
from deriv_workstation.rates import Deposit, Swap, bootstrap
curve = bootstrap([Deposit(.5, .033), Swap(1, .035), Swap(2, .037), Swap(5, .039), Swap(10, .04)])
model = HullWhite(curve, .05, .01)
times = np.round(np.arange(0, 5.0001, .25), 10)
x, discount, driver = model.simulate(times, 100_000, seed=7)
swap = payer_swap_values(model, times, x, 5, .039, 1, 1e6)
for t in (1, 2, 3, 4):
    i = int(t/.25)
    mc = discount[i]*np.maximum(swap[i], 0)
    exact = jamshidian_payer_swaption(model, t, 5, .039, 1, 1e6)
    assert abs(mc.mean() - exact) < 5*mc.std()/np.sqrt(mc.size)
    print(f'Swap discounted EE at {t}y: {mc.mean():,.0f} (Jamshidian {exact:,.0f})')
stats = profile(times, swap, discount)
print('Swap EPE', round(stats['epe']), 'peak PFE', round(max(stats['pfe'])))
values, fx_discount, fx_driver = fx_forward_values(1., 1.05, 5, .035, .02, .1, times, 100_000, seed=4, notional=1e6)
print('FX discounted EE at 2y', (fx_discount[8]*np.maximum(values[8], 0)).mean(),
      'closed form', fx_forward_discounted_ee(1., 1.05, 5, .035, .02, .1, 2., 1e6))
credit = HazardCurve((5.,), (.03,))
for rho in (-.5, 0., .5):
    result = cva_wrong_way(times, values, fx_discount, fx_driver, credit, .4, rho)
    print(f"rho {rho:+.1f}: CVA {result['cva']:,.0f} ± {result['standard_error']:,.0f} (independent {result['independent_cva']:,.0f})")"""),
    ("native-kernels","Native Heston and Asian kernels","Compare the C++ QE-M and control-variate Asian kernels with the Python references when the native engine is loaded.",
     """from deriv_workstation.native_kernels import AVAILABLE
from deriv_workstation.heston import heston_calls
if not AVAILABLE:
    print('Native kernels need DERIVWS_ENGINE=native with the compiled extension; skipped on this host.')
else:
    from deriv_workstation.native_kernels import asian_monte_carlo, geometric_asian, heston_monte_carlo
    params = (2., .04, .35, -.65, .05)
    value, error = heston_monte_carlo(100., 100., 1., .03, .01, True, params, steps=64, paths=400_000, seed=5, workers=4)
    reference = heston_calls(100., [100.], 1., .03, .01, params)[0]
    assert abs(value - reference) < 5*error + .01
    print('Heston QE-M', value, '±', error, 'Fourier', reference)
    plain = asian_monte_carlo(100., 100., 1., .05, .01, .25, True, fixings=12, paths=200_000, control_variate=False)
    controlled = asian_monte_carlo(100., 100., 1., .05, .01, .25, True, fixings=12, paths=200_000)
    print('Asian plain', plain, 'controlled', controlled, 'variance ratio', (plain[1]/controlled[1])**2)
    print('Geometric closed form', geometric_asian(100., 100., 1., .05, .01, .25, True, 12))"""),
    ("treasury-real-data","Real Treasury curves (2025)","Validate the rates code on real public data: 249 daily US Treasury par curves and the Federal Reserve's fitted zero curves for 2025. See research/data/SOURCES.md for provenance.",
     """from research.treasury_study import run
study = run()
print(f"{study['days']} trading days, {study['first']} to {study['last']} (real data, not synthetic)")
print('Svensson zero vs published SVENY, max |diff| in pct points:', study['svensson_zero_max_error_pct'])
print('Our semiannual par conversion vs published SVENPY, max |diff|:', study['par_conversion_max_error_pct'])
print('Treasury bootstrap repricing, max |error|:', study['bootstrap_repricing_max_error'])
assert study['svensson_zero_max_error_pct'] <= 5e-5 + 1e-9 and study['par_conversion_max_error_pct'] <= 5e-5 + 1e-9
print('Bootstrapped Treasury zero minus Fed fitted zero (bp), with the two sources' + chr(39) + ' own par gap:')
for years, stats in study['zero_vs_gsw'].items():
    par = study['treasury_par_vs_gsw_par'].get(years)
    print(f"{years:>2}y  mean {stats['mean_bp']:6.2f}  median|.| {stats['median_abs_bp']:5.2f}  p95|.| {stats['p95_abs_bp']:5.2f}"
          + (f"   par gap mean {par['mean_bp']:6.2f}" if par else ''))"""),
    ("native-performance","Native and portable performance","Time identical estimator definitions on the available engines. Random streams differ across implementations.",
     """from statistics import median
from time import perf_counter
from deriv_workstation import ENGINE, Contract, monte_carlo
from deriv_workstation import reference
def timed(fn, contract, workers):
    fn(contract,100000,42,True,workers)
    samples = []
    for _ in range(5):
        start = perf_counter()
        fn(contract,100000,42,True,workers)
        samples.append(1000*(perf_counter()-start))
    return round(median(samples),3)
args = (100,100,1,.05,0,.2,True)
print('NumPy reference median ms', timed(reference.monte_carlo,reference.Contract(*args),1))
if ENGINE == 'C++20':
    for workers in (1,4):
        print(f'C++20 with {workers} workers, median ms',timed(monte_carlo,Contract(*args),workers))
else:
    print('Native comparison pending. Re-run with DERIVWS_ENGINE=native on a compatible host.')"""),
]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    dest=root/"research"/"notebooks"
    dest.mkdir(parents=True,exist_ok=True)
    if not args.execute:
        for slug,title,description,code in NOTEBOOKS:
            markdown=nb.v4.new_markdown_cell(f"# {title}\n\n{description}",id="method")
            executable=nb.v4.new_code_cell(code,id="experiment")
            setup=nb.v4.new_code_cell(SETUP,id="setup")
            book=nb.v4.new_notebook(cells=[markdown,setup,executable],
                metadata={"kernelspec":{"name":"python3","language":"python","display_name":"Python 3"}})
            nb.write(book,dest/f"{slug}.ipynb")
        return
    with tempfile.TemporaryDirectory(prefix="derivws-notebooks-") as tmp:
        from jupyter_client.kernelspec import KernelSpecManager
        from jupyter_client import AsyncKernelManager
        spec=Path(tmp)/"derivws"
        spec.mkdir()
        (spec/"kernel.json").write_text(json.dumps(dict(argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],
                                                      display_name="Workstation research",language="python")),encoding="utf8")
        manager=KernelSpecManager(kernel_dirs=[tmp])
        for path in sorted(dest.glob("*.ipynb")):
            book=nb.read(path,as_version=4)
            kernel=AsyncKernelManager(kernel_name="derivws",kernel_spec_manager=manager)
            NotebookClient(book,km=kernel,timeout=90,
                           resources={"metadata":{"path":str(dest)}}).execute(cleanup_kc=True)
            print(f"PASS {path.name}")
if __name__=="__main__":
    main()

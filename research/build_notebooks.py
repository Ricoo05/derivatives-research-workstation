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
from finos_core import ENGINE, Contract, price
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
from finos_core.processes import paths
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
from finos_core.risk import var_backtest
rows, exceptions, expected = rolling_backtest()
assert len(rows)==750 and (rows[:,2]>=rows[:,1]).all()
result = var_backtest(rows[:,0], rows[:,1], .975)
assert result['exceptions'] == exceptions
print(f'Exceptions {exceptions}/{len(rows)}, nominal expectation {expected:.2f}')
print('Consecutive transitions (rows: prior hit, columns: current hit)', result['transitions'])
for name in ('unconditional_coverage', 'independence', 'conditional_coverage'):
    print(name, result[name])"""),
    ("hedging","Dynamic delta hedging","Compare frictionless replication and 5 bps costs on identical simulated paths.",
     """from finos_core.risk import hedge
settings = (100,100,1,.035,0,.2,.2,96,4096,42)
free = hedge(*settings,0)
paid = hedge(*settings,5)
assert paid['mean'] < free['mean'] and paid['trace'][-1][3]==0
for case in (free,paid):
    print({k:case[k] for k in ('mean','rms','mean_cost','loss95')})"""),
    ("exotic-monitoring","Barrier and lookback monitoring","Measure the gap between continuous and scheduled monitoring for European path-dependent options.",
     """from finos_core.barrier import barrier_mc, continuous_barrier_price
from finos_core.lookback import lookback_mc, continuous_lookback_price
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
     """from finos_core.hedging import HedgeExecution, HedgeOption, hedge_greeks_comparison, hedge_model_comparison
from finos_core.merton import MertonJumps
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
    ("native-performance","Native and portable performance","Time identical estimator definitions on the available engines. Random streams differ across implementations.",
     """from statistics import median
from time import perf_counter
from finos_core import ENGINE, Contract, monte_carlo
from finos_core import reference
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
    print('Native comparison pending. Re-run with FINOS_ENGINE=native on a compatible host.')"""),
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
    with tempfile.TemporaryDirectory(prefix="finos-notebooks-") as tmp:
        from jupyter_client.kernelspec import KernelSpecManager
        from jupyter_client import AsyncKernelManager
        spec=Path(tmp)/"finos"
        spec.mkdir()
        (spec/"kernel.json").write_text(json.dumps(dict(argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],
                                                      display_name="FINOS research",language="python")),encoding="utf8")
        manager=KernelSpecManager(kernel_dirs=[tmp])
        for path in sorted(dest.glob("*.ipynb")):
            book=nb.read(path,as_version=4)
            kernel=AsyncKernelManager(kernel_name="finos",kernel_spec_manager=manager)
            NotebookClient(book,km=kernel,timeout=90,
                           resources={"metadata":{"path":str(dest)}}).execute(cleanup_kc=True)
            print(f"PASS {path.name}")
if __name__=="__main__":
    main()

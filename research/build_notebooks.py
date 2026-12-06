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

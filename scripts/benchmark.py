"""Measure pricing and research workloads with repeatable inputs."""
import argparse
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter

import numpy as np
from finos_core import ENGINE, Contract, monte_carlo, price, reference
from finos_core.heston import calibrate, surface
from finos_core.pde import european_pde
from finos_core.risk import book
from backend.workflows import snapshot


def measure(workload, count, fn, *, engine=ENGINE, workers=1):
    fn()
    samples = []
    for _ in range(5):
        start = perf_counter()
        result = fn()
        samples.append(1000 * (perf_counter() - start))
    return {
        "workload": workload,
        "count": count,
        "engine": engine,
        "workers": workers,
        "median_ms": median(samples),
        "samples_ms": samples,
    }, result


def collect():
    rows = []
    args = (100, 100, 1, .05, 0, .2, True)
    contract = Contract(*args)
    analytical = price(contract)
    estimators = [(ENGINE, monte_carlo, contract, 1)]
    if ENGINE == "C++20":
        estimators += [
            (ENGINE, monte_carlo, contract, 4),
            ("NumPy reference", reference.monte_carlo, reference.Contract(*args), 1),
        ]

    for count in (10000, 100000, 1000000):
        for engine, estimator, option, workers in estimators:
            row, (estimate, error) = measure(
                "Antithetic GBM", count, lambda: estimator(option, count, 42, True, workers),
                engine=engine, workers=workers,
            )
            row.update(
                value=estimate,
                standard_error=error,
                absolute_error=abs(estimate - analytical),
                paths_per_second=1000 * count / row["median_ms"],
            )
            rows.append(row)

    for count in (100, 1000, 10000):
        positions = [
            dict(strike=85 + i % 31, years=.25 + (i % 8) / 4, call=i % 2 == 0, quantity=(-1)**(i // 2))
            for i in range(count)
        ]
        row, _ = measure("Portfolio marks and Greeks", count, lambda: book(100, .035, .012, .2, positions))
        rows.append(row)

    for count in (80, 160, 320):
        row, value = measure(
            "Crank–Nicolson", count, lambda: european_pde(*args, n=count, steps=count),
            engine="Python / SciPy",
        )
        rows.append({**row, "absolute_error": abs(value - analytical)})

    chain = snapshot()["chain"]
    grid = (100, np.array(chain["strikes"]), chain["tenors"], .035, .012)
    quotes = len(chain["strikes"]) * len(chain["tenors"])
    row, _ = measure("Heston surface", quotes, lambda: surface(*grid, (2, .04, .35, -.65, .05)),
                     engine="Python / SciPy")
    rows.append(row)
    row, fit = measure(
        "Heston calibration", quotes,
        lambda: calibrate(*grid, chain["prices"], (1.5, .06, .4, -.4, .035)),
        engine="Python / SciPy",
    )
    rows.append({**row, "price_rmse": fit["rmse"], "converged": fit["success"]})
    thread_variables = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                        "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    return {
        "engine": ENGINE,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "logical_cpus": os.cpu_count(),
        "numpy": np.__version__,
        "thread_environment": {name: os.environ[name] for name in thread_variables if name in os.environ},
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results.json"),
                        help="JSON output path. The default updates the workstation's benchmark data.")
    args = parser.parse_args()
    results = collect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for row in results["rows"]:
        print(f'{row["workload"]} | {row["engine"]} | {row["count"]:,} | '
              f'{row["workers"]} worker setting | {row["median_ms"]:.3f} ms')


if __name__ == "__main__":
    main()

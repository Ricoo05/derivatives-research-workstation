"""Measure pricing and research workloads with repeatable inputs."""
import argparse
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter
import tracemalloc

import numpy as np
from deriv_workstation import ENGINE, Contract, monte_carlo, price, reference
from deriv_workstation.heston import calibrate, surface
from deriv_workstation.pde import european_pde
from deriv_workstation.risk import book
from deriv_workstation.sensitivities import mc_sensitivities
from backend.workflows import snapshot


def peak_memory(fn):
    """Peak bytes traced during one call, after a warm-up call.

    tracemalloc sees Python and NumPy allocations. Memory allocated inside the
    C++ engine is outside its view, so native rows report a lower bound.
    """
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        fn()
        return tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()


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
        "peak_traced_mib": peak_memory(fn) / 2**20,
        "memory_scope": "Python and NumPy allocations only" if engine == "C++20" else "Python and NumPy allocations",
    }, result


def scaling(rows):
    """Least-squares exponent b in time ~ count**b and memory ~ count**b for each series."""
    series = {}
    for row in rows:
        series.setdefault((row["workload"], row["engine"], row["workers"]), []).append(row)
    fits = []
    for (workload, engine, workers), group in series.items():
        if len({r["count"] for r in group}) < 3:
            continue
        x = np.log([r["count"] for r in group])
        fit = dict(workload=workload, engine=engine, workers=workers,
                   counts=[r["count"] for r in group],
                   time_exponent=float(np.polyfit(x, np.log([r["median_ms"] for r in group]), 1)[0]))
        memory = [r["peak_traced_mib"] for r in group]
        if min(memory) > 0:
            fit["memory_exponent"] = float(np.polyfit(x, np.log(memory), 1)[0])
        fits.append(fit)
    return fits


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
    for count in (50_000, 200_000, 800_000):
        for method in ("pathwise", "likelihood_ratio"):
            row, est = measure(f"Monte Carlo Greeks ({method})", count,
                               lambda: mc_sensitivities(*args[:6], method=method, paths=count, seed=42),
                               engine="NumPy")
            rows.append({**row, "delta_standard_error": est["delta"]["standard_error"]})
    row, fit = measure(
        "Heston calibration, vega objective, 4 starts", quotes,
        lambda: calibrate(*grid, chain["prices"], (1.5, .06, .4, -.4, .035), objective="vega", starts=4),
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
        "scaling": scaling(rows),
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
              f'{row["workers"]} worker setting | {row["median_ms"]:.3f} ms | {row["peak_traced_mib"]:.1f} MiB')
    for fit in results["scaling"]:
        print(f'{fit["workload"]} | {fit["engine"]} | time ~ n^{fit["time_exponent"]:.2f}'
              + (f' | memory ~ n^{fit["memory_exponent"]:.2f}' if "memory_exponent" in fit else ''))


if __name__ == "__main__":
    main()

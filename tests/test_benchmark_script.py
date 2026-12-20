"""Benchmark memory and scaling summaries."""
import numpy as np

from scripts.benchmark import peak_memory, scaling


def test_peak_memory_sees_numpy_allocations():
    assert peak_memory(lambda: np.ones(2**20)) >= 8*2**20
    assert peak_memory(lambda: None) < 2**16


def test_scaling_recovers_power_laws():
    rows = [dict(workload="w", engine="e", workers=1, count=n, median_ms=3e-3*n**1.5, peak_traced_mib=.1*n)
            for n in (10, 100, 1000)]
    rows.append(dict(workload="single", engine="e", workers=1, count=5, median_ms=1., peak_traced_mib=0.))
    (fit,) = scaling(rows)
    assert abs(fit["time_exponent"] - 1.5) < 1e-9 and abs(fit["memory_exponent"] - 1) < 1e-9

"""Rates code against real 2025 US Treasury and Federal Reserve (GSW) curves stored in research/data."""
import hashlib

import pytest

from research.treasury_study import DATA, load_gsw, load_treasury, run

ROUNDING = 5e-5   # half a unit in the 4th decimal of the published percentages


def sha256(name):
    return hashlib.sha256((DATA / name).read_bytes()).hexdigest()


def test_stored_files_match_recorded_checksums():
    sources = (DATA / "SOURCES.md").read_text(encoding="utf-8")
    for name in ("treasury-par-2025.csv", "gsw-2025.csv"):
        assert sha256(name) in sources, name


@pytest.fixture(scope="module")
def study():
    return run()


def test_coverage(study):
    assert len(load_treasury()) == 249 and len(load_gsw()) == 249
    assert study["days"] == 249 and study["first"] == "2025-01-02" and study["last"] == "2025-12-31"


def test_exact_checks_against_published_federal_reserve_values(study):
    assert study["svensson_zero_max_error_pct"] <= ROUNDING + 1e-9
    assert study["par_conversion_max_error_pct"] <= ROUNDING + 1e-9


def test_treasury_bootstrap_reprices_every_quote(study):
    assert study["bootstrap_repricing_max_error"] < 1e-12


def test_bootstrapped_zeros_are_close_to_fitted_zeros(study):
    # Different securities and fitting methods: bounds recorded from the 2025 data, not identities.
    for years, stats in study["zero_vs_gsw"].items():
        assert stats["median_abs_bp"] < 10, (years, stats)
        assert stats["max_abs_bp"] < 25, (years, stats)
    # The zero gap tracks the gap between the two sources' own par yields.
    for years in (5, 10, 20):
        zero, par = study["zero_vs_gsw"][years], study["treasury_par_vs_gsw_par"][years]
        assert abs(zero["mean_bp"] - par["mean_bp"]) < 1.5, years

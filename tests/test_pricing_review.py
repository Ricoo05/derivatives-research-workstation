"""Regression cases from the release review, using independent numerical targets."""
from math import erf, exp, log, sqrt

import pytest
from scipy.integrate import quad
from scipy.stats import norm

from backend.app import run
from backend.schemas import Run
from deriv_workstation.pde import american_pde, european_pde


@pytest.mark.parametrize("call", [True, False])
def test_thin_diffusion_near_expiry(call):
    # At zero carry, the convex payoff is a submartingale. Waiting is optimal.
    exact = 100 * erf(.01 * sqrt(.02/8))
    inputs = 100, 100, .02, 0, 0, .01, call
    assert european_pde(*inputs) == pytest.approx(exact, abs=5e-7)
    coarse = american_pde(*inputs)
    fine = american_pde(*inputs, n=800, steps=800)
    assert abs(fine-exact) < abs(coarse-exact) < 3e-5


def test_drift_dominated_grid_refinement():
    # The thinner domain resolves this contract at the standard 400 intervals.
    inputs = (100, 100, 1, .1, 0, .01)
    target = 100*(1-exp(-.1))  # ten sigma ITM, time value below 1e-20
    assert american_pde(*inputs, n=400) == pytest.approx(target, abs=.0012)
    assert european_pde(*inputs) == pytest.approx(target, abs=1e-12)


@pytest.mark.parametrize("method", ["explicit", "implicit", "cn"])
@pytest.mark.parametrize("strike,years,rate,dividend,vol", [
    (96., .25, -.04, .06, .08), (104., 1., .03, .01, .25), (100., .5, .01, .01, .01),
])
def test_forward_grid_against_discounted_payoff(strike, years, rate, dividend, vol, method):
    args = 100., strike, years, rate, dividend, vol
    width = vol*sqrt(years)
    drift = (rate-dividend)*years - width**2/2
    boundary = (log(strike/100)-drift)/width

    def integrand(z):
        return exp(-rate*years)*(100*exp(drift+width*z)-strike)*norm.pdf(z)

    reference, error = quad(integrand, boundary, 12, epsabs=1e-12, epsrel=1e-12)
    assert error < 1e-10
    values = [european_pde(*args, call, n=320, steps=512, method=method) for call in (True, False)]
    assert values[0] == pytest.approx(reference, abs=.003 if method != "cn" else .0003)
    assert values[0]-values[1] == pytest.approx(100*exp(-dividend*years)-strike*exp(-rate*years), abs=2e-13)


def test_far_itm_lower_bound_and_method_validation():
    args = 10000, 1, 5, .25, 0, 1
    assert european_pde(*args) >= 10000-exp(-1.25)
    with pytest.raises(ValueError, match="method"):
        european_pde(*args, method="bogus")


@pytest.mark.parametrize("strike,call", [(500, True), (20, False)])
def test_no_spurious_precision_for_rare_payoffs(strike, call):
    result = run(Run(module="pricing", settings={"strike":strike, "call":call}))["result"]
    assert result["analytical"] > 0
    assert all(row["low"] is row["high"] is None for row in result["convergence"])


def test_sparse_pair_screen_is_per_sample_size():
    result = run(Run(module="pricing", settings={"strike":180}))["result"]
    first, last = result["convergence"][0], result["mc"]
    assert first["expected_positive_pairs"] < 30 < last["expected_positive_pairs"]
    assert first["low"] is first["high"] is None
    assert last["low"] < last["value"] < last["high"]


def test_workstation_resolves_wide_diffusion_without_using_price_as_input():
    result = run(Run(module="pricing", settings={
        "strike":150, "years":5, "rate":0, "dividend":0, "vol":1, "paths":1024,
    }))["result"]
    assert result["pde_grid"] == {"n":1020, "steps":510}
    assert abs(result["pde"]-68.01802950427025) < .005
    assert result["pde"] != result["analytical"]

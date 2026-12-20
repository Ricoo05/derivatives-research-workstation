"""Scramble-level inference, independent prices and Brownian bridge checks."""
from math import exp, log, sqrt

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr, ndtri
from scipy.stats import qmc, t as student_t

from deriv_workstation import Contract, price
from deriv_workstation.multiasset import CorrelatedGBM
from deriv_workstation.rqmc import (
    SobolSettings, _bridge_schedule, _bridge_values, _sobol_estimate,
    asian_rqmc, basket_rqmc, european_rqmc,
)
from test_basket import MATURITY, STRIKE, WEIGHTS, conditional_basket_price, model


@pytest.mark.parametrize("call", [True, False])
def test_european_against_analytical_price(call):
    args = 100., 104., 1.3, .04, .01, .29, call
    estimate = european_rqmc(*args)
    assert estimate == european_rqmc(*args)
    assert len(set(estimate.replicate_values)) == 16
    assert estimate.valuation_paths == 16*4096
    assert abs(estimate.value-price(Contract(*args))) < 5*estimate.standard_error
    error = np.std(estimate.replicate_values, ddof=1)/sqrt(16)
    assert estimate.standard_error == pytest.approx(error)
    radius = student_t.ppf(.975, df=15)*error
    assert estimate.confidence_interval == pytest.approx((estimate.value-radius, estimate.value+radius))


@pytest.mark.parametrize("rho", [-.65, .55, 1.])
@pytest.mark.parametrize("call", [True, False])
def test_sobol_basket_against_conditional_quadrature(rho, call):
    estimate = basket_rqmc(model(rho), WEIGHTS, STRIKE, MATURITY, call)
    target = conditional_basket_price(rho, call)
    assert abs(estimate.value-target) < 5*estimate.standard_error
    assert estimate.standard_error < .01


def test_sobol_matches_full_prefix_across_batches():
    settings = SobolSettings(points_per_scramble=32768, scrambles=8, seed=73)
    dimensions = 10

    def payoff(z):
        return (z*z).sum(axis=1)

    split = _sobol_estimate(dimensions, payoff, settings)
    seeds = np.random.SeedSequence(settings.seed).spawn(settings.scrambles)
    direct = []
    for seed in seeds:
        u = qmc.Sobol(dimensions, bits=52, rng=np.random.default_rng(seed)).random_base2(15)
        direct.append(payoff(ndtri(u + 2.**-53)).mean())
    np.testing.assert_allclose(split.replicate_values, direct, atol=3e-14, rtol=0)


def two_fixing_asian(call):
    """Independent integration over the first stock fixing."""
    first, maturity = .27, 1.
    r, q, v = .05, .01, .2
    width = v*sqrt(maturity-first)

    def integrand(z):
        spot = 100*exp((r-q-.5*v*v)*first + v*sqrt(first)*z)
        strike = 100 - spot/2
        forward = spot/2*exp((r-q)*(maturity-first))
        if strike <= 0:
            payoff = forward-strike if call else 0.
        else:
            d1 = log(forward/strike)/width + width/2
            d2 = d1-width
            payoff = (forward*ndtr(d1) - strike*ndtr(d2) if call
                      else strike*ndtr(-d2) - forward*ndtr(-d1))
        return payoff*exp(-z*z/2)/sqrt(2*np.pi)

    value, error = quad(integrand, -12., 12., epsabs=1e-10, epsrel=1e-10)
    assert error < 1e-8
    return exp(-r*maturity)*value


@pytest.mark.parametrize("call", [True, False])
@pytest.mark.parametrize("bridge", [True, False])
def test_two_fixing_asian_against_quadrature(call, bridge):
    estimate = asian_rqmc(100, 100, [.27, 1.], .05, .01, .2, call, bridge=bridge)
    assert abs(estimate.value-two_fixing_asian(call)) < 5*estimate.standard_error
    assert estimate.standard_error < .01


def test_bridge_covariance_on_irregular_dates():
    times = np.array([.02, .08, .20, .71, .75, 1.])
    plan = _bridge_schedule(times)
    loading = _bridge_values(np.eye(times.size), times[-1], plan)
    np.testing.assert_allclose(loading.T @ loading, np.minimum.outer(times, times), rtol=0, atol=5e-16)


def test_exact_cases_and_missing_sparse_interval():
    settings = SobolSettings(64, 8, confidence_level=.9)
    exact = european_rqmc(100, 95, 0., .05, .01, .2, settings=settings)
    assert exact.value == 5. and exact.valuation_paths == 0
    assert exact.confidence_interval == (5., 5.) and exact.confidence_level == .9
    rare = european_rqmc(100, 1000, .01, .05, .01, .2, settings=settings)
    assert rare.value == 0 and rare.confidence_interval is None
    assert asian_rqmc(100, 98, [1.], .05, .01, .2, settings=settings) == european_rqmc(
        100, 98, 1., .05, .01, .2, settings=settings,
    )
    asia_exact = asian_rqmc(100, 100, [.5, 1.], .05, .01, 0., settings=settings)
    assert asia_exact.value == pytest.approx(exp(-.05)*(50*(exp(.02)+exp(.04))-100))
    basket_exact = basket_rqmc(CorrelatedGBM([90, 110], 0, [0, 0], [0, 0], np.eye(2)),
                               [.5, .5], 95, 1., settings=settings)
    assert basket_exact.value == pytest.approx(5.) and basket_exact.valuation_paths == 0


@pytest.mark.parametrize("overrides", [{"points_per_scramble":1000}, {"scrambles":7}, {"seed":-1},
                                        {"scrambles":64,"points_per_scramble":2**20}, {"confidence_level":1.0}])
def test_rejects_invalid_sampling_parameters(overrides):
    with pytest.raises(ValueError):
        SobolSettings(**overrides)


@pytest.mark.parametrize("schedule", [[], [0., 1.], [.7, .6], [1., 1.], [np.nan]])
def test_rejects_invalid_fixing_schedule(schedule):
    with pytest.raises(ValueError, match="Fixing times"):
        asian_rqmc(100, 98, schedule, .05, .01, .2)

"""Independent analytical and quadrature benchmarks for basket simulation."""
from math import exp, sqrt

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from deriv_workstation import Contract, price
from deriv_workstation.basket import arithmetic_basket_mc, geometric_basket_price
from deriv_workstation.multiasset import CorrelatedGBM, correlation_factor


SPOTS = [95., 110.]
DIVIDENDS = [.01, .025]
VOLS = [.22, .34]
WEIGHTS = [.45, .55]
RATE, MATURITY, STRIKE = .04, 1.25, 102.


def model(rho):
    return CorrelatedGBM(SPOTS, RATE, DIVIDENDS, VOLS, [[1, rho], [rho, 1]])


def conditional_basket_price(rho, call):
    """Condition on the first normal and integrate the remaining lognormal payoff."""
    w1, w2 = WEIGHTS
    s1, s2 = SPOTS
    v1, v2 = VOLS
    q1, q2 = DIVIDENDS
    t, r = MATURITY, RATE
    remaining_width = v2*sqrt((1-rho*rho)*t)

    def integrand(z):
        a = w1*s1*exp((r-q1-v1*v1/2)*t + v1*sqrt(t)*z)
        b = w2*s2*exp((r-q2-v2*v2*rho*rho/2)*t + v2*sqrt(t)*rho*z)
        residual_strike = STRIKE - a
        if residual_strike <= 0:
            conditional = b - residual_strike if call else 0.
        elif remaining_width == 0:
            conditional = max((1 if call else -1)*(b-residual_strike), 0.)
        else:
            d1 = np.log(b/residual_strike)/remaining_width + remaining_width/2
            d2 = d1 - remaining_width
            conditional = (b*ndtr(d1) - residual_strike*ndtr(d2) if call
                           else residual_strike*ndtr(-d2) - b*ndtr(-d1))
        return conditional*exp(-z*z/2)/sqrt(2*np.pi)

    result, error = quad(integrand, -12., 12., epsabs=1e-10, epsrel=1e-10, limit=300)
    assert error < 2e-8
    return result*exp(-r*t)


@pytest.mark.parametrize("rho", [-.65, 0., .55])
@pytest.mark.parametrize("call", [True, False])
def test_arithmetic_against_quadrature(rho, call):
    reference = conditional_basket_price(rho, call)
    result = arithmetic_basket_mc(model(rho), WEIGHTS, STRIKE, MATURITY, call)
    assert abs(result.value-reference) < 5*result.standard_error
    assert 0 < result.standard_error < .6*result.raw_standard_error
    assert result.observations == result.valuation_paths//2 == 32768
    lower, upper = result.confidence_interval
    assert upper-lower == pytest.approx(3.919927969*result.standard_error)


@pytest.mark.parametrize("matrix,rank", [
    ([[1., .3], [.3, 1.]], 2),
    ([[1., -1.], [-1., 1.]], 1),
    ([[1., .6, 0.], [.6, 1., .8], [0., .8, 1.]], 2),
    ([[1., 1.+1e-15], [1.+1e-15, 1.]], 1),
])
def test_correlation_factor(matrix, rank):
    factor = correlation_factor(matrix)
    assert factor.shape == (len(matrix), rank)
    np.testing.assert_allclose(factor @ factor.T, matrix, rtol=0, atol=3e-14)


@pytest.mark.parametrize("matrix,message", [
    ([[1., .5], [.3, 1.]], "symmetric"),
    ([[1., 1.2], [1.2, 1.]], "entries"),
    ([[1., .8, .8], [.8, 1., -.8], [.8, -.8, 1.]], "semidefinite"),
    ([[1., float("nan")], [float("nan"), 1.]], "finite"),
    ([[1., 0.], [0., .9]], "unit diagonal"),
])
def test_rejects_invalid_correlation(matrix, message):
    with pytest.raises(ValueError, match=message):
        correlation_factor(matrix)


def test_path_marginals_and_increment_dependence():
    rho, count, t = -.4, 70_000, 1.5
    gbm = model(rho)
    history = gbm.paths(t, 3, count, 42)
    assert history.shape == (4, count, 2)
    increments = np.diff(np.log(history), axis=0)
    covariance = np.cov(increments.reshape(-1, 2), rowvar=False)
    vols = np.asarray(VOLS)
    target_covariance = (t/3)*np.outer(vols, vols)*[[1, rho], [rho, 1]]
    np.testing.assert_allclose(covariance, target_covariance, rtol=.025, atol=0)
    expected = SPOTS*np.exp(t*(RATE-np.asarray(DIVIDENDS)))
    end = history[-1]
    assert np.all(np.abs(end.mean(axis=0)-expected) < 5*end.std(axis=0, ddof=1)/sqrt(count))
    cross_time = np.corrcoef(increments[0,:,0], increments[1,:,0])[0,1]
    assert abs(cross_time) < .015
    direct = gbm.terminal_spots(t, 128, 53)
    np.testing.assert_array_equal(direct, gbm.terminal_spots(t, 128, 53))
    np.testing.assert_array_equal(direct, gbm.paths(t, 1, 128, 53)[-1])
    np.testing.assert_array_equal(gbm.terminal_spots(0., 2, 42), [SPOTS, SPOTS])


def test_control_pilot_does_not_change_valuation_stream():
    args = model(.55), WEIGHTS, STRIKE, MATURITY
    base = arithmetic_basket_mc(*args, paths=8192, control=False, antithetic=False)
    adjusted = arithmetic_basket_mc(*args, paths=8192, pilot_paths=16384, antithetic=False)
    assert adjusted == arithmetic_basket_mc(*args, paths=8192, pilot_paths=16384, antithetic=False)
    assert adjusted.raw_value == base.value
    assert adjusted.raw_standard_error == base.standard_error
    assert adjusted.observations == 8192
    assert adjusted.pilot_paths == 16384
    assert base.pilot_paths == 0


def test_common_factor_and_limit_cases():
    vols, yields = [.2, .2], [.01, .01]
    perfect = CorrelatedGBM(SPOTS, RATE, yields, vols, [[1, 1], [1, 1]])
    weights = [2., .5]
    spot = np.dot(weights, SPOTS)
    target = price(Contract(spot, 240, 1., RATE, .01, .2, True))
    estimated = arithmetic_basket_mc(perfect, weights, 240, 1.)
    assert abs(estimated.value-target) < 5*estimated.standard_error
    geometric_spot = sum(weights)*np.exp(np.dot(np.array(weights)/sum(weights), np.log(SPOTS)))
    geometric_reference = price(Contract(geometric_spot, 240, 1., RATE, .01, .2, True))
    assert geometric_basket_price(perfect, weights, 240, 1.) == pytest.approx(geometric_reference, abs=1e-11)
    analytical = arithmetic_basket_mc(perfect, [0., 2.], 240, 1.)
    assert analytical.value == price(Contract(220., 240, 1., RATE, .01, .2, True))
    assert analytical.valuation_paths == 0
    assert arithmetic_basket_mc(perfect, weights, 240, 0.).value == 5.
    deterministic = CorrelatedGBM(SPOTS, RATE, DIVIDENDS, [0., 0.], np.eye(2))
    expected = np.dot(weights, SPOTS*np.exp(RATE-np.array(DIVIDENDS)))
    assert arithmetic_basket_mc(deterministic, weights, 240, 1.).value == pytest.approx(
        exp(-RATE)*(expected-240), abs=2e-13,
    )
    offset = CorrelatedGBM(SPOTS, RATE, yields, vols, [[1., -1.], [-1., 1.]])
    # Opposite factors and equal exposure yield deterministic geometric variance.
    geometric_end = sqrt(SPOTS[0]*SPOTS[1])*exp(RATE-.01-.5*.2**2)
    assert geometric_basket_price(offset, [.5,.5], 100., 1.) == pytest.approx(
        exp(-RATE)*max(0., geometric_end-100.), abs=1e-11,
    )


def test_sparse_interval_and_invalid_inputs():
    gbm = model(.2)
    rare = arithmetic_basket_mc(gbm, WEIGHTS, 100_000., 1., paths=1024)
    assert rare.value == 0 and rare.confidence_interval is None
    with pytest.raises(ValueError, match="nonnegative asset quantities"):
        geometric_basket_price(gbm, [-.1, 1.1], STRIKE, MATURITY)
    with pytest.raises(ValueError, match="even"):
        arithmetic_basket_mc(gbm, WEIGHTS, STRIKE, MATURITY, paths=999)
    with pytest.raises(ValueError, match="16 million"):
        gbm.paths(1., 100, 100_000, 42)

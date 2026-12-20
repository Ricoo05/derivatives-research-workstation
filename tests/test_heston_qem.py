import numpy as np
import pytest

from deriv_workstation import Contract, price
from deriv_workstation.heston import heston_calls
from deriv_workstation.processes import paths, terminal_paths


MODERATE = (2., .04, .35, -.65, .05)
STRESS = (.5, .04, 1., -.90, .04)
POSITIVE_RHO = (2., .04, .65, .50, .05)


def within_sampling_error(sample, target, *, discretization=0.):
    assert abs(sample.mean() - target) <= 5 * sample.std(ddof=1) / np.sqrt(sample.size) + discretization


@pytest.mark.parametrize("params,atom", [(MODERATE, False), (STRESS, True), (POSITIVE_RHO, True)])
def test_conditional_variance_moments_and_martingale(params, atom):
    t = .5
    kappa, theta, xi, _, v0 = params
    spot, variance = terminal_paths(100, t, .03, .01, .2, 1, 160_000, 42, params=params, scheme="qe_m")
    decay = np.exp(-kappa * t)
    mean = theta + (v0 - theta) * decay
    var = xi**2 / kappa * (v0 * decay * (1 - decay) + .5 * theta * (1 - decay)**2)
    assert np.min(variance) >= 0 and np.min(spot) > 0
    within_sampling_error(variance, mean)
    within_sampling_error((variance - mean)**2, var)
    within_sampling_error(spot, 100 * np.exp(.02 * t))
    # The low-dispersion branch has no atom. The high-dispersion
    # branch's point mass follows from its exact two-moment match.
    zeros = (variance == 0).mean()
    if atom:
        probability = (var - mean**2) / (var + mean**2)
        assert zeros == pytest.approx(probability, abs=5*np.sqrt(probability*(1-probability)/variance.size))
    else:
        assert zeros == 0


@pytest.mark.parametrize("params", [MODERATE, STRESS, POSITIVE_RHO])
def test_european_prices_against_transform(params):
    s, t, r, q = 100, 1., .03, .01
    strikes = [90, 100, 110]
    exact = heston_calls(s, strikes, t, r, q, params, 320, 400)
    finer = heston_calls(s, strikes, t, r, q, params, 448, 750)
    np.testing.assert_allclose(exact, finer, atol=.00001, rtol=0)
    spot, variance = terminal_paths(s, t, r, q, .2, 16, 130_000, 42, params=params, scheme="qe_m")
    forward = s * np.exp((r-q)*t)
    within_sampling_error(spot, forward)
    assert np.min(variance) >= 0
    for strike, value in zip(strikes, exact, strict=True):
        cash_flow = np.maximum(spot - strike, 0)
        # Fixed coefficient independent of the simulation.
        control = .6 * (forward - spot)
        within_sampling_error(np.exp(-r*t) * (cash_flow + control), value, discretization=.02)


def test_published_quantlib_price_fixture():
    # QuantLib's testAnalyticVsCached with its Actual/Actual ISDA year fraction.
    t = 5/366 + 86/365
    spot, _ = terminal_paths(
        1, t, .0225, .02, .2, 16, 130_000, 42,
        params=(3.16, .09, .4, -.2, .1), scheme="qe_m",
    )
    cash_flow = np.maximum(spot - 1.05, 0)
    control = .6 * (np.exp((.0225-.02)*t) - spot)
    within_sampling_error(np.exp(-.0225*t) * (cash_flow + control), .0404774515, discretization=.0001)


@pytest.mark.parametrize("xi", [0., 1e-10])
def test_deterministic_variance_limit(xi):
    kappa, theta, v0, t = 3., .04, .09, 1.5
    carried = -np.expm1(-kappa*t) / kappa
    effective_vol = np.sqrt((theta*t + (v0-theta)*carried) / t)
    spot, variance = terminal_paths(
        100, t, .03, .01, .2, 6, 120_000, 173, params=(kappa, theta, xi, .70, v0), scheme="qe_m",
    )
    np.testing.assert_allclose(variance, theta + (v0-theta)*np.exp(-kappa*t), atol=1e-9, rtol=0)
    benchmark = price(Contract(100, 100, t, .03, .01, effective_vol, True))
    within_sampling_error(np.exp(-.03*t) * np.maximum(spot - 100, 0), benchmark, discretization=.05 if xi else 0)


def test_zero_mean_reversion_and_absorbing_boundary():
    args = 100, 1., .03, .01, .2, 2, 80_000, 101
    spot, variance = terminal_paths(*args, params=(0., .04, .50, -.65, .04), scheme="qe_m")
    within_sampling_error(spot, 100*np.exp(.02))
    within_sampling_error(variance, .04)
    within_sampling_error((variance - .04)**2, .50**2 * .04)
    spot, variance = terminal_paths(*args, params=(2., 0., .50, -.65, 0.), scheme="qe_m")
    np.testing.assert_allclose(spot, 100*np.exp(.02), rtol=2e-15)
    assert not variance.any()


@pytest.mark.parametrize("model,scheme", [("Heston","qe_m"), ("Heston","full_truncation"), ("GBM","exact")])
def test_reproducible_storage_modes(model, scheme):
    args = 100, 1., .03, .01, .2, 5, 500, 42, model, STRESS
    spot, variance = paths(*args, scheme=scheme)
    assert spot.shape == variance.shape == (6, 500)
    terminal_spot, terminal_variance = terminal_paths(*args, scheme=scheme)
    np.testing.assert_array_equal(spot[-1], terminal_spot)
    np.testing.assert_array_equal(variance[-1], terminal_variance)
    if scheme != "qe_m":
        default = paths(*args)
        np.testing.assert_array_equal(spot, default[0])
        np.testing.assert_array_equal(variance, default[1])


def test_qem_rejects_divergent_martingale_correction():
    params = (2., .04, 1.5, .95, .01)
    with pytest.raises(ValueError, match="moment does not exist"):
        terminal_paths(100, 10, .03, .01, .2, 1, 200, 42, params=params, scheme="qe_m")
    spot, variance = terminal_paths(100, 10, .03, .01, .2, 64, 200, 42, params=params, scheme="qe_m")
    assert np.isfinite(spot).all() and np.min(variance) >= 0

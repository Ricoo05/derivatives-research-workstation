from decimal import Decimal, localcontext
from math import sqrt

import numpy as np
import pytest

from deriv_workstation.ssvi import (
    SSVISurface, StaticArbitrageChecks, calibrate_ssvi, check_static_arbitrage,
)


def test_ssvi_matches_raw_svi_and_atm_anchors_at_interpolated_expiries():
    surface = SSVISurface([.25, 1., 2.], [.013, .047, .095], .8, -.55)
    k = np.array([-4., -.3, 0., .11, 5.])
    for expiry, theta in ((.125, .0065), (.25, .013), (.625, .030), (1., .047), (2., .095)):
        # Independent formula in raw-SVI coordinates a + b (rho*(k-m) + sqrt((k-m)^2+sigma^2)).
        phi = surface.eta / sqrt(theta * (1 + theta))
        rho = surface.rho
        a, b = theta * (1 - rho**2) / 2, theta * phi / 2
        m, sigma = -rho / phi, sqrt(1 - rho**2) / phi
        raw_variance = a + b * (rho * (k - m) + np.hypot(k - m, sigma))
        np.testing.assert_allclose(surface.total_variance(k, expiry), raw_variance, rtol=2e-15)
        assert surface.implied_volatility(0, expiry) == pytest.approx(sqrt(theta / expiry))
    assert isinstance(surface.total_variance(-.1, 1), float)
    np.testing.assert_array_equal(surface.total_variance(k, 0), np.zeros_like(k))


@pytest.mark.parametrize("rho", [-.8, 0., .7])
def test_calibration_recovers_shape_both_signs_and_fits_observed_atm(rho):
    times = np.array([.1, .45, 1., 3.])
    k = np.array([-.45, -.22, -.1, 0., .06, .21, .42])
    reference = SSVISurface(times, [.006, .020, .040, .125], .92, rho)
    observed = reference.implied_volatility(k, times[:, None])
    fit = calibrate_ssvi(k, times, observed)
    assert fit.success and fit.rank == 2 and fit.condition > 1
    assert fit.surface.rho == pytest.approx(rho, abs=1e-8)
    assert fit.surface.eta == pytest.approx(.92, abs=1e-8)
    assert fit.rmse < 1e-10
    np.testing.assert_allclose(np.array(fit.fitted_volatilities)[:, 3], observed[:, 3], rtol=1e-15)


def test_flat_smile_reports_shape_unidentified_and_constant_variance_segments_are_valid():
    times = np.array([.25, 1.])
    vols = np.broadcast_to([[.3], [.15]], (2, 3))
    fit = calibrate_ssvi([-.1, 0., .1], times, vols)
    assert not fit.success and fit.rank == 0 and fit.rmse < 1e-15
    assert fit.surface.eta == 0
    assert fit.surface.total_variance(.25, .5) == pytest.approx(.0225)


@pytest.mark.parametrize("rho", [-.95, 0., .95])
def test_theoretical_boundary_also_passes_dense_black_price_checks(rho):
    eta = 2 / sqrt(1 + abs(rho))
    s = SSVISurface([.1, .5, 3., 10.], [.0003, .017, .12, 2.], eta, rho)
    log_strikes = np.linspace(-8, 8, 1001)
    expiries = np.linspace(.001, 10, 71)
    totals = s.total_variance(log_strikes, expiries[:, None])
    assert check_static_arbitrage(log_strikes, expiries, totals) == StaticArbitrageChecks(0, 0, 0, 0, 0)
    with pytest.raises(ValueError, match="static-arbitrage"):
        SSVISurface(s.maturities, s.atm_total_variances, eta * 1.000001, rho)


@pytest.mark.parametrize("rho", [-.99999999999, .99999999999])
def test_thin_wing_matches_60_digit_closed_formula(rho):
    k = -100. if rho > 0 else 100.
    s = SSVISurface([1.], [.04], .9, rho)
    with localcontext() as ctx:
        ctx.prec = 60
        theta, eta, asymmetry = map(Decimal, (.04, .9, rho))
        z = eta * (theta / (1 + theta)).sqrt() * Decimal(k)
        expected = (theta + asymmetry * z
                    + ((z + asymmetry * theta)**2 + (1 - asymmetry**2) * theta**2).sqrt()) / 2
    assert s.total_variance(k, 1.) == pytest.approx(float(expected), rel=2e-14, abs=0)


def test_grid_check_distinguishes_violations_from_insufficient_points():
    k = [-.2, 0, .2]
    times = [1., 2.]
    total_variance = [[.01, 1., .01], [.005, .5, .005]]
    checks = check_static_arbitrage(k, times, total_variance)
    assert checks.calendar_violations == 3
    assert checks.monotonicity_violations == checks.convexity_violations == checks.lower_slope_violations == 2
    assert checks.call_bound_violations == 0
    assert check_static_arbitrage([-.2], [1.], [[0.]]) == StaticArbitrageChecks(None, None, None, None, 0)
    assert check_static_arbitrage(k, [1.], [[0., 0., 0.]]) == StaticArbitrageChecks(None, 0, 0, 0, 0)


def test_constrained_fit_keeps_wing_risk_inside_theoretical_bound():
    k = np.linspace(-.7, .7, 29)
    times = np.array([.1, .25, 1., 3.])
    theta = np.array([.006, .02, .06, .17])[:, None]
    rho, eta = -.8, 5.
    z = eta * np.sqrt(theta / (1 + theta)) * k
    aggressive = (theta + rho*z + np.sqrt(z*z + 2*rho*z*theta + theta*theta)) / 2
    assert check_static_arbitrage(k, times, aggressive).convexity_violations > 0
    fit = calibrate_ssvi(k, times, np.sqrt(aggressive / times[:, None]))
    assert fit.success and fit.rmse > .01
    eta_limit = 2 / sqrt(1 + abs(fit.surface.rho))
    assert fit.surface.eta <= eta_limit
    assert fit.surface.eta == pytest.approx(eta_limit, abs=1e-6)
    totals = fit.surface.total_variance(k, times[:, None])
    assert check_static_arbitrage(k, times, totals) == StaticArbitrageChecks(0, 0, 0, 0, 0)


def test_rejects_invalid_anchors_and_out_of_domain_queries():
    with pytest.raises(ValueError, match="nondecreasing"):
        SSVISurface([1., 2.], [.04, .03], .7, -.4)
    with pytest.raises(ValueError, match="nondecreasing"):
        calibrate_ssvi([-.1, 0., .1], [1., 2.], [[.2] * 3, [.1] * 3])
    with pytest.raises(ValueError, match="strictly increasing"):
        SSVISurface([1., 1.], [.04, .04], .7, -.4)
    with pytest.raises(ValueError, match="rho"):
        SSVISurface([1.], [.04], .7, 1.)
    with pytest.raises(ValueError, match="ATM column"):
        calibrate_ssvi([-.2, -.1, .1], [1.], [[.2] * 3])
    s = SSVISurface([1.], [.04], .7, -.4)
    with pytest.raises(ValueError, match="positive maturity"):
        s.implied_volatility(0., 0.)
    with pytest.raises(ValueError, match="last SSVI anchor"):
        s.total_variance(0., 1.01)
    with pytest.raises(ValueError, match="must be finite"):
        s.total_variance(np.nan, 1.)
    with pytest.raises(ValueError, match="nonnegative"):
        check_static_arbitrage([-.2], [1.], [[-.1]])

from decimal import Decimal, localcontext
from math import sqrt

import numpy as np
import pytest

from deriv_workstation.sabr import SABRParameters, calibrate_sabr, sabr_implied_volatility


# QuantLib 1.38 testSabrInterpolation, sampled across its public lognormal fixture.
STRIKES = np.array([.03, .038, .04, .05, .06, .074, .09])
QUOTES = np.array([1.16725837321531, 1.11299079244474, 1.10145609357162,
                   1.05226642581503, 1.01326171139321, .969700688771689, .930289384251337])
PARAMETERS = SABRParameters(.3, .6, .02, .01)


def test_quantlib_reference_smile_and_fixed_beta_fit():
    modeled = sabr_implied_volatility(.039, STRIKES, 1., PARAMETERS)
    np.testing.assert_allclose(modeled, QUOTES, rtol=0, atol=1e-12)
    fit = calibrate_sabr(.039, STRIKES, 1., QUOTES, beta=.6)
    assert fit.success and fit.rank == 3
    assert fit.parameters.alpha == pytest.approx(.3, abs=1e-9)
    assert fit.parameters.nu == pytest.approx(.02, abs=1e-8)
    assert fit.parameters.rho == pytest.approx(.01, abs=1e-7)
    assert fit.rmse < 1e-12 and fit.max_error < 1e-12
    assert fit.condition > 1 and not fit.active_bounds


@pytest.mark.parametrize("rho", [-.999999999999, -.6, 0., .6, .999999999999])
def test_atm_limit_and_adjacent_strikes(rho):
    f, t, beta, alpha, nu = 100., 1.25, .5, 2., .7
    params = SABRParameters(alpha, beta, nu, rho)
    a = alpha / sqrt(f)
    atm = a * (1 + t * ((1 - beta)**2 * a**2 / 24 + rho * beta * nu * a / 4
                         + (2 - 3 * rho**2) * nu**2 / 24))
    strikes = [np.nextafter(f, 0.), f, np.nextafter(f, np.inf)]
    vols = sabr_implied_volatility(f, strikes, t, params)
    np.testing.assert_allclose(vols, atm, rtol=0, atol=4e-16)
    assert isinstance(sabr_implied_volatility(f, f, t, params), float)


def test_black_limit_and_scale_invariance():
    strikes = np.array([[60., 90.], [100., 160.]])
    flat = sabr_implied_volatility(100., strikes, 3., SABRParameters(.2, 1., 0., -.95))
    np.testing.assert_allclose(flat, .2, rtol=0, atol=1e-16)
    params = SABRParameters(2., .5, .45, -.45)
    base = sabr_implied_volatility(100., strikes, 2., params)
    quoted_in_cents = sabr_implied_volatility(10000., 100 * strikes, 2.,
                                             SABRParameters(20., .5, .45, -.45))
    assert base.shape == strikes.shape
    np.testing.assert_allclose(quoted_in_cents, base, rtol=0, atol=1e-15)
    assert sabr_implied_volatility(100., 100., 0., params) == pytest.approx(.2)


def test_nonuniform_weights_fit_report_and_reproducibility():
    strikes = np.array([120., 105., 80., 90., 100., 140., 65.])
    params = SABRParameters(1.85, .5, .8, -.65)
    quotes = sabr_implied_volatility(100., strikes, .7, params)
    quotes[0] += .01
    weights = np.ones_like(quotes)
    weights[0] = .01
    initial = SABRParameters(1.2, .5, .3, .4)
    fit = calibrate_sabr(100., strikes, .7, quotes, beta=.5, initial=initial, weights=weights)
    unweighted = calibrate_sabr(100., strikes, .7, quotes, beta=.5, initial=initial)
    assert fit.success and unweighted.success
    assert fit == calibrate_sabr(100., strikes, .7, quotes, beta=.5, initial=initial, weights=weights)
    rescaled = calibrate_sabr(100., strikes, .7, quotes, beta=.5, initial=initial, weights=2 * weights)
    np.testing.assert_allclose(rescaled.residuals, fit.residuals, rtol=0, atol=1e-9)
    errors = np.array(fit.residuals)
    assert fit.weighted_rmse == pytest.approx(np.sqrt(np.average(errors**2, weights=weights)))
    assert fit.rmse == pytest.approx(np.sqrt(np.mean(errors**2)))
    np.testing.assert_allclose(sabr_implied_volatility(100., strikes, .7, fit.parameters),
                               fit.fitted_volatilities, rtol=0, atol=1e-15)
    assert np.linalg.norm(errors[1:]) < .03 * np.linalg.norm(unweighted.residuals[1:])


def test_invalid_approximation_and_inputs():
    with pytest.raises(ValueError, match="positive volatility"):
        sabr_implied_volatility(100., 100., 2., SABRParameters(.2, 1., 5., -.99))
    with pytest.raises(ValueError, match="positive"):
        sabr_implied_volatility(0., .03, 1., PARAMETERS)
    with pytest.raises(ValueError, match="strikes"):
        sabr_implied_volatility(.039, [.03, np.nan], 1., PARAMETERS)
    with pytest.raises(ValueError, match="beta"):
        calibrate_sabr(.039, STRIKES, 1., QUOTES, beta=.4, initial=PARAMETERS)
    with pytest.raises(ValueError, match="maturity"):
        calibrate_sabr(.039, STRIKES, 0., QUOTES, beta=.6)
    with pytest.raises(ValueError, match="weights"):
        calibrate_sabr(.039, STRIKES, 1., QUOTES, beta=.6, weights=[1] * 6 + [0])
    with pytest.raises(ValueError, match="distinct"):
        calibrate_sabr(.039, [.04, .04, .06], 1., [.2, .2, .2], beta=.6)



def test_flat_smile_reports_unidentified_correlation():
    fit = calibrate_sabr(100., [70., 80., 90., 100., 110., 120., 130.], 1., [.2] * 7, beta=1.)
    assert fit.parameters.nu == 0 and fit.parameters.rho == 0
    assert not fit.success and fit.rank == 1 and fit.condition is None
    assert fit.active_bounds == ("nu",)
    assert fit.rmse < 1e-14


@pytest.mark.parametrize("rho", [-.99999999, .99999999])
def test_wings_against_high_precision_formula(rho):
    strikes = [.02, .09, .18, .999999, 1.000001, 2.1, 8., 75.]
    model = SABRParameters(.25, .5, .8, rho)
    with localcontext() as context:
        context.prec = 60
        one, alpha, beta, nu, rho_decimal = map(Decimal, (1, model.alpha, model.beta, model.nu, rho))
        expected = []
        for strike in strikes:
            k = Decimal(strike)
            log_moneyness = -k.ln()
            scale = alpha / k**((1-beta)/2)
            z = nu * log_moneyness / scale
            chi = (((one - 2*rho_decimal*z + z*z).sqrt() + z - rho_decimal)
                   / (one - rho_decimal)).ln()
            b = (1-beta) * log_moneyness
            correction = 1 + Decimal(".4") * (
                ((1-beta)*scale)**2/24 + rho_decimal*beta*nu*scale/4
                + (2-3*rho_decimal**2)*nu**2/24
            )
            expected.append(float(scale * z * correction / (chi * (1 + b*b/24 + b**4/1920))))
    np.testing.assert_allclose(sabr_implied_volatility(1., strikes, .4, model),
                               expected, rtol=2e-12, atol=0)

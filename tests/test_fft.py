import numpy as np
import pytest
from scipy.integrate import solve_ivp

from finos_core import Contract, price
from finos_core.fft import bsm_fft, heston_fft
from finos_core.heston import _forward_cf, heston_calls
from test_model_risk import cosine_puts


STRIKES = np.array([55., 70., 89., 100., 108., 126., 140., 175.])
HESTON = (2., .04, .35, -.65, .05)


@pytest.mark.parametrize("t,tolerance", [(.025, .0001), (.25, .000003), (1., .000001), (3., .000001)])
@pytest.mark.parametrize("call", [True, False])
def test_bsm_fft_prices(t, tolerance, call):
    args = t, .035, .012, .23, call
    target = [price(Contract(100, k, *args)) for k in STRIKES]
    np.testing.assert_allclose(bsm_fft(100, STRIKES, *args), target, atol=tolerance, rtol=0)


def test_bsm_grid_refinement_and_alias_guard():
    strikes = [82, 91.2, 96.7, 99.8, 102.7, 108.2, 117]
    args = .05, .04, .01, .23, True
    target = np.array([price(Contract(100, k, *args)) for k in strikes])
    errors = [np.max(np.abs(bsm_fft(100, strikes, *args, n=n) - target)) for n in (2048, 4096, 8192, 16384)]
    assert all(right < left for left, right in zip(errors, errors[1:]))
    assert errors[-1] < 1e-6
    with pytest.raises(ValueError, match="arbitrage bounds"):
        bsm_fft(100, strikes, *args, n=512)
    with pytest.raises(ValueError, match="alias bound"):
        bsm_fft(100, strikes, *args, frequency_step=.5, damping=.15)


@pytest.mark.parametrize("call", [True, False])
def test_heston_against_riccati_cosine_reference(call):
    s, t, r, q = 100, 1., .035, .012
    strikes = np.array([117., 65., 100., 82., 140., 117.])
    puts = cosine_puts(s, strikes, t, r, q, HESTON, 512)
    target = puts + s*np.exp(-q*t) - strikes*np.exp(-r*t) if call else puts
    np.testing.assert_allclose(heston_fft(s, strikes, t, r, q, HESTON, call), target, atol=.000004, rtol=0)


def test_moment_horizon_guard_and_smaller_damping():
    with pytest.raises(ValueError, match="moment of order 2.5 does not exist"):
        heston_fft(100, [100], 2., .035, .012, (.5, .04, 1., .85, .04))
    with pytest.raises(ValueError, match="moment of order -1.5 does not exist"):
        heston_fft(100, [100], 10., .035, .012, (.5, .04, 1., -.9, .04), False)
    strikes = [65, 82, 100, 117, 140]
    params = (.5, .04, 1., .85, .04)
    target = heston_calls(100, strikes, 2., .035, .012, params, 400, 600)
    np.testing.assert_allclose(
        heston_fft(100, strikes, 2., .035, .012, params, damping=.3), target, atol=.00002, rtol=0,
    )


def test_contour_zero_discriminant_and_tiny_vol_of_vol():
    t = .6
    power = 2.
    params = (np.sqrt(2.), .04, 1., 0., .04)
    kappa, theta, _, _, v0 = params

    def rhs(_, y):
        return [.5*y[0]**2 - kappa*y[0] + .5*power*(power-1), kappa*theta*y[0]]

    ode = solve_ivp(rhs, (0., t), [0., 0.], rtol=1e-12, atol=1e-14)
    assert ode.success
    b, a = ode.y[:, -1]
    assert _forward_cf(np.array([-2j]), t, params)[0] == pytest.approx(np.exp(a + b*v0), abs=1e-12)
    np.testing.assert_allclose(
        heston_fft(100, STRIKES, 1., .035, .012, (2., .04, 1e-10, -.65, .04)),
        bsm_fft(100, STRIKES, 1., .035, .012, .2), atol=1e-9, rtol=0,
    )


def test_payoff_limits_and_input_rejections():
    np.testing.assert_array_equal(bsm_fft(100, [90, 100, 110], 0, .04, 0, .2), [10, 0, 0])
    np.testing.assert_array_equal(heston_fft(100, [90, 100, 110], 0, .04, 0, HESTON, False), [0, 0, 10])
    assert bsm_fft(100, 100, 1., .04, .01, 0.)[0] == pytest.approx(
        price(Contract(100, 100, 1., .04, .01, 0., True)),
    )
    with pytest.raises(ValueError, match="power of two"):
        bsm_fft(100, [100], 1., .04, .01, .2, n=3600)
    with pytest.raises(ValueError, match="finite inputs"):
        bsm_fft(100, [np.nan], 1., .04, .01, .2)

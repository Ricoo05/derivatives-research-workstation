"""Native Heston QE-M and Asian kernels against independent Python references (runs with the C++ engine)."""
import numpy as np
import pytest

from deriv_workstation import Contract, price
from deriv_workstation.heston import heston_calls
from deriv_workstation.native_kernels import AVAILABLE
from deriv_workstation.rqmc import SobolSettings, asian_rqmc

pytestmark = pytest.mark.skipif(not AVAILABLE, reason="compiled C++ extension not loaded")


def test_heston_qe_m_matches_fourier_and_is_thread_deterministic():
    from deriv_workstation.native_kernels import heston_monte_carlo
    params = (2., .04, .35, -.65, .05)
    for k, call in ((90., True), (100., True), (110., False)):
        value, error = heston_monte_carlo(100., k, 1., .03, .01, call, params, steps=64, paths=400_000, seed=5)
        reference = heston_calls(100., [k], 1., .03, .01, params)[0]
        if not call:
            reference += k*np.exp(-.03) - 100*np.exp(-.01)
        assert abs(value - reference) <= 5*error + .01, (k, value, reference, error)
    one = heston_monte_carlo(100., 100., 1., .03, .01, True, params, paths=50_000, seed=1, workers=1)
    four = heston_monte_carlo(100., 100., 1., .03, .01, True, params, paths=50_000, seed=1, workers=4)
    assert one == four


def test_heston_without_vol_of_vol_is_black_scholes():
    from deriv_workstation.native_kernels import heston_monte_carlo
    value, error = heston_monte_carlo(100., 105., .5, .02, 0., True, (1., .09, 0., 0., .09), steps=8, paths=200_000)
    assert abs(value - price(Contract(100., 105., .5, .02, 0., .3, True))) <= 5*error


def test_asian_kernel_matches_rqmc_and_geometric_closed_form():
    from deriv_workstation.native_kernels import asian_monte_carlo, geometric_asian
    times = np.arange(1, 13)/12
    rqmc = asian_rqmc(100., 100., times, .05, .01, .25, True, settings=SobolSettings(8192, 16, 3))
    value, error = asian_monte_carlo(100., 100., 1., .05, .01, .25, True, fixings=12, paths=400_000, seed=2)
    assert abs(value - rqmc.value) <= 5*np.hypot(error, rqmc.standard_error)
    plain = asian_monte_carlo(100., 100., 1., .05, .01, .25, True, fixings=12, paths=400_000, seed=2,
                              control_variate=False)
    assert error*5 < plain[1]
    assert geometric_asian(100., 100., 1., .05, .01, .25, True, fixings=1) == pytest.approx(
        price(Contract(100., 100., 1., .05, .01, .25, True)), abs=1e-12)


def test_native_validation_errors():
    from deriv_workstation.native_kernels import asian_monte_carlo, heston_monte_carlo
    with pytest.raises(ValueError):
        heston_monte_carlo(100., 100., 1., .03, .01, True, (2., .04, .35, -1.5, .05), paths=1000)
    with pytest.raises(ValueError):
        asian_monte_carlo(100., 100., 1., .05, .01, .25, fixings=0, paths=1000)

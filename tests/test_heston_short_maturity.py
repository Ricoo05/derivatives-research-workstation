"""Short-maturity and slow-decay regressions for Heston Fourier inversion."""
from math import sqrt

import numpy as np
import pytest

from finos_core import Contract, price
from finos_core import heston
from finos_core.heston import _extended_rule, heston_calls
from test_model_risk import cosine_puts


def _bsm_calls(s, strikes, t, r, q, vol):
    return np.array([price(Contract(s, k, t, r, q, vol, True)) for k in strikes])


@pytest.mark.parametrize("t", [1/365, 1/252, 1/52])
def test_degenerate_variance_matches_black_scholes_at_short_maturities(t):
    # With theta = v0 and negligible vol of vol, variance stays at v0 and BSM is exact.
    strikes = np.array([80., 95., 99., 100., 101., 105., 120.])
    params = (1., .04, 1e-4, 0., .04)
    got = heston_calls(100, strikes, t, .03, .01, params)
    np.testing.assert_allclose(got, _bsm_calls(100, strikes, t, .03, .01, .2), atol=2e-8, rtol=0)


@pytest.mark.parametrize("t,v0", [(1/365, .01), (1/252, .0025)])
def test_low_variance_short_maturity_is_accurate_and_nonnegative(t, v0):
    # The fixed 128-node rule on [0, 180] returned a negative call here.
    strikes = np.array([99., 100., 101.])
    got = heston_calls(100, strikes, t, 0, 0, (1., v0, 1e-4, 0., v0))
    assert np.all(got >= 0)
    np.testing.assert_allclose(got, _bsm_calls(100, strikes, t, 0, 0, sqrt(v0)), atol=1e-9, rtol=0)


@pytest.mark.parametrize("t", [1/365, .02])
def test_short_maturity_against_riccati_cosine_reference(t):
    strikes = np.array([96., 99., 100., 101., 104.])
    params = [2., .04, .35, -.65, .05]
    puts = cosine_puts(100., strikes, t, .035, .012, params, 2048)
    oracle = puts + 100*np.exp(-.012*t) - strikes*np.exp(-.035*t)
    np.testing.assert_allclose(heston_calls(100., strikes, t, .035, .012, params), oracle, atol=1e-10, rtol=0)


def test_slowly_decaying_corner_of_the_parameter_box():
    # Smallest variance and mean reversion with the largest vol of vol accepted by the API.
    # The fixed rule was off by about 0.10 here. The cosine reference converges toward the result.
    strikes = np.array([96., 99., 100., 101., 104.])
    params = [.1, .005, 1.5, -.95, .005]
    t = .02
    puts = cosine_puts(100., strikes, t, .035, .012, params, 16384)
    oracle = puts + 100*np.exp(-.012*t) - strikes*np.exp(-.035*t)
    np.testing.assert_allclose(heston_calls(100., strikes, t, .035, .012, params), oracle, atol=2e-6, rtol=0)


def test_default_rule_is_unchanged_where_the_tail_is_already_negligible():
    order, cutoff, tail = _extended_rule(128, 180., 1., (2., .04, .35, -.65, .05))
    assert (order, cutoff) == (128, 180.) and tail <= heston.TAIL_TOLERANCE
    order, cutoff, _ = _extended_rule(128, 180., 1/365, (1., .04, 1e-4, 0., .04))
    assert order > 128 and cutoff > 180 and order/cutoff == 128/180


def test_truncated_transform_is_rejected_not_returned(monkeypatch):
    # Reproduce the previous fixed rule. Its negative call must now raise.
    monkeypatch.setattr(heston, "_extended_rule", lambda order, cutoff, t, params: (order, cutoff, 0.))
    with pytest.raises(ValueError, match="no-arbitrage bounds"):
        heston_calls(100, [99., 100., 101.], 1/252, 0, 0, (1., .0025, 1e-4, 0., .0025))


def test_range_extension_limit_raises(monkeypatch):
    monkeypatch.setattr(heston, "MAX_ORDER", 256)
    with pytest.raises(ValueError, match="decays too slowly"):
        heston_calls(100, [100.], .02, .03, 0, (.1, .005, 1.5, -.95, .005))

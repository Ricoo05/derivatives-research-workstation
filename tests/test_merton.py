"""Cross-check Merton series, Fourier inversion and exact grid simulation."""
import numpy as np
import pytest

from deriv_workstation import Contract, price
from deriv_workstation.fft import merton_fft
from deriv_workstation.merton import MertonJumps, merton_series
from deriv_workstation.processes import paths, terminal_paths


STRIKES = np.array([65., 90., 100., 125., 165.])
FALLING = MertonJumps(.6, -.12, .25)
RISING = MertonJumps(2., .25, .50)


@pytest.mark.parametrize("jumps", [FALLING, RISING, MertonJumps(5000, -.002, .001)])
@pytest.mark.parametrize("call", [False, True])
def test_poisson_series_against_fourier_inversion(jumps, call):
    args = 100, STRIKES, 1., .035, .012, .20, jumps, call
    series = merton_series(*args)
    transform = merton_fft(*args, n=16_384)
    np.testing.assert_allclose(series.prices, transform, atol=3e-7, rtol=0)
    assert 0 < series.omitted_probability < 1e-12
    if jumps.intensity == 5000:
        assert series.jump_count_range[0] > 4400
        assert series.jump_count_range[1] < 5600


@pytest.mark.parametrize("jumps", [FALLING, RISING])
def test_parity_bounds_and_strike_convexity(jumps):
    s, r, q, t = 100, .035, .012, 1.
    args = s, STRIKES, t, r, q, .2, jumps
    call, put = [merton_series(*args, flag, tail_tolerance=1e-14) for flag in (True, False)]
    parity = s*np.exp(-q*t) - STRIKES*np.exp(-r*t)
    assert np.all(np.abs(call.prices-put.prices-parity) <= call.truncation_bound+put.truncation_bound+2e-13)
    assert np.all(np.diff(call.prices) < 0) and np.all(np.diff(put.prices) > 0)
    for values, bound in [(call.prices, parity), (put.prices, -parity)]:
        assert np.all(values >= np.maximum(bound, 0.)-2e-13)
        assert np.all(np.diff(np.diff(values)/np.diff(STRIKES)) > 0)


@pytest.mark.parametrize("call", [False, True])
def test_truncation_bound_in_both_measures(call):
    args = 100, [90, 100, 110], 4., .035, .012, .20, RISING, call
    coarse = merton_series(*args, tail_tolerance=.05)
    fine = merton_series(*args, tail_tolerance=1e-14)
    observed = fine.prices - coarse.prices
    assert np.all(observed > 0)
    assert np.all(observed <= coarse.truncation_bound+2e-13)
    assert coarse.omitted_probability <= .05
    assert coarse.jump_count_range != fine.jump_count_range


@pytest.mark.parametrize("strike,t,intensity,jump_share,target", [
    (80, .1, 1., .25, 20.67),
    (100, .50, 10., .50, 9.00),
    (120, .50, 10., .75, 2.23),
])
def test_quantlib_haug_fixture(strike, t, intensity, jump_share, target):
    jump_vol = .25*np.sqrt(jump_share/intensity)
    diffusion_vol = .25*np.sqrt(1 - jump_share)
    jumps = MertonJumps(intensity, -.5*jump_vol**2, jump_vol)
    result = merton_series(100, strike, t, .08, 0., diffusion_vol, jumps)
    # QuantLib's testMerton76 reports approximate prices at cent resolution.
    assert result.prices[0] == pytest.approx(target, abs=.01)


def test_black_and_deterministic_limits():
    for jumps in [MertonJumps(0., -.5, .9), MertonJumps(5000., 0., 0.)]:
        for call in (False, True):
            values = merton_series(100, STRIKES, 1., .035, .012, .20, jumps, call)
            reference = [price(Contract(100, k, 1., .035, .012, .20, call)) for k in STRIKES]
            np.testing.assert_allclose(values.prices, reference, atol=2e-12, rtol=0)
            assert not values.truncation_bound.any()
    expired = merton_series(100, [90, 100, 110], 0., .035, .012, 0., FALLING)
    np.testing.assert_array_equal(expired.prices, [10, 0, 0])

    # Any jump doubles the stock. Only the zero-jump state pays this put.
    jumps = MertonJumps(.4, np.log(2), 0.)
    target = 100*(-np.expm1(-.4))*np.exp(-.4)
    for call in (False, True):
        result = merton_series(100, 100, 1., 0., 0., 0., jumps, call)
        assert result.prices[0] == pytest.approx(target, abs=1e-10)
    atm = merton_series(100, 100, 1., 0., 0., 1e-12, MertonJumps(0.))
    assert atm.prices[0] == pytest.approx(100e-12/np.sqrt(2*np.pi), rel=1e-12)


@pytest.mark.parametrize("jumps", [FALLING, MertonJumps(1., .15, .28)])
def test_exact_grid_moments_and_call_payoff(jumps):
    s, t, r, q, v, count = 100, 1., .035, .012, .2, 240_000
    spot, diffusion_variance = terminal_paths(s, t, r, q, v, 8, count, 117, "Merton", jumps)
    expected_forward = s*np.exp((r-q)*t)
    raw_mean = (r-q-.5*v**2)*t + jumps.intensity*t*(
        jumps.mean_log_jump - np.expm1(jumps.mean_log_jump+.5*jumps.jump_vol**2)
    )
    raw_variance = v*v*t + jumps.intensity*t*(jumps.mean_log_jump**2 + jumps.jump_vol**2)

    def compare(sample, target):
        assert abs(sample.mean()-target) < 5*sample.std(ddof=1)/np.sqrt(count)

    log_return = np.log(spot/s)
    compare(spot, expected_forward)
    compare(log_return, raw_mean)
    compare((log_return-raw_mean)**2, raw_variance)
    reference = merton_series(s, 100, t, r, q, v, jumps).prices[0]
    compare(np.exp(-r*t)*(np.maximum(spot-100, 0)-.6*(spot-expected_forward)), reference)
    assert np.allclose(diffusion_variance, v*v)


def test_exact_grid_reproducibility_and_no_jump_seed():
    args = 100, 1., .035, .012, .20, 6, 400, 42
    full = paths(*args, "Merton", FALLING)
    terminal = terminal_paths(*args, "Merton", FALLING)
    for history, final in zip(full, terminal, strict=True):
        np.testing.assert_array_equal(history[-1], final)
    for actual, expected in zip(paths(*args, "Merton", MertonJumps(0.)), paths(*args, "GBM"), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_rejects_unsupported_series_size_and_invalid_inputs():
    with pytest.raises(ValueError, match="series size"):
        merton_series(100, 100, 1., .03, 0., .2, MertonJumps(1e10, 0., .1))
    with pytest.raises(ValueError, match="nonnegative intensity"):
        MertonJumps(-1.)
    with pytest.raises(ValueError, match="tail tolerance"):
        merton_series(100, 100, 1., .03, 0., .2, FALLING, tail_tolerance=0.)
    with pytest.raises(ValueError, match="positive spot and strikes"):
        merton_series(100, [0.], 1., .03, 0., .2, FALLING)

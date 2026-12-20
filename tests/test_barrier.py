"""Continuous reflection and two-date barrier checks against independent references."""
from itertools import product
from math import exp, log, pi, sqrt

import numpy as np
import pytest
from scipy.integrate import quad

from deriv_workstation import Contract, price
from deriv_workstation.barrier import barrier_mc, continuous_barrier_price


@pytest.mark.parametrize("level,direction,call", [
    (level, direction, call)
    for (level, direction), call in product([(85, "down"), (95, "down"), (110, "up"), (135, "up")], [True, False])
])
def test_continuous_mc_matches_reflection(level, direction, call):
    args = 100, 100, 1., .05, .01, .2, level, call
    p = continuous_barrier_price(*args, direction=direction)
    m = barrier_mc(*args, direction=direction, paths=120_000)
    assert min(p.knock_in, p.knock_out) >= 0
    assert p.knock_in+p.knock_out == pytest.approx(p.vanilla, abs=2e-14)
    assert m.knock_in.value+m.knock_out.value == m.vanilla_estimate
    for estimate, target in [(m.knock_in,p.knock_in), (m.knock_out,p.knock_out)]:
        assert abs(estimate.value-target) < 5*estimate.standard_error
        assert estimate.confidence_interval[1]-estimate.confidence_interval[0] == pytest.approx(
            3.91992796908*estimate.standard_error,
        )
    assert 0 < m.survival_probability < 1
    assert m.observations == 60_000


def two_date_reference(direction, call):
    """Integrate the two independent Gaussian increments on payoff support."""
    t, first, rate, dividend, vol, strike = 1., .32, .045, .015, .27, 100.
    level = 89. if direction == "down" else 121.
    b, k = log(level/100), log(strike/100)
    mu = rate-dividend-.5*vol*vol
    w1, w2 = vol*sqrt(first), vol*sqrt(t-first)
    b1 = (b-mu*first)/w1
    left, right = (b1, 12.) if direction == "down" else (-12., b1)
    lo = max(b if direction == "down" else -np.inf, k if call else -np.inf)
    hi = min(b if direction == "up" else np.inf, k if not call else np.inf)

    def first_integrand(z):
        centered = mu*t+w1*z
        a, c = max(-12., (lo-centered)/w2), min(12., (hi-centered)/w2)
        if a >= c:
            return 0.

        def second_integrand(y):
            terminal = 100*exp(centered+w2*y)
            return abs(terminal-strike)*exp(-.5*y*y)

        inner, _ = quad(second_integrand, a, c, epsabs=1e-10, epsrel=1e-10)
        return inner*exp(-.5*z*z)

    integral, _ = quad(first_integrand, left, right, epsabs=1e-8, epsrel=1e-9)
    return exp(-rate*t)*integral/(2*pi)


@pytest.mark.parametrize("direction,call", list(product(["down","up"], [True,False])))
def test_discrete_irregular_schedule_against_quadrature(direction, call):
    level = 89. if direction == "down" else 121.
    args = 100, 100, 1., .045, .015, .27, level, call
    m = barrier_mc(*args, direction=direction, monitoring_times=[.32,1.], paths=240_000, seed=73)
    reference = two_date_reference(direction,call)
    assert abs(m.knock_out.value-reference) < 5*m.knock_out.standard_error
    vanilla = price(Contract(*args[:6], call))
    assert abs(m.knock_in.value-(vanilla-reference)) < 5*m.knock_in.standard_error
    assert m.monitoring == "discrete" and m.monitoring_dates == 2
    continuous = continuous_barrier_price(*args, direction=direction)
    assert reference > continuous.knock_out


def test_published_broadie_glasserman_kou_case():
    # Table 2.1, 50 future checks, 0.2 years, zero dividend.
    args = 100, 100, .2, .10, 0., .3, 97.
    continuous = continuous_barrier_price(*args)
    assert continuous.knock_out == pytest.approx(3.060, abs=.0006)
    discrete = barrier_mc(*args, monitoring_times=np.linspace(0., .2, 51)[1:], paths=400_000)
    assert abs(discrete.knock_out.value-3.834) <= 5*discrete.knock_out.standard_error+.001


def test_initial_hit_expiry_and_zero_volatility():
    args = 100, 90, 1., .05, .01, .2, 100.
    for d in ("down","up"):
        p = continuous_barrier_price(*args, direction=d)
        m = barrier_mc(*args, direction=d)
        assert p.knock_out == m.knock_out.value == 0
        assert m.knock_in.value == p.vanilla and m.paths == 0
    expired = continuous_barrier_price(100, 90, 0., .05, .01, .2, 95)
    assert expired.knock_out == 10 and expired.knock_in == 0
    deterministic = barrier_mc(100, 90, 1., .05, .01, 0., 103, direction="up", monitoring_times=[.4,1.])
    assert deterministic.knock_in.value > 0 and deterministic.survival_probability == 0.


def test_payoff_support_and_near_touch():
    # A surviving up-and-out stock price cannot reach a strike above its barrier.
    p = continuous_barrier_price(100, 115, 1., .05, .01, .2, 110, direction="up")
    assert p.knock_out == 0 and p.knock_in == p.vanilla
    near = np.nextafter(100., 0.)
    p = continuous_barrier_price(100, 100, 1., .05, .01, .2, near)
    m = barrier_mc(100, 100, 1., .05, .01, .2, near)
    assert 0 < p.knock_out < 1e-12
    assert abs(p.knock_out-m.knock_out.value) < 5*m.knock_out.standard_error
    distant = continuous_barrier_price(100, 100, 1., .05, .01, .2, 15)
    assert 0 < distant.knock_in < 1e-18
    assert distant.knock_out == distant.vanilla


def test_reproducibility_without_antithetics():
    args = 100, 100, 1., .05, .01, .2, 90
    first = barrier_mc(*args, seed=9, antithetic=False, monitoring_times=[.25, .6, 1.])
    again = barrier_mc(*args, seed=9, antithetic=False, monitoring_times=[.25, .6, 1.])
    assert first == again and first.paths == first.observations


@pytest.mark.parametrize("dates", [[], [0.,1.], [.3,.3,1.], [.3,.9], [.3,1.1], [np.nan,1.]])
def test_invalid_monitoring_schedule(dates):
    with pytest.raises(ValueError, match="Monitoring dates"):
        barrier_mc(100, 100, 1., .05, .01, .2, 95, monitoring_times=dates)

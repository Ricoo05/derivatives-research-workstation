"""Lookback checks against published prices, moments and independent quadrature."""
from itertools import product
from math import exp, log, pi, sqrt

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from deriv_workstation.lookback import _bridge_maximum, continuous_lookback_price, lookback_mc


@pytest.mark.parametrize("s,t,r,q,v,call,strike,history,target,tolerance", [
    (120, .5, .10, .06, .30, True, None, 100, 25.3533, .0001),
    (100, .5, .10, 0., .30, False, None, 110, 16.84677, .00001),
    (100, 1., .05, 0., .30, True, None, 100, 23.78844, .00001),
    (100, .5, .10, 0., .20, True, 105, 100, 9.8905, .0001),
    (100, .5, .10, 0., .20, False, 95, 100, 4.4448, .0001),
])
def test_continuous_published_values(s,t,r,q,v,call,strike,history,target,tolerance):
    args = s,t,r,q,v,call
    terms = {"strike":strike,"prior_extremum":history}
    reference = continuous_lookback_price(*args, **terms)
    assert reference == pytest.approx(target, abs=tolerance)
    simulated = lookback_mc(*args, **terms, paths=180_000, seed=73)
    assert abs(simulated.value-reference) < 5*simulated.standard_error
    assert simulated.observations == 90_000
    interval = simulated.confidence_interval
    assert interval[1]-interval[0] == pytest.approx(3.91992796908*simulated.standard_error)


@pytest.mark.parametrize("count,target", [(5,13.29955), (40,15.34459)])
def test_discrete_published_values(count, target):
    # Broadie, Glasserman and Kou, Table 4, predetermined maximum $110.
    dates = np.linspace(0.,.5,count+1)[1:]
    m = lookback_mc(100,.5,.10,0.,.3,False,prior_extremum=110,
                    monitoring_times=dates,paths=320_000,seed=73)
    assert abs(m.value-target) < 5*m.standard_error
    assert m.monitoring == "discrete" and m.monitoring_dates == count


def irregular_two_date_reference(call, strike, history):
    """Integrate two independent Gaussian increments with direct extrema payoffs."""
    s, first, t, r, q, v = 100., .37, 1., .035, .01, .25
    maximum = call == (strike is not None)
    drift = r-q-.5*v*v
    sd1, sd2 = v*sqrt(first),v*sqrt(t-first)
    relevant = max if maximum else min

    def outer(z):
        current = s*exp(drift*first + sd1*z)
        interim = relevant(history,current)
        base = current*exp(drift*(t-first))

        def inner(y):
            terminal = base*exp(sd2*y)
            extreme = relevant(interim,terminal)
            if strike is None:
                payoff = terminal-extreme if call else extreme-terminal
            else:
                payoff = max(0.,(1 if call else -1)*(extreme-strike))
            return payoff*exp(-.5*y*y)

        turning = [log(interim/base)/sd2]
        if strike is not None:
            turning.append(log(strike/base)/sd2)
        points = sorted({z for z in turning if -12<z<12})
        value, _ = quad(inner,-12.,12.,points=points,epsabs=2e-10,epsrel=2e-10)
        return value*exp(-.5*z*z)

    levels = [history] if strike is None else [history,strike]
    turning = [((log(x/s)-drift*first)/sd1) for x in levels]
    points = sorted({z for z in turning if -12<z<12})
    value, _ = quad(outer,-12.,12.,points=points,epsabs=2e-8,epsrel=1e-9)
    return exp(-r*t)*value/(2*pi)


@pytest.mark.parametrize("call,fixed", list(product([True,False],[True,False])))
def test_irregular_discrete_dates_against_quadrature(call, fixed):
    strike = 103. if fixed else None
    history = 107. if call == fixed else 93.
    args = 100.,1.,.035,.01,.25,call
    m = lookback_mc(*args,strike=strike,prior_extremum=history,
                    monitoring_times=[.37,1.],paths=240_000,seed=83)
    target = irregular_two_date_reference(call,strike,history)
    assert abs(m.value-target) < 5*m.standard_error
    assert target < continuous_lookback_price(*args,strike=strike,prior_extremum=history)


def test_bridge_inverse_and_driftless_extremum_mean():
    terminals = np.array([-10.,-.3,0.,.6,20.])
    u = np.array([.02,.30,.5,.8,.99])
    w = .25
    maximum = _bridge_maximum(terminals,w,-np.log1p(-u))
    np.testing.assert_allclose(
        -np.expm1(-2*maximum*(maximum-terminals)/w**2), u, rtol=0,atol=2e-13,
    )
    # With zero log drift the maximum of the log process is half-normal.
    expected = 100*2*exp(w*w/2)*ndtr(w)
    m = lookback_mc(100,1.,.5*w*w,0.,w,strike=100.,paths=200_000)
    price_from_moment = exp(-.5*w*w)*(expected-100)
    assert abs(m.value-price_from_moment) < 5*m.standard_error
    assert m.mean_extremum == pytest.approx(expected,abs=.15)


def test_zero_carry_near_zero_vol_and_deterministic_limits():
    v = 1e-10
    exact_limit = 100*exp(-.05)*v*sqrt(2/pi)
    for call in (True,False):
        value = continuous_lookback_price(100,1.,.05,.05,v,call)
        assert value == pytest.approx(exact_limit,rel=2e-9)
    # A strong positive drift and vanishing variance leave an exponential
    # excursion of mean sigma²/(2*carry) in the reversed stock measure.
    thin = continuous_lookback_price(100,1.,.25,0.,1e-8,False)
    assert thin == pytest.approx(100*1e-16/.5,rel=1e-6)
    rising = continuous_lookback_price(100,1.,.25,0.,1e-8,True)
    assert rising == pytest.approx(100*(1-exp(-.25)),abs=1e-10)
    expiry = lookback_mc(100,0.,.05,0.,.2,prior_extremum=80)
    assert expiry.value == pytest.approx(20.) and expiry.paths == 0
    deterministic = lookback_mc(100,1.,.06,0.,0.,False,prior_extremum=110,monitoring_times=[.4,1.])
    assert deterministic.value == pytest.approx(exp(-.06)*110-100)
    assert deterministic.mean_extremum == pytest.approx(110.)


def test_rejects_bad_history_strike_and_dates():
    args = (100,1.,.05,.01,.2)
    with pytest.raises(ValueError,match="appropriate side"):
        lookback_mc(*args,prior_extremum=110)
    with pytest.raises(ValueError,match="positive"):
        continuous_lookback_price(*args,strike=0.)
    with pytest.raises(ValueError,match="Monitoring dates"):
        lookback_mc(*args,monitoring_times=[.5,.9])


def test_reproducibility_and_nonantithetic_estimate():
    args = (100,1.,.05,.01,.2)
    first = lookback_mc(*args,paths=1024,seed=8,antithetic=False)
    assert first == lookback_mc(*args,paths=1024,seed=8,antithetic=False)
    assert first.paths == first.observations == 1024

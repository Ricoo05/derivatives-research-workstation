"""Independent Heston reference and regressions for numerical model risk."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from deriv_workstation import Contract, price
from deriv_workstation.analytics import implied_vol
from deriv_workstation.heston import calibrate, heston_calls, surface


def cosine_puts(spot, strikes, years, rate, dividend, params, modes):
    """COS expansion of put payoffs using a numerically integrated affine Riccati ODE."""
    kappa, theta, xi, rho, v0 = params
    left, right = -5., 5.
    u = np.arange(modes)*np.pi/(right-left)
    forward = spot*np.exp((rate-dividend)*years)

    def rhs(_, state):
        variance_term = state[:modes]
        derivative = (.5*xi**2*variance_term**2 + (1j*u*rho*xi-kappa)*variance_term
                      - .5*(u**2+1j*u))
        return np.r_[derivative, kappa*theta*variance_term]

    ode = solve_ivp(rhs, (0.,years), np.zeros(2*modes, dtype=complex),
                    method="DOP853", atol=2e-12, rtol=2e-10)
    assert ode.success
    b, a = np.split(ode.y[:,-1], 2)
    spectral = np.exp(a+b*v0-1j*u*left).real
    spectral[0] *= .5
    values = []
    for strike in strikes:
        boundary = np.log(strike/forward)
        phase = u*(boundary-left)
        # Integrate (K-F exp(x))*cos(u*(x-left)) on the payoff support.
        const = (boundary-left)*np.sinc(phase/np.pi)
        exponential = (np.exp(boundary)*(np.cos(phase)+u*np.sin(phase))-np.exp(left))/(1+u*u)
        coefficient = 2*(strike*const-forward*exponential)/(right-left)
        values.append(np.exp(-rate*years)*np.dot(spectral,coefficient))
    return np.asarray(values)


@pytest.mark.parametrize("years", [.25, 1., 2.])
def test_heston_against_riccati_and_cosine_payoffs(years):
    strikes = np.array([80.,95.,110.,125.])
    params = [2.,.04,.35,-.65,.05]
    inputs = (100.,strikes,years,.035,.012,params)
    puts = cosine_puts(*inputs, 512)
    assert np.max(abs(puts-cosine_puts(*inputs, 384))) < 4e-7
    oracle = puts + 100*np.exp(-.012*years)-strikes*np.exp(-.035*years)
    assert np.max(abs(oracle-heston_calls(*inputs))) < 5e-7


@pytest.mark.parametrize("strike,call", [(200.,True),(50.,False)])
@pytest.mark.parametrize("method", ["newton","bisection","brent"])
def test_tiny_time_value_inversion(strike,call,method):
    premium=price(Contract(100,strike,.05,0,0,.35,call))
    assert 0 < premium < 1e-17
    assert abs(implied_vol(premium,100,strike,.05,0,0,call,method)-.35)<1e-11


def test_calibration_inputs_and_grid_coverage():
    params = [2,.04,.35,-.65,.05]
    with pytest.raises(ValueError,match="independent quotes"):
        calibrate(100,[100],[1],0,0,[[7]],params)
    with pytest.raises(ValueError,match="price bounds"):
        calibrate(100,[80,90,100,110,120],[1],0,0,[[110]*5],params)
    with pytest.raises(ValueError,match="strictly increasing"):
        surface(100,[105,100],[1],0,0,params)
    result=surface(100,[99,100,101],[.5,1],.08,0,params)
    assert result["violations"]["calendar"] is None


def test_calibration_holdout_with_independent_quotes():
    params=[2.,.04,.35,-.65,.05]
    def independent_calls(strikes,t):
        puts=cosine_puts(100,strikes,t,.035,.012,params,512)
        return puts+100*np.exp(-.012*t)-strikes*np.exp(-.035*t)
    strikes=np.array([80.,95.,110.,125.])
    tenors=[.25,1.,2.]
    quotes=[independent_calls(strikes,t) for t in tenors]
    fit=calibrate(100,strikes,tenors,.035,.012,quotes,[1.5,.06,.4,-.4,.035])
    assert fit["success"] and fit["rank"]==5 and fit["evaluations"]>1
    test_strikes=np.array([88.,100.,118.])
    predicted=heston_calls(100,test_strikes,.7,.035,.012,fit["parameters"])
    assert np.max(abs(predicted-independent_calls(test_strikes,.7))) < 5e-7


def test_atm_price_scaling_and_small_volatility():
    small=price(Contract(100,100,1,0,0,1e-18,True))
    assert abs(small/(1e-16/np.sqrt(2*np.pi))-1)<1e-14
    scaled=price(Contract(1e-200,1e-200,1,0,0,.2,True))
    assert abs(scaled/1e-200-.07965567455405796)<1e-14

from math import exp, sqrt

import numpy as np
import pytest
from scipy.stats import norm

from deriv_workstation import Contract, price
from deriv_workstation.backtesting import portfolio_backtest
from deriv_workstation.risk import tail, var_backtest


BOOK = [
    dict(strike=100., years=.75, call=True, quantity=-2.),
    dict(strike=90., years=1.1, call=False, quantity=3.),
]


def test_first_forecast_uses_independent_full_repricing_and_prior_returns():
    returns = np.array([-.03, .015, .02, -.011, .035, -.012, .025])
    confidence, seed, window, n = .8, 432, 4, 256
    s, r, q, vol = 100., .03, .01, .22
    result = portfolio_backtest(s, r, q, vol, BOOK, returns, window=window, confidence=confidence,
                                samples=n, seed=seed)
    at_open = s*exp(np.sum(returns[:window]))
    sigma = sqrt(np.mean(returns[:window]**2))

    def value(spot, age):
        return sum(x["quantity"]*price(Contract(spot, x["strike"], x["years"]-age,
                                               r, q, vol, x["call"])) for x in BOOK)

    current = value(at_open, 0.)
    age = 1/252
    sigma_draws = sigma*np.random.default_rng(seed).standard_normal(n)
    for name, shocks in (("historical", returns[:window]), ("monte_carlo", sigma_draws)):
        scenarios = [current - value(at_open*exp(move), age) for move in shocks]
        var, es = tail(scenarios, confidence)
        assert result["methods"][name]["var"][0] == pytest.approx(var, abs=2e-12)
        assert result["methods"][name]["es"][0] == pytest.approx(es, abs=2e-12)
    assert result["losses"][0] == pytest.approx(current-value(at_open*exp(returns[window]), age), abs=2e-12)

    bump = .02
    value0 = value(at_open, age)
    delta = (value(at_open+bump, age)-value(at_open-bump, age))/(2*bump)
    gamma = (value(at_open+bump, age)-2*value0+value(at_open-bump, age))/bump**2
    scenarios = current-value0 - delta*at_open*np.expm1(sigma_draws) - .5*gamma*(at_open*np.expm1(sigma_draws))**2
    assert result["methods"]["delta_gamma"]["var"][0] == pytest.approx(tail(scenarios, confidence)[0], abs=1e-7)
    assert result["methods"]["delta_normal"]["var"][0] == pytest.approx(
        current-value0+abs(delta*at_open)*sigma*norm.ppf(confidence), abs=1e-7,
    )


def test_future_shocks_change_realization_only_until_next_forecast():
    returns = np.random.default_rng(13).normal(0., .015, 34)
    start = 20
    modified = returns.copy()
    modified[start+2:] += .075
    parameters = dict(window=start, samples=128, confidence=.9, decay=.90)
    original = portfolio_backtest(100., .03, .01, .22, BOOK, returns, **parameters)
    stressed = portfolio_backtest(100., .03, .01, .22, BOOK, modified, **parameters)
    assert original["losses"][:2] == stressed["losses"][:2]
    assert original["losses"][2] != stressed["losses"][2]
    for name, forecast in original["methods"].items():
        assert forecast["var"][:3] == stressed["methods"][name]["var"][:3]
        assert forecast["es"][:3] == stressed["methods"][name]["es"][:3]
        assert forecast["var"][3] != stressed["methods"][name]["var"][3]
        assert forecast["coverage"] == var_backtest(original["losses"], forecast["var"], .9)
        assert all(es >= var-1e-12 for var, es in zip(forecast["var"], forecast["es"], strict=True))
    ewma_var = original["daily_volatility"][0]**2
    assert original["daily_volatility"][1]**2 == pytest.approx(.9*ewma_var + .1*returns[start]**2)


def test_zero_returns_reproduce_time_decay_with_no_exceptions():
    result = portfolio_backtest(100., .03, .01, .22, BOOK, np.zeros(12), window=5, samples=128)
    for model in result["methods"].values():
        assert model["var"] == pytest.approx(result["losses"], abs=1e-12)
        assert model["es"] == pytest.approx(result["losses"], abs=1e-12)
        # A numerical tie should not become an exception when the option price is rounded by two evaluators.
        assert model["coverage"]["exceptions"] == 0


def test_backtest_validates_training_window_and_maturity():
    with pytest.raises(ValueError, match="three test days"):
        portfolio_backtest(100., .03, .01, .22, BOOK, np.zeros(9), window=7)
    with pytest.raises(ValueError, match="one business day"):
        portfolio_backtest(100., .03, .01, .22, [{**BOOK[0], "years": 1/252}], np.zeros(9), window=5)

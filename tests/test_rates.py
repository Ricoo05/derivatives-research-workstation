"""Curve bootstrapping, bonds, swaps and caps."""
import os
from math import exp

import numpy as np
import pytest

try:
    import QuantLib as ql
except ImportError:
    if os.environ.get("DERIVWS_REQUIRE_QUANTLIB") == "1":
        raise
    ql = None

from deriv_workstation.rates import (Curve, Deposit, Swap, bachelier, black76, bond_price, bond_risk, bond_yield,
                              bootstrap, cap_price, flat_curve, key_rate_dv01, par_swap_rate, swap_value)

QUOTES = [Deposit(.25, .031), Deposit(.5, .033), Swap(1, .035), Swap(2, .037, 2), Swap(3, .038, 2),
          Swap(5, .039), Swap(7, .0395), Swap(10, .04)]


def test_bootstrap_reprices_every_instrument():
    curve = bootstrap(QUOTES)
    for item in QUOTES:
        if isinstance(item, Swap):
            assert par_swap_rate(curve, item.maturity, item.frequency) == pytest.approx(item.rate, abs=1e-12)
            assert abs(swap_value(curve, item.maturity, item.rate, item.frequency)) < 1e-12
        else:
            assert curve.discount(item.maturity) == pytest.approx(1/(1 + item.rate*item.maturity), rel=1e-14)
    assert np.all(np.diff(curve.discount(np.linspace(0, 12, 200))) < 0)


def test_flat_curve_identities():
    rate = .045
    curve = flat_curve(rate)
    assert curve.zero(7.3) == pytest.approx(rate, abs=1e-13)
    # Annual par swap rate on a flat continuous curve equals the annually compounded rate.
    assert par_swap_rate(curve, 10) == pytest.approx(exp(rate) - 1, abs=1e-12)
    assert curve.forward(2, 2.5) == pytest.approx((exp(rate*.5) - 1)/.5, abs=1e-13)
    assert curve.shifted(.01).zero(3) == pytest.approx(rate + .01, abs=1e-13)


def test_extrapolation_keeps_last_forward():
    curve = Curve((1., 2.), (exp(-.03), exp(-.07)))
    assert curve.forward(5, 6) == pytest.approx(exp(.04) - 1, abs=1e-13)
    assert curve.discount(0.) == 1.


@pytest.mark.parametrize("ytm", [-.005, .02, .08])
def test_bond_yield_round_trip_and_duration(ytm):
    risk = bond_risk(9.75, .05, ytm)
    assert bond_yield(risk["price"], 9.75, .05) == pytest.approx(ytm, abs=1e-12)
    h = 1e-6
    up, down = (bond_risk(9.75, .05, ytm + s)["price"] for s in (h, -h))
    assert risk["modified_duration"] == pytest.approx(-(up - down)/(2*h)/risk["price"], rel=1e-7)
    assert risk["convexity"] == pytest.approx((up - 2*risk["price"] + down)/(h*h)/risk["price"], rel=1e-4)


def test_bond_on_flat_curve_matches_yield_pricing():
    # A continuous rate r equals a semiannual yield of 2(exp(r/2) - 1).
    rate = .04
    price = bond_price(flat_curve(rate), 6, .05)
    assert price == pytest.approx(bond_risk(6, .05, 2*(exp(rate/2) - 1))["price"], rel=1e-13)
    par = 2*(exp(rate/2) - 1)
    assert bond_price(flat_curve(rate), 6, par) == pytest.approx(100, rel=1e-12)


def test_key_rate_dv01_sums_to_parallel_risk():
    swap = lambda c: swap_value(c, 10, .04, notional=1e6)
    keys = key_rate_dv01(QUOTES, swap)
    # A par 10-year swap's quote risk sits in the 10-year bucket only.
    assert abs(keys[-1]["dv01"]) > 100
    assert max(abs(k["dv01"]) for k in keys[:-1]) < 1e-6*abs(keys[-1]["dv01"])
    bond = lambda c: bond_price(c, 4, .045)
    total = sum(k["dv01"] for k in key_rate_dv01(QUOTES, bond))
    assert total < 0


@pytest.mark.parametrize("model", ["black", "normal"])
def test_cap_floor_parity(model):
    curve = bootstrap(QUOTES)
    vol = .25 if model == "black" else .009
    cap = cap_price(curve, 5, .04, vol, model=model)
    floor = cap_price(curve, 5, .04, vol, model=model, floor=True)
    swaplets = sum((c["forward"] - .04)*(c["end"] - c["start"])*curve.discount(c["end"]) for c in cap["caplets"])
    assert cap["value"] - floor["value"] == pytest.approx(swaplets, abs=1e-14)
    assert len(cap["caplets"]) == 19


def test_normal_model_handles_negative_rates_and_black_rejects_them():
    assert bachelier(-.002, -.001, 1, .005) > 0
    with pytest.raises(ValueError, match="normal model"):
        black76(-.002, .001, 1, .2)


def test_validation():
    with pytest.raises(ValueError):
        Curve((1., 1.), (.9, .8))
    with pytest.raises(ValueError):
        bootstrap([Deposit(1, .02), Swap(1, .03)])
    with pytest.raises(ValueError):
        cap_price(flat_curve(.03), 2, .03, .2, frequency=3)


@pytest.mark.skipif(ql is None, reason="QuantLib not installed")
@pytest.mark.parametrize("strike", [.02, .035, .05])
@pytest.mark.parametrize("call", [True, False])
def test_black_and_bachelier_match_quantlib(strike, call):
    kind = ql.Option.Call if call else ql.Option.Put
    forward, t, discount = .035, 2.5, .91
    assert black76(forward, strike, t, .3, discount, call) == pytest.approx(
        ql.blackFormula(kind, strike, forward, .3*t**.5, discount), abs=1e-14)
    assert bachelier(forward, strike, t, .008, discount, call) == pytest.approx(
        ql.bachelierBlackFormula(kind, strike, forward, .008*t**.5, discount), abs=1e-14)

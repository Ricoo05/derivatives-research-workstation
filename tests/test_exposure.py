"""Hull-White and FX exposure simulation, profiles and wrong-way CVA."""
import numpy as np
import pytest
from scipy import integrate

from deriv_workstation.credit import HazardCurve
from deriv_workstation.exposure import (HullWhite, cva_wrong_way, fx_forward_discounted_ee, fx_forward_values,
                                 jamshidian_payer_swaption, payer_swap_values, profile)
from deriv_workstation.rates import Deposit, Swap, bootstrap

CURVE = bootstrap([Deposit(.5, .033), Swap(1, .035), Swap(2, .037), Swap(5, .039), Swap(10, .04)])
MODEL = HullWhite(CURVE, .05, .01)
TIMES = np.round(np.arange(0, 5.0001, .25), 10)


@pytest.fixture(scope="module")
def rates_paths():
    return MODEL.simulate(TIMES, 200_000, seed=7)


def within(samples, target, sigmas=4.5):
    return abs(samples.mean() - target) <= sigmas*samples.std(ddof=1)/np.sqrt(samples.size)


def test_hull_white_martingales(rates_paths):
    x, discount, _ = rates_paths
    for i in (4, 12, 20):
        t = TIMES[i]
        assert within(discount[i], CURVE.discount(t))
        assert within(discount[i]*MODEL.zero_bond(t, 8., x[i]), CURVE.discount(8.))
    assert np.allclose(MODEL.zero_bond(0., 3., np.zeros(1)), CURVE.discount(3.), rtol=1e-14)


def test_jamshidian_matches_forward_measure_quadrature():
    t, a, s = 2., MODEL.a, MODEL.sigma
    variance = s*s*(1 - np.exp(-2*a*t))/(2*a)
    mean = -(s*s/(a*a))*(1 - np.exp(-a*t)) + (s*s/(2*a*a))*(1 - np.exp(-2*a*t))

    def payoff(z):
        x = np.array([mean + np.sqrt(variance)*z])
        bonds = sum(c*MODEL.zero_bond(t, T, x)[0] for c, T in zip((.039, .039, 1.039), (3, 4, 5)))
        return max(1 - bonds, 0)*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    expected = integrate.quad(payoff, -12, 12, limit=400)[0]*CURVE.discount(t)
    assert jamshidian_payer_swaption(MODEL, t, 5, .039) == pytest.approx(expected, rel=1e-8)


def test_swap_discounted_exposure_equals_swaptions_at_resets(rates_paths):
    x, discount, _ = rates_paths
    values = payer_swap_values(MODEL, TIMES, x, 5, .039, 1, 1e6)
    assert abs(values[0, 0] - 1e6*(1 - .039*sum(CURVE.discount(k) for k in range(1, 6)) - CURVE.discount(5))) < 1e-6
    for t in (1, 2, 3, 4):
        i = int(t/.25)
        assert within(discount[i]*np.maximum(values[i], 0), jamshidian_payer_swaption(MODEL, t, 5, .039, 1, 1e6))
    assert np.all(values[-1] == 0)
    with pytest.raises(ValueError, match="reset"):
        payer_swap_values(MODEL, np.array([0, .3, .7, 2.]), x[:4], 2, .039)


def test_fx_forward_exposure_and_profile():
    values, discount, brownian = fx_forward_values(1., 1.05, 5, .035, .02, .1, TIMES, 200_000, seed=4, notional=1e6)
    for i in (2, 8, 16):
        expected = fx_forward_discounted_ee(1., 1.05, 5, .035, .02, .1, TIMES[i], 1e6)
        assert within(discount[i]*np.maximum(values[i], 0), expected)
    stats = profile(TIMES, values, discount)
    assert len(stats["ee"]) == TIMES.size and stats["pfe"][8] > stats["ee"][8] > 0
    assert stats["epe"] > 0 and stats["effective_epe_1y"] >= stats["ee"][1]
    assert all(e <= 0 for e in stats["ene"])


def test_wrong_way_cva_is_ordered_and_unbiased_at_zero_correlation():
    credit = HazardCurve((5.,), (.03,))
    differences, ordered = [], []
    for seed in range(4):
        values, discount, brownian = fx_forward_values(1., 1.05, 5, .035, .02, .1, TIMES, 60_000, seed=10 + seed,
                                                       notional=1e6)
        results = [cva_wrong_way(TIMES, values, discount, brownian, credit, .4, rho, seed=500 + seed)
                   for rho in (-.6, 0., .6)]
        differences.append(results[1]["cva"] - results[1]["independent_cva"])
        ordered.append(results[0]["cva"] < results[1]["cva"] < results[2]["cva"])
    differences = np.array(differences)
    assert all(ordered)
    assert abs(differences.mean()) <= 4.5*differences.std(ddof=1)/np.sqrt(differences.size) + 1e-9
    with pytest.raises(ValueError):
        cva_wrong_way(TIMES, values, discount, brownian, credit, rho=1.5)


def test_validation():
    with pytest.raises(ValueError):
        HullWhite(CURVE, 0., .01)
    with pytest.raises(ValueError):
        MODEL.simulate([.1, .2], 10)
    with pytest.raises(ValueError):
        MODEL.zero_bond(2., 1., np.zeros(1))

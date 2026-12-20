"""Hazard curves, CDS legs, bootstrapping and CVA."""
from math import exp

import numpy as np
import pytest
from scipy.integrate import quad

from deriv_workstation.credit import HazardCurve, bootstrap_hazards, cds_legs, cds_value, cva
from deriv_workstation.rates import Curve, flat_curve

R, LAM, REC = .03, .02, .4


def test_flat_protection_leg_matches_closed_form():
    k = R + LAM
    for t in (1., 3.7, 10.):
        legs = cds_legs(flat_curve(R), HazardCurve((t,), (LAM,)), t, REC)
        assert legs["protection"] == pytest.approx((1 - REC)*LAM/k*(1 - exp(-k*t)), rel=1e-13)


def test_risky_annuity_matches_independent_quadrature():
    discount = Curve((1., 3., 7.), (exp(-.02), exp(-.075), exp(-.2)))
    credit = HazardCurve((2., 5.), (.01, .035))
    legs = cds_legs(discount, credit, 6.5, REC, 4)
    density = lambda t: discount.discount(t)*credit.survival(t)*credit.hazard(t)
    expected = protection = 0.
    for i in range(26):
        a, b = 6.5 - .25*(26 - i), 6.5 - .25*(25 - i)
        a = max(a, 0)
        expected += (b - a)*discount.discount(b)*credit.survival(b)
        expected += quad(lambda t: (t - a)*density(t), a, b, points=[1, 2, 3, 5], epsabs=1e-15)[0]
        protection += quad(density, a, b, points=[1, 2, 3, 5], epsabs=1e-15)[0]
    assert legs["risky_annuity"] == pytest.approx(expected, rel=1e-11)
    assert legs["protection"] == pytest.approx((1 - REC)*protection, rel=1e-11)


@pytest.mark.parametrize("frequency", [4, 12])
def test_credit_triangle_with_payment_lag(frequency):
    # Paying premium at period end, with accrual on default, gives an annuity
    # of about the continuous one times (1 - r tau/2), so s = lambda(1-R)/(1 - r tau/2).
    legs = cds_legs(flat_curve(R), HazardCurve((5.,), (LAM,)), 5, REC, frequency)
    assert legs["par_spread"] == pytest.approx(LAM*(1 - REC)/(1 - R/(2*frequency)), rel=2e-5)
    assert cds_legs(flat_curve(0.), HazardCurve((5.,), (LAM,)), 5, REC, frequency)["par_spread"] == \
        pytest.approx(LAM*(1 - REC), rel=1e-12)


def test_bootstrap_reprices_spread_quotes():
    discount = flat_curve(.035)
    quotes = [(1, .006), (3, .009), (5, .012), (7, .0135), (10, .015)]
    credit = bootstrap_hazards(discount, quotes, REC)
    for maturity, spread in quotes:
        assert cds_legs(discount, credit, maturity, REC)["par_spread"] == pytest.approx(spread, abs=1e-13)
        assert abs(cds_value(discount, credit, maturity, spread)) < 1e-13
    assert all(h > 0 for h in credit.hazards)
    assert np.all(np.diff(credit.survival(np.linspace(0, 12, 50))) < 0)
    # Buying protection below the par spread has positive value.
    assert cds_value(discount, credit, 5, .010) > 0


def test_constant_exposure_cva_matches_closed_form():
    k = R + LAM
    times = np.linspace(0, 5, 21)
    result = cva(flat_curve(R), HazardCurve((5.,), (LAM,)), times, np.full(21, 1e6), REC)
    assert result["cva"] == pytest.approx((1 - REC)*1e6*LAM/k*(1 - exp(-k*5)), rel=1e-12)
    assert len(result["contributions"]) == 20


def test_validation():
    with pytest.raises(ValueError):
        HazardCurve((1., .5), (.01, .02))
    with pytest.raises(ValueError):
        bootstrap_hazards(flat_curve(.03), [(1, .01), (1, .02)])
    with pytest.raises(ValueError):
        cds_legs(flat_curve(.03), HazardCurve((1.,), (.01,)), 1, recovery=1.)
    with pytest.raises(ValueError):
        cva(flat_curve(.03), HazardCurve((1.,), (.01,)), [0, 1], [-1, 1])

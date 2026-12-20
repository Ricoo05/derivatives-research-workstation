import numpy as np
import pytest

from deriv_workstation import Contract, price
from deriv_workstation.lsm import _train, longstaff_schwartz
from test_american_pde import CASES, tree_price


PUBLISHED_PUT = (36, 40, 1, .06, 0., .20, False)


@pytest.mark.parametrize("args", [PUBLISHED_PUT, *CASES])
def test_value_against_aligned_tree(args):
    target = tree_price(*args, 4000, 50)
    assert abs(target - tree_price(*args, 5000, 50)) < .0003
    result = longstaff_schwartz(*args)
    assert result.method == "longstaff_schwartz"
    assert result.training_paths == 32768 and result.valuation_paths == 65536
    assert result.fitted_dates == 49 and 0 < result.early_exercise_fraction < 1
    assert 0 < result.standard_error < result.raw_standard_error
    lower, upper = result.confidence_interval
    assert upper - lower == pytest.approx(3.919927969 * result.standard_error)
    # A fixed-seed check with headroom for sampling and policy approximation.
    assert abs(result.value - target) < 3 * result.standard_error + .02
    if args == PUBLISHED_PUT:
        # Longstaff and Schwartz (2001), table 1, finite-difference column.
        assert result.value == pytest.approx(4.478, abs=.03)


def test_backward_cash_flows_keep_one_payment_per_path():
    # At the first date, continuation is known because every path pays 10
    # at expiry, with D(0,t1)=0.9 and D(0,T)=0.8.
    earlier_spots = np.arange(80., 100.)
    spots = np.stack((earlier_spots, np.full(20, 90.)))
    discounts = np.array([.9, .8])
    payoff = lambda spot: np.maximum(100 - spot, 0.)
    floors = [lambda observed: np.full_like(observed, 8 / .9)]
    policy, cash, terminal = _train(spots, discounts, payoff, floors)
    assert policy[0] is not None
    np.testing.assert_allclose(terminal, 8.)
    np.testing.assert_allclose(cash, np.maximum(8., .9 * payoff(earlier_spots)))


def test_holdout_size_does_not_change_training():
    args = CASES[0]
    first = longstaff_schwartz(*args, valuation_paths=8192)
    second = longstaff_schwartz(*args, valuation_paths=65536)
    assert first == longstaff_schwartz(*args, valuation_paths=8192)
    assert second.control_coefficient == first.control_coefficient
    assert second.fitted_dates == first.fitted_dates
    assert second.value != first.value
    assert .30 < second.standard_error / first.standard_error < .40


def test_exact_cases_and_time_zero_policy():
    call = (100, 100, 1, .05, 0., .20, True)
    result = longstaff_schwartz(*call)
    assert result.value == price(Contract(*call))
    assert result.standard_error == result.training_paths == result.valuation_paths == 0
    put = longstaff_schwartz(40, 100, 1, .06, 0, .2, False)
    assert put.value == 60 and put.method == "immediate_exercise"
    assert put.early_exercise_fraction == 1 and put.valuation_paths == 0
    expired = longstaff_schwartz(120, 100, 0, .1, .01, .25)
    assert expired.value == 20 and expired.method == "expired"
    # For r = 2q and zero vol, the discounted payoff is S*x - K*x^2.
    # On the two-interval grid the interior date is 15 years.
    x = np.exp(-.04 * 15)
    deterministic = longstaff_schwartz(105, 100, 30, .08, .04, 0, steps=2)
    assert deterministic.value == pytest.approx(105 * x - 100 * x**2)
    assert deterministic.early_exercise_fraction == 1


def test_sparse_payoff_omits_interval():
    result = longstaff_schwartz(1, 100, .1, .03, .01, .2, steps=8, training_paths=128, valuation_paths=128)
    assert result.positive_payoffs == result.fitted_dates == 0
    assert result.confidence_interval is None


@pytest.mark.parametrize("settings", [
    {"training_paths": 1}, {"valuation_paths": 31}, {"steps": 513}, {"steps": 5.}, {"seed": -1},
    {"training_paths": 320001},
])
def test_rejects_invalid_workloads(settings):
    with pytest.raises(ValueError):
        longstaff_schwartz(*PUBLISHED_PUT, **settings)

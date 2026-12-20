"""Independent binomial, analytical and discrete-obstacle checks for American exercise."""
import numpy as np
import pytest

from deriv_workstation import Contract, price
from deriv_workstation.pde import american_pde, _obstacle_step


def tree_price(s, k, t, r, q, v, call, levels, exercise_steps=None):
    """Cox–Ross–Rubinstein rollback on an aligned exercise schedule."""
    exercise_steps = levels if exercise_steps is None else exercise_steps
    assert levels % exercise_steps == 0
    stride = levels // exercise_steps
    dt = t / levels
    jump = v * np.sqrt(dt)
    prob_up = np.expm1((r - q) * dt + jump) / np.expm1(2 * jump)
    assert 0 < prob_up < 1
    sign = 1 if call else -1
    spots = s * np.exp((2 * np.arange(levels + 1) - levels) * jump)
    values = np.maximum(sign * (spots - k), 0)
    disc = np.exp(-r * dt)
    up = np.exp(jump)
    for step in range(levels - 1, -1, -1):
        spots = spots[:-1] * up
        hold = disc * ((1 - prob_up) * values[:-1] + prob_up * values[1:])
        values = np.maximum(hold, sign * (spots - k)) if step % stride == 0 else hold
    return float(values[0])


CASES = [
    (100, 100, 1, .05, 0., .20, False),
    (100, 100, 1, .03, .08, .25, True),
    (110, 100, 1, -.02, 0., .20, True),
]


@pytest.mark.parametrize("args", CASES)
def test_tree_refinement(args):
    def reference(levels):
        return (tree_price(*args, levels) + tree_price(*args, levels + 1)) / 2

    target = reference(4096)
    assert abs(target - reference(2048)) < .001
    errors = [abs(american_pde(*args, n=size, steps=size) - target) for size in (100, 200, 400, 800)]
    assert all(fine < coarse for coarse, fine in zip(errors, errors[1:]))
    assert errors[2] < .01 and errors[3] < .005


def test_non_dividend_call():
    args = (100, 100, 1, .05, 0., .20, True)
    assert american_pde(*args) == pytest.approx(price(Contract(*args)), abs=.01)


def test_published_early_exercise_premium():
    # QuantLib testQdEngineStandardExample, fixed-point equation B.
    args = (100, 95, 1, .075, .05, .25, False)
    premium = american_pde(*args, n=800, steps=800) - price(Contract(*args))
    assert premium == pytest.approx(.2386596962737606, abs=.005)


@pytest.mark.parametrize("s,r,q,call,expected", [(40, .06, 0., False, 60), (200, .01, .10, True, 100)])
def test_immediate_exercise(s, r, q, call, expected):
    assert american_pde(s, 100, 1, r, q, .20, call) == pytest.approx(expected, abs=1e-11)


def test_deterministic_interior_exercise():
    # For r = 2q the discounted call payoff is S*x - K*x^2 with x = exp(-q*t).
    # Its maximum S^2/(4K) is attained within this thirty-year horizon.
    assert american_pde(105, 100, 30, .08, .04, 0) == pytest.approx(105**2 / 400, abs=1e-12)
    assert american_pde(70, 100, 0, .08, .04, .2, False) == 30
    assert american_pde(100, 100, 1, -.02, 0, 0, False) == pytest.approx(100 * np.expm1(.02))


def test_coupled_exercise_constraint():
    band = np.array([[0., -.5, -.5], [2., 2., 2.], [-.5, -.5, 0.]])
    payoff = np.array([0., 2., 0.])
    result = _obstacle_step(band, np.zeros(3), payoff, payoff, 2.)
    np.testing.assert_allclose(result, [.5, 2., .5], atol=1e-12)


def test_grid_rejections():
    with pytest.raises(ValueError, match="drift-dominated"):
        american_pde(100, 100, 1, .1, 0, .01, n=100)
    with pytest.raises(ValueError, match="time grid"):
        american_pde(100, 100, 1, -2, -2, .2, steps=2)
    with pytest.raises(ValueError, match="integers"):
        american_pde(100, 100, 1, .05, 0, .2, n=400.)
    with pytest.raises(ValueError, match="finite"):
        american_pde(100, 100, 1, np.nan, 0, .2)

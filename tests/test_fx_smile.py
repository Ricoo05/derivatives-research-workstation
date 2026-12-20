"""FX smile from ATM, risk reversal and butterfly by vanna-volga."""
import numpy as np
import pytest

from deriv_workstation.fx import CONVENTIONS, delta, garman_kohlhagen, strike_from_delta
from deriv_workstation.fx_smile import FXSmile

ARGS = (1.085, .75, .042, .028)


@pytest.mark.parametrize("convention", CONVENTIONS)
@pytest.mark.parametrize("strangle", ["smile", "market"])
def test_smile_reproduces_pillars(convention, strangle):
    smile = FXSmile(*ARGS, .095, -.012, .0035, convention, strangle)
    (k_put, v_put), (k_atm, v_atm), (k_call, v_call) = smile.pillars
    for strike, vol in smile.pillars:
        assert smile.vol(strike) == pytest.approx(vol, abs=1e-12)
    # Pillar strikes carry their quoted deltas at their own volatilities.
    assert delta(*ARGS[:1], k_call, *ARGS[1:], v_call, True, convention) == pytest.approx(.25, abs=1e-12)
    assert delta(*ARGS[:1], k_put, *ARGS[1:], v_put, False, convention) == pytest.approx(-.25, abs=1e-12)
    # Straddle at the ATM strike is delta neutral.
    total = sum(delta(*ARGS[:1], k_atm, *ARGS[1:], v_atm, call, convention) for call in (True, False))
    assert abs(total) < 1e-12
    # Negative risk reversal: puts richer than calls.
    assert smile.vol(k_put*.98) > smile.vol(k_call*1.02)


@pytest.mark.parametrize("convention", CONVENTIONS)
def test_market_strangle_is_repriced(convention):
    smile = FXSmile(*ARGS, .095, -.012, .0035, convention, "market")
    single = .095 + .0035
    k_call = strike_from_delta(.25, *ARGS, single, True, convention)
    k_put = strike_from_delta(-.25, *ARGS, single, False, convention)
    quoted = (garman_kohlhagen(*ARGS[:1], k_call, *ARGS[1:], single, True)
              + garman_kohlhagen(*ARGS[:1], k_put, *ARGS[1:], single, False))
    assert smile.price(k_call, True) + smile.price(k_put, False) == pytest.approx(quoted, abs=1e-13)
    assert smile.smile_butterfly != pytest.approx(.0035, abs=1e-6)


def test_flat_and_symmetric_limits():
    flat = FXSmile(*ARGS, .095, 0, 0)
    assert all(flat.vol(k) == pytest.approx(.095, abs=1e-12) for k in np.linspace(.95, 1.25, 13))
    # With no risk reversal and forward deltas, the market and smile strangles coincide.
    assert FXSmile(*ARGS, .095, 0, .0035, "forward", "market").smile_butterfly == pytest.approx(.0035, abs=1e-12)


def test_first_order_approximation_is_close_inside_pillars():
    smile = FXSmile(*ARGS, .095, -.012, .0035)
    lo, hi = smile.pillars[0][0], smile.pillars[2][0]
    for strike in np.linspace(lo, hi, 15):
        assert smile.vol(strike) == pytest.approx(smile.first_order_vol(strike), abs=1.5e-3)


def test_put_call_parity_and_validation():
    smile = FXSmile(*ARGS, .095, -.012, .0035)
    for k in (1.0, 1.1, 1.2):
        parity = ARGS[0]*np.exp(-ARGS[3]*ARGS[1]) - k*np.exp(-ARGS[2]*ARGS[1])
        assert smile.price(k, True) - smile.price(k, False) == pytest.approx(parity, abs=1e-14)
    with pytest.raises(ValueError, match="nonpositive"):
        FXSmile(*ARGS, .02, -.08, 0)
    with pytest.raises(ValueError):
        FXSmile(*ARGS, .095, 0, 0, strangle="broker")
    # A concave smile (negative butterfly) gives negative vanna-volga prices far in the wing.
    with pytest.raises(ValueError, match="wings"):
        FXSmile(*ARGS, .095, -.02, -.003).vol(.3)

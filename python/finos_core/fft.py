"""Carr–Madan Fourier inversion of damped European calls and puts."""
from operator import index

import numpy as np
from scipy.interpolate import CubicSpline

from .heston import _forward_cf, _validate_parameters
from .merton import _jump_terms


def bsm_fft(s, strikes, t, r, q, v, call=True, *, n=8192, frequency_step=.0625, damping=1.5):
    """Price a one-dimensional strike grid under Black–Scholes–Merton."""
    if not np.isfinite(v) or v < 0:
        raise ValueError("Volatility must be finite and nonnegative")
    variance = v*v*t

    def characteristic(z):
        return np.exp(-.5*variance*(z*z + 1j*z))

    return _price_fft(s, strikes, t, r, q, call, n, frequency_step, damping, characteristic,
                      deterministic=(v == 0))


def heston_fft(s, strikes, t, r, q, params, call=True, *, n=8192, frequency_step=.0625, damping=1.5):
    """Price a strike grid with Heston, subject to the damping moment existing."""
    _validate_parameters(params)

    def characteristic(z):
        # The first FFT node is zero frequency on the displaced contour.
        power = float(-z[0].imag)
        if t >= _moment_horizon(power, params):
            raise ValueError(f"Heston damping moment of order {power:g} does not exist at this maturity")
        return _forward_cf(z, t, params)

    return _price_fft(s, strikes, t, r, q, call, n, frequency_step, damping, characteristic)


def merton_fft(s, strikes, t, r, q, v, jumps, call=True, *, n=8192, frequency_step=.0625, damping=1.5):
    """Price European Merton calls and puts by damped Fourier inversion."""
    if not np.isfinite(v) or v < 0:
        raise ValueError("Volatility must be finite and nonnegative")
    jump_count, _, compensator, _ = _jump_terms(t, jumps) if np.isfinite(t) and t > 0 else (0., 0., 0., 0.)

    def characteristic(z):
        log_diffusion = -.5*v*v*t*(z*z + 1j*z)
        if jump_count == 0:
            return np.exp(log_diffusion)
        log_jump = 1j*z*jumps.mean_log_jump - .5*jumps.jump_vol**2*z*z
        return np.exp(log_diffusion + jump_count*np.expm1(log_jump) - 1j*z*compensator)

    return _price_fft(s, strikes, t, r, q, call, n, frequency_step, damping, characteristic,
                      deterministic=(v == 0 and jump_count == 0))


def _moment_horizon(power, params):
    """Time to explosion of the real Heston log-moment Riccati equation."""
    kappa, _, xi, rho, _ = params
    linear = rho*xi*power - kappa
    product = xi*xi*power*(power - 1)
    discriminant = linear*linear - product
    if discriminant < 0:
        root = np.sqrt(-discriminant)
        return 2*np.arctan2(root, linear)/root
    if linear <= 0:
        return np.inf
    if discriminant == 0:
        return 2/linear
    root = np.sqrt(discriminant)
    # Rationalize linear - root to avoid cancellation for small nonzero xi.
    return np.log1p((2*root)*(linear + root)/product)/root


def _price_fft(s, strikes, t, r, q, call, n, frequency_step, damping, characteristic, *, deterministic=False):
    strikes = np.atleast_1d(strikes).astype(float)
    if (not np.isfinite([s, t, r, q]).all() or s <= 0 or t < 0 or strikes.ndim != 1
            or not strikes.size or not np.isfinite(strikes).all() or np.any(strikes <= 0)):
        raise ValueError("Require finite inputs, positive spot and strikes, and nonnegative maturity")
    try:
        n = index(n)
    except TypeError as exc:
        raise ValueError("FFT size must be an integer power of two") from exc
    if not 32 <= n <= 2**20 or n & (n-1):
        raise ValueError("FFT size must be a power of two from 32 to 1048576")
    if (not np.isfinite([frequency_step, damping]).all() or frequency_step <= 0
            or damping <= 0 or 1 + damping == 1):
        raise ValueError("Require positive, representable FFT damping and frequency step")

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        prepaid = s*np.exp(-q*t)
        pv_strike = strikes*np.exp(-r*t)
        lower = np.maximum(prepaid - pv_strike if call else pv_strike - prepaid, 0.)
        if not t or deterministic:
            return lower
        # Bound aliasing from the in-the-money tail by the geometric series
        # exp(-damping*period) / (1 - exp(-damping*period)).
        if damping/frequency_step < np.log1p(1e8)/(2*np.pi):
            raise ValueError("In-the-money FFT alias bound is too large. Use a finer frequency step or more damping.")

        # Use log(K/F) and price per unit of prepaid forward. The reciprocal
        # grids are centered on the requested strike range.
        log_strikes = np.log(strikes) - np.log(s) - (r-q)*t
        center = .5*(log_strikes.min() + log_strikes.max())
        spacing = (2*np.pi/n)/frequency_step
        grid = center + (np.arange(n) - n//2)*spacing
        first = np.searchsorted(grid, log_strikes.min(), side="right") - 2
        last = np.searchsorted(grid, log_strikes.max(), side="left") + 2
        if first < 0 or last > n or not np.all(np.diff(grid[first:last]) > 0):
            raise ValueError("FFT strike range needs a finer frequency step")

        # Calls use alpha > 0. Integrating the put payoff instead gives
        # the same kernel on alpha < -1 and avoids put-call subtraction.
        alpha = damping if call else -1 - damping
        u = frequency_step*np.arange(n)
        kernel = characteristic(u - 1j*(alpha+1))/((alpha + 1j*u)*(alpha+1 + 1j*u))
        shifted = np.exp(-1j*u*grid[0])*kernel
        shifted[[0, -1]] *= .5  # trapezoidal endpoints
        damped = np.fft.fft(shifted).real[first:last]*(frequency_step/np.pi)
        scaled = CubicSpline(grid[first:last], damped, extrapolate=False)(log_strikes)
        values = prepaid*np.exp(-alpha*log_strikes)*scaled

    upper = prepaid if call else pv_strike
    tolerance = 256*np.finfo(float).eps*np.maximum(prepaid, pv_strike)
    if not np.isfinite(values).all() or np.any(values < lower - tolerance) or np.any(values > upper + tolerance):
        raise ValueError("FFT prices violate arbitrage bounds. Refine the frequency grid or change damping.")
    return np.clip(values, lower, upper)

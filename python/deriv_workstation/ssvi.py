"""SSVI with fixed ATM variance anchors and continuous static-arbitrage constraints."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr


def _axis(values, name, *, positive=False):
    axis = np.asarray(values, dtype=float)
    if (axis.ndim != 1 or not axis.size or not np.isfinite(axis).all()
            or np.any(axis[1:] <= axis[:-1]) or (positive and axis[0] <= 0)):
        raise ValueError(f"{name} must be a finite, strictly increasing vector"
                         + (" of positive values" if positive else ""))
    return axis


def _eta_limit(rho):
    # Gatheral–Jacquier Corollary 4.1 for phi(theta) = eta/sqrt(theta*(1+theta)).
    return 2 / np.sqrt(1 + abs(rho))


def _total_variance(theta, k, eta, rho):
    # Evaluate in units of total variance without forming phi, which is singular at theta=0.
    z = eta * np.sqrt(theta / (1 + theta)) * k
    transverse_squared = (1 - rho) * (1 + rho)
    base = theta + rho * z
    radius = np.hypot(z + rho * theta, np.sqrt(transverse_squared) * theta)
    half_sum = base / 2 + radius / 2
    # The rationalized form avoids cancellation in the low-variance wing near unit correlation.
    if np.any(base < 0):
        away = base < 0
        half_sum[away] = ((transverse_squared * z[away] / 2)
                          * (z[away] / (radius[away] - base[away])))
    return half_sum


@dataclass(frozen=True)
class SSVISurface:
    """Continuous SSVI surface over maturities from zero to the last ATM anchor."""

    maturities: tuple[float, ...]
    atm_total_variances: tuple[float, ...]
    eta: float
    rho: float

    def __post_init__(self):
        times = _axis(self.maturities, "Maturities", positive=True)
        theta = np.asarray(self.atm_total_variances, dtype=float)
        if (theta.shape != times.shape or not np.isfinite(theta).all()
                or np.any(theta <= 0) or np.any(theta[1:] < theta[:-1])):
            raise ValueError("ATM total variances must be positive and nondecreasing")
        if not (np.isfinite(self.rho) and -1 < self.rho < 1):
            raise ValueError("SSVI requires |rho| < 1")
        if not (np.isfinite(self.eta) and 0 <= self.eta <= _eta_limit(self.rho)):
            raise ValueError("SSVI eta exceeds its static-arbitrage bounds")
        # Store independent immutable copies of array-like inputs.
        object.__setattr__(self, "maturities", tuple(map(float, times)))
        object.__setattr__(self, "atm_total_variances", tuple(map(float, theta)))

    def total_variance(self, log_moneyness, maturity):
        """Evaluate w at broadcastable log(K/F) and years, with zero variance at expiry."""
        k, t = np.broadcast_arrays(np.asarray(log_moneyness, dtype=float),
                                   np.asarray(maturity, dtype=float))
        if not np.isfinite(k).all():
            raise ValueError("Log moneyness must be finite")
        if not np.all(np.isfinite(t) & (t >= 0) & (t <= self.maturities[-1])):
            raise ValueError("Maturity must lie between zero and the last SSVI anchor")
        theta = np.interp(t, (0., *self.maturities), (0., *self.atm_total_variances))
        with np.errstate(over="ignore", invalid="ignore"):
            result = _total_variance(np.atleast_1d(theta), np.atleast_1d(k), self.eta, self.rho)
        if not np.isfinite(result).all() or np.any((np.atleast_1d(t) > 0) & (result <= 0)):
            raise ValueError("SSVI variance is outside floating-point range")
        return float(result[0]) if k.ndim == 0 else result

    def implied_volatility(self, log_moneyness, maturity):
        """Evaluate Black implied volatility at strictly positive maturities."""
        t = np.asarray(maturity, dtype=float)
        if np.any(t == 0):
            raise ValueError("SSVI implied volatility requires a positive maturity")
        result = np.sqrt(self.total_variance(log_moneyness, t)) / np.sqrt(t)
        if not np.isfinite(result).all():
            raise ValueError("SSVI implied volatility is outside floating-point range")
        return float(result) if result.ndim == 0 else result


@dataclass(frozen=True)
class SSVIFit:
    surface: SSVISurface
    fitted_volatilities: tuple[tuple[float, ...], ...]
    residuals: tuple[tuple[float, ...], ...]
    rmse: float
    max_error: float
    success: bool
    message: str
    evaluations: int
    rank: int
    condition: float | None


def calibrate_ssvi(log_moneyness, maturities, observed):
    """Fit eta and rho to a common log-moneyness grid in decimal implied-volatility units.

    Each row is anchored to its supplied ATM quote. The maturity axis is in years.
    """
    k = _axis(log_moneyness, "Log moneyness")
    times = _axis(maturities, "Maturities", positive=True)
    atm = np.flatnonzero(k == 0)
    if k.size < 3 or not atm.size:
        raise ValueError("SSVI calibration requires an ATM column and at least two other strikes")
    quotes = np.asarray(observed, dtype=float)
    if quotes.shape != (times.size, k.size) or not np.all(np.isfinite(quotes) & (quotes > 0)):
        raise ValueError("Observed volatilities must be positive and match the maturity and strike grid")
    sqrt_t = np.sqrt(times)[:, None]
    with np.errstate(over="ignore", under="ignore"):
        theta = (quotes[:, atm[0]] * sqrt_t[:, 0])**2
    flat = SSVISurface(tuple(times), tuple(theta), 0., 0.)

    def residual(eta, rho):
        w = _total_variance(theta[:, None], k, eta, rho)
        return (np.sqrt(w) / sqrt_t - quotes).ravel()

    flat_errors = flat.implied_volatility(k, times[:, None]) - quotes
    roundoff = 32 * np.finfo(float).eps * np.max(quotes)
    if np.max(np.abs(flat_errors)) <= roundoff:
        surface = flat
        evaluations, rank, condition, success = 0, 0, None, False
        message = "A flat smile does not identify eta and rho jointly."
    else:
        solver = dict(ftol=1e-12, gtol=1e-12, xtol=1e-12, max_nfev=300)
        # The box solve has a smooth objective through rho=0. If it stays inside the
        # butterfly bound, the solution is feasible in the tighter parameter domain.
        box = least_squares(lambda trial: residual(*trial), [.6, 0.],
                            bounds=([0., -.9999], [2., .9999]), **solver)
        eta, rho = map(float, box.x)
        best, evaluations = box, box.nfev
        if not box.success or eta > _eta_limit(rho):
            # Separate the signs to keep the absolute-value butterfly bound smooth.
            def constrained(trial, sign):
                fraction, magnitude = trial
                return residual(fraction * _eta_limit(magnitude), sign * magnitude)

            attempts = [
                (least_squares(constrained, start, args=(sign,), bounds=([0., 0.], [1., .9999]),
                               **solver), sign)
                for sign in (-1, 1) for start in ((.2, .25), (.7, .7))
            ]
            best, sign = min(attempts, key=lambda item: item[0].cost)
            fraction, magnitude = best.x
            rho = float(sign * magnitude)
            eta = float(fraction * _eta_limit(rho))
            evaluations += sum(fit.nfev for fit, _ in attempts)
        surface = SSVISurface(tuple(times), tuple(theta), eta, rho)
        singular = np.linalg.svd(best.jac, compute_uv=False)
        rank = int(np.count_nonzero(singular > 1e-7 * singular[0]))
        condition = float(singular[0] / singular[-1]) if rank == 2 else None
        success = bool(best.success and rank == 2)
        message = str(best.message)
        if rank < 2:
            message += " Quotes do not identify both shape parameters."
    fitted = surface.implied_volatility(k, times[:, None])
    errors = fitted - quotes
    return SSVIFit(
        surface, tuple(tuple(map(float, row)) for row in fitted),
        tuple(tuple(map(float, row)) for row in errors), float(np.sqrt(np.mean(errors**2))),
        float(np.max(np.abs(errors))), success, message, evaluations, rank, condition,
    )


@dataclass(frozen=True)
class StaticArbitrageChecks:
    calendar_violations: int | None
    monotonicity_violations: int | None
    convexity_violations: int | None
    lower_slope_violations: int | None
    call_bound_violations: int


def check_static_arbitrage(log_moneyness, maturities, total_variance, *, tolerance=1e-10):
    """Count violations on a supplied grid of total variance at fixed forward moneyness.

    Strike checks use undiscounted call values divided by forward and strikes K/F.
    A check with insufficient points returns None. A zero count covers the sampled grid.
    """
    k = _axis(log_moneyness, "Log moneyness")
    times = _axis(maturities, "Maturities", positive=True)
    variance = np.asarray(total_variance, dtype=float)
    if variance.shape != (times.size, k.size) or not np.all(np.isfinite(variance) & (variance >= 0)):
        raise ValueError("Total variance must be nonnegative and match the maturity and strike grid")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Arbitrage tolerance must be finite and nonnegative")
    with np.errstate(over="ignore", under="ignore"):
        strikes = np.exp(k)
    gaps = np.diff(strikes)
    if not np.all(np.isfinite(strikes) & (strikes > 0)) or np.any(gaps <= 0):
        raise ValueError("Normalized strikes must be representable and distinct")
    intrinsic = np.maximum(1 - strikes, 0)
    stdev = np.sqrt(variance)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        m = np.divide(-k, stdev, out=np.zeros_like(stdev), where=stdev > 0)
    continuous = ndtr(m + stdev / 2) - strikes * ndtr(m - stdev / 2)
    calls = np.where(stdev > 0, continuous, intrinsic)
    with np.errstate(over="ignore", invalid="ignore"):
        slopes = np.diff(calls, axis=1) / gaps
        changes = np.diff(slopes, axis=1)
    if not np.isfinite(slopes).all() or not np.isfinite(changes).all():
        raise ValueError("Normalized strike spacing is too small for price diagnostics")
    return StaticArbitrageChecks(
        calendar_violations=int(np.count_nonzero(np.diff(variance, axis=0) < -tolerance))
        if times.size >= 2 else None,
        monotonicity_violations=int(np.count_nonzero(slopes > tolerance)) if k.size >= 2 else None,
        convexity_violations=int(np.count_nonzero(changes < -tolerance)) if k.size >= 3 else None,
        lower_slope_violations=int(np.count_nonzero(slopes < -1 - tolerance)) if k.size >= 2 else None,
        call_bound_violations=int(np.count_nonzero((calls < intrinsic - tolerance) | (calls > 1 + tolerance))),
    )

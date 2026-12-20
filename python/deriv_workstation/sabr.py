"""Hagan lognormal SABR smiles and fixed-beta calibration in decimal volatility."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class SABRParameters:
    alpha: float
    beta: float
    nu: float
    rho: float

    def __post_init__(self):
        if not np.isfinite((self.alpha, self.beta, self.nu, self.rho)).all():
            raise ValueError("SABR parameters must be finite")
        if not (self.alpha > 0 and 0 <= self.beta <= 1 and self.nu >= 0 and -1 < self.rho < 1):
            raise ValueError("SABR requires alpha > 0, beta in [0, 1], nu >= 0 and |rho| < 1")


@dataclass(frozen=True)
class SABRFit:
    parameters: SABRParameters
    fitted_volatilities: tuple[float, ...]
    residuals: tuple[float, ...]
    rmse: float
    weighted_rmse: float
    max_error: float
    success: bool
    message: str
    evaluations: int
    rank: int
    condition: float | None
    active_bounds: tuple[str, ...]


def _market(forward, strikes, maturity):
    strikes = np.asarray(strikes, dtype=float)
    if not (np.isfinite(forward) and forward > 0 and np.isfinite(maturity) and maturity >= 0):
        raise ValueError("SABR requires a positive forward and nonnegative finite maturity")
    if not strikes.size or not np.all(np.isfinite(strikes) & (strikes > 0)):
        raise ValueError("SABR strikes must be finite and positive")
    return strikes


def _log_moneyness(forward, strikes):
    # Use log1p close to the forward without forming a potentially huge ratio.
    near = np.abs(strikes - forward) <= 0.5 * forward
    result = np.empty_like(strikes)
    result[near] = np.log1p((forward - strikes[near]) / strikes[near])
    result[~near] = np.log(forward) - np.log(strikes[~near])
    return result


def _z_over_x(z, rho):
    small = np.abs(z) < 1e-5
    moderate = (np.abs(z) <= 0.5) & ~small
    large = ~(small | moderate)
    result = np.empty_like(z)
    zs = z[small]
    result[small] = 1 - rho * zs / 2 + (2 - 3 * rho**2) * zs**2 / 12
    transverse = np.sqrt((1 - rho) * (1 + rho))
    zm = z[moderate]
    # tanh(x(z)/2) = z / (1 + sqrt(1 - 2 rho z + z^2)).
    x = 2 * np.arctanh(zm / (1 + np.hypot(zm - rho, transverse)))
    result[moderate] = zm / x
    zl = z[large]
    x = np.arcsinh((zl - rho) / transverse) + np.arctanh(rho)
    result[large] = zl / x
    return result


def _volatility(log_moneyness, maturity, atm_scale, beta, nu, rho):
    # atm_scale is alpha / F**(1-beta). The expansion uses alpha / (F*K)**((1-beta)/2).
    log_beta = (1 - beta) * log_moneyness
    scale = atm_scale * np.exp(log_beta / 2)
    z = nu * log_moneyness / scale
    shape = 1 + log_beta**2 / 24 + log_beta**4 / 1920
    if maturity == 0:
        correction = 1
    else:
        correction = 1 + maturity * (
            ((1 - beta) * scale)**2 / 24
            + rho * beta * nu * scale / 4
            + (2 - 3 * rho**2) * nu**2 / 24
        )
    return scale / shape * _z_over_x(z, rho) * correction


def sabr_implied_volatility(forward, strike, maturity, parameters: SABRParameters):
    """Evaluate the first-order Hagan Black volatility for positive F and K.

    A scalar strike returns a float. Array-like strikes preserve their shape.
    At zero maturity this returns the expiry limit of the approximation.
    """
    strikes = _market(forward, strike, maturity)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        scale = np.exp(np.log(parameters.alpha) - (1 - parameters.beta) * np.log(forward))
        result = _volatility(
            _log_moneyness(forward, strikes), maturity, scale,
            parameters.beta, parameters.nu, parameters.rho,
        )
    if not np.all(np.isfinite(result) & (result > 0)):
        raise ValueError("The Hagan approximation did not produce a finite positive volatility")
    return float(result) if strikes.ndim == 0 else result


def calibrate_sabr(forward, strikes, maturity, observed, *, beta, initial=None, weights=None):
    """Fit one Black volatility smile with fixed beta by weighted least squares.

    Strikes must be distinct and paired with positive quote volatilities.
    Weights, when supplied, are positive multipliers on squared residuals.
    Three deterministic starts fit forward-normalized alpha, nu and rho.
    """
    strikes = _market(forward, strikes, maturity)
    observed = np.asarray(observed, dtype=float)
    if maturity == 0:
        raise ValueError("SABR calibration requires a positive maturity")
    if strikes.ndim != 1 or strikes.size < 3 or np.unique(strikes).size != strikes.size:
        raise ValueError("SABR calibration requires at least three distinct strikes")
    if observed.shape != strikes.shape or not np.all(np.isfinite(observed) & (observed > 0)):
        raise ValueError("SABR calibration requires one positive finite volatility per strike")
    if not np.isfinite(beta) or not 0 <= beta <= 1:
        raise ValueError("SABR beta must lie in [0, 1]")
    weights = np.ones_like(observed) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != strikes.shape or not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError("SABR weights must be positive, finite and match the strikes")
    root_weights = np.sqrt(weights) / np.sqrt(np.max(weights))
    log_moneyness = _log_moneyness(forward, strikes)
    alpha_scale = forward**(1 - beta)
    lower, upper = (1e-6, 0., -.999), (5., 5., .999)
    atm_quote = observed[np.argmin(np.abs(log_moneyness))]
    scale_guess = float(np.clip(atm_quote, lower[0], upper[0]))
    default = (scale_guess, .35, 0.)
    if initial is not None:
        if initial.beta != beta:
            raise ValueError("Initial SABR beta must match the fixed calibration beta")
        # Compare alpha in its original units before normalization to preserve inclusive endpoints.
        if not (lower[0] * alpha_scale <= initial.alpha <= upper[0] * alpha_scale
                and lower[1] <= initial.nu <= upper[1] and lower[2] <= initial.rho <= upper[2]):
            raise ValueError("Initial SABR parameters are outside calibration bounds")
        scale = float(np.clip(initial.alpha / alpha_scale, lower[0], upper[0]))
        default = (scale, initial.nu, initial.rho)

    def residual(trial):
        volatility = _volatility(log_moneyness, maturity, trial[0], beta, trial[1], trial[2])
        return (volatility - observed) * root_weights

    attempts = [
        least_squares(residual, start, bounds=(lower, upper), x_scale="jac",
                      ftol=1e-12, gtol=1e-12, xtol=1e-12, max_nfev=300)
        for start in (default, (scale_guess, .15, -.5), (scale_guess, .85, .5))
    ]
    best = min(attempts, key=lambda fit: fit.cost)
    # Compare the nested zero-vol-of-vol model explicitly. At this boundary rho is
    # arbitrary, and a nearly flat numerical solution can look spuriously identified.
    boundary = least_squares(
        lambda trial: residual((trial[0], 0., 0.)), [scale_guess],
        bounds=([lower[0]], [upper[0]]), ftol=1e-12, gtol=None, xtol=1e-12, max_nfev=100,
    )
    roundoff = 32 * np.finfo(float).eps * np.linalg.norm(root_weights * observed)
    on_zero_nu = np.linalg.norm(boundary.fun) <= np.linalg.norm(best.fun) + roundoff
    if on_zero_nu:
        scale, nu, rho = float(boundary.x[0]), 0., 0.
        chosen = boundary
        bound_mask = (boundary.active_mask[0], -1, 0)
    else:
        scale, nu, rho = best.x
        chosen = best
        bound_mask = best.active_mask
    fitted = _volatility(log_moneyness, maturity, scale, beta, nu, rho)
    errors = fitted - observed
    singular = np.linalg.svd(chosen.jac, compute_uv=False)
    # The numerical Jacobian cannot resolve parameter directions below this relative threshold.
    rank = int(np.count_nonzero(singular > 1e-7 * singular[0]))
    admissible = bool(np.all(np.isfinite(fitted) & (fitted > 0)))
    message = str(chosen.message)
    if rank < 3:
        message += " The weighted quotes do not identify all three fitted parameter directions."
    if not admissible:
        message += " The approximation produced an invalid fitted volatility."
    return SABRFit(
        parameters=SABRParameters(float(scale * alpha_scale), float(beta), float(nu), float(rho)),
        fitted_volatilities=tuple(map(float, fitted)),
        residuals=tuple(map(float, errors)),
        rmse=float(np.sqrt(np.mean(errors**2))),
        weighted_rmse=float(np.linalg.norm(chosen.fun) / np.linalg.norm(root_weights)),
        max_error=float(np.max(np.abs(errors))),
        success=bool(chosen.success and rank == 3 and admissible),
        message=message,
        evaluations=boundary.nfev + sum(fit.nfev for fit in attempts),
        rank=rank,
        condition=float(singular[0] / singular[-1]) if rank == 3 else None,
        active_bounds=tuple(name for name, bound in zip(("alpha", "nu", "rho"), bound_mask, strict=True)
                            if bound),
    )

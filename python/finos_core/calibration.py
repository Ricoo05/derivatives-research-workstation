"""Bounded least-squares fitting with several optimizers, multi-start and diagnostics.

Residual functions map a parameter vector to a vector of weighted errors. All
methods minimize half the sum of squared residuals inside box bounds.
"""
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.stats import qmc

METHODS = ("trf", "lm", "lbfgsb", "nelder_mead")


@dataclass
class Attempt:
    start: list[float]
    parameters: list[float]
    cost: float
    success: bool
    message: str
    evaluations: int
    iterations: int | None


@dataclass
class Fit:
    parameters: np.ndarray
    residuals: np.ndarray
    cost: float
    success: bool
    message: str
    evaluations: int
    iterations: int | None
    method: str
    seconds: float
    attempts: list[Attempt] = field(default_factory=list)
    jacobian: np.ndarray | None = None


def _bounded(lower, upper):
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if lower.shape != upper.shape or lower.ndim != 1 or np.any(~np.isfinite(lower) | ~np.isfinite(upper)) \
            or np.any(lower >= upper):
        raise ValueError("Bounds must be finite with lower below upper")
    return lower, upper


def starting_points(initial, lower, upper, starts, seed):
    """Return the supplied start followed by scrambled Sobol points inside the box."""
    if not 1 <= starts <= 64:
        raise ValueError("Use between 1 and 64 starts")
    initial = np.clip(np.asarray(initial, float), lower, upper)
    if starts == 1:
        return [initial]
    # Draw a power-of-two block to keep Sobol balance, then use its leading points.
    sobol = qmc.Sobol(len(lower), scramble=True, seed=seed).random_base2(int(np.ceil(np.log2(starts - 1))))
    sobol = sobol[:starts - 1]
    # Keep strictly inside the box so transformed and bounded solvers can move both ways.
    margin = 1e-3*(upper - lower)
    return [initial] + list(lower + margin + sobol*(upper - lower - 2*margin))


def _solve(residual, start, lower, upper, method, max_evaluations):
    if method == "trf":
        result = least_squares(residual, start, bounds=(lower, upper), max_nfev=max_evaluations)
        return result.x, result.success, str(result.message), result.nfev, None, result.jac
    if method == "lm":
        # Levenberg-Marquardt is unconstrained. Map R^n onto the box with a logistic transform.
        width = upper - lower

        def to_box(z):
            return lower + width/(1 + np.exp(-z))

        fraction = np.clip((start - lower)/width, 1e-9, 1 - 1e-9)
        result = least_squares(lambda z: residual(to_box(z)), np.log(fraction/(1 - fraction)),
                               method="lm", max_nfev=max_evaluations)
        return to_box(result.x), result.success, str(result.message), result.nfev, None, None
    def objective(x):
        r = residual(x)
        return .5*float(r @ r)
    if method == "lbfgsb":
        result = minimize(objective, start, method="L-BFGS-B", bounds=list(zip(lower, upper)),
                          options=dict(maxfun=max_evaluations))
    elif method == "nelder_mead":
        result = minimize(objective, start, method="Nelder-Mead", bounds=list(zip(lower, upper)),
                          options=dict(maxfev=max_evaluations, xatol=1e-10, fatol=1e-16))
    else:
        raise ValueError(f"Unknown optimizer. Use one of {', '.join(METHODS)}")
    return result.x, bool(result.success), str(result.message), int(result.nfev), int(result.nit), None


def fit(residual, initial, lower, upper, *, method="trf", starts=1, seed=0, max_evaluations=150):
    """Fit from one or more starts and keep the lowest cost.

    The first start is the supplied initial point. Every attempt is reported so
    a caller can judge sensitivity to the initial condition.
    """
    lower, upper = _bounded(lower, upper)
    if method not in METHODS:
        raise ValueError(f"Unknown optimizer. Use one of {', '.join(METHODS)}")
    began = perf_counter()
    attempts, best = [], None
    for start in starting_points(initial, lower, upper, starts, seed):
        x, success, message, evaluations, iterations, jac = _solve(
            residual, np.asarray(start, float), lower, upper, method, max_evaluations)
        x = np.clip(x, lower, upper)
        r = residual(x)
        cost = .5*float(r @ r)
        attempts.append(Attempt(list(map(float, start)), list(map(float, x)), cost, success, message,
                                evaluations, iterations))
        if best is None or cost < best[0]:
            best = cost, x, r, success, message, iterations, jac
    cost, x, r, success, message, iterations, jac = best
    return Fit(x, r, cost, success, message, sum(a.evaluations for a in attempts), iterations, method,
               perf_counter()-began, attempts, jac)


def jacobian(residual, x, lower, upper, relative_step=1e-4):
    """Central-difference Jacobian in parameter units, one-sided at active bounds."""
    x = np.asarray(x, float)
    columns = []
    for i in range(x.size):
        h = relative_step*max(abs(x[i]), upper[i]-lower[i])
        up, down = x.copy(), x.copy()
        up[i], down[i] = min(x[i]+h, upper[i]), max(x[i]-h, lower[i])
        columns.append((residual(up)-residual(down))/(up[i]-down[i]))
    return np.column_stack(columns)


def diagnostics(residual, x, lower, upper, names, *, correlation_limit=.98):
    """Rank, conditioning, asymptotic standard errors and weakly identified directions.

    Standard errors use s^2 (J'J)^+ with s^2 = SSR/(m-p). They describe local
    curvature under independent equal-variance residuals and are not reported
    when there are no residual degrees of freedom.
    """
    lower, upper = _bounded(lower, upper)
    J = jacobian(residual, x, lower, upper)
    r = residual(x)
    m, p = J.shape
    singular, right = np.linalg.svd(J, full_matrices=False)[1:]
    tolerance = max(m, p)*np.finfo(float).eps*singular[0] if singular.size and singular[0] > 0 else 0.
    rank = int(np.count_nonzero(singular > max(tolerance, 1e-10*singular[0]))) if singular.size else 0
    inverse = np.linalg.pinv(J.T @ J)
    scale = np.sqrt(np.clip(np.diag(inverse), 0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = inverse/np.outer(scale, scale)
    correlation = np.where(np.isfinite(correlation), correlation, np.nan)
    dof = m - p
    variance = float(r @ r)/dof if dof > 0 else None
    errors = (np.sqrt(variance)*scale).tolist() if variance is not None else None
    weak = set()
    for i in range(p):
        for j in range(i+1, p):
            if abs(correlation[i, j]) >= correlation_limit:
                weak.update((names[i], names[j]))
    if rank < p:
        # Components of the least-identified direction.
        weak.update(names[i] for i in np.flatnonzero(np.abs(right[-1]) > .3))
    span = upper - lower
    active = [names[i] for i in range(p) if min(x[i]-lower[i], upper[i]-x[i]) <= 1e-6*span[i]]
    return dict(
        rank=rank, condition=float(singular[0]/singular[-1]) if rank == p else None,
        singular_values=singular.tolist(), standard_errors=errors,
        correlation=[[None if np.isnan(v) else float(v) for v in row] for row in correlation],
        weakly_identified=sorted(weak, key=names.index), active_bounds=active, degrees_of_freedom=dof,
    )

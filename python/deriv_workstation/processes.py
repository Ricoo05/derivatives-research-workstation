"""Exact GBM and Merton and discretized Heston simulation under flat carry."""
from operator import index

import numpy as np

from .merton import MertonJumps, _jump_terms


def paths(s, t, r, q, v, steps, count, seed, model="Heston", params=None, *, scheme=None):
    """Return spot and diffusion variance arrays, with time on the first axis."""
    return _simulate(s, t, r, q, v, steps, count, seed, model, params, scheme, history=True)


def terminal_paths(
    s, t, r, q, v, steps, count, seed, model="Heston", params=None, *, scheme=None
):
    """Return final spot and variance samples using memory proportional to count."""
    return _simulate(s, t, r, q, v, steps, count, seed, model, params, scheme, history=False)


def _cir_decay(kappa, dt):
    """Exponential decay and its time integral, including zero mean reversion."""
    elapsed = kappa * dt
    moved = -np.expm1(-elapsed)
    return np.exp(-elapsed), moved, moved / kappa if kappa else dt


def _qem_transition(current, rng, a_mgf, *, decay, target, variance_scale):
    """Return V_next, V_next - E[V_next], and its conditional centered log MGF."""
    carried = decay * current
    mean = carried + target
    psi = np.zeros_like(mean)
    positive = mean > 0
    # Form s² / m² without squaring the conditional mean.
    psi[positive] = (variance_scale / mean[positive]) * (
        (carried[positive] + .5 * target) / mean[positive]
    )

    quadratic = psi <= 1.5
    qm, qp = mean[quadratic], psi[quadratic]
    a = qm * (.5 * qp / (1 + np.sqrt(1 - .5 * qp)))
    ab2 = qm - a
    x = 2 * (a_mgf * a)
    if np.any(x >= 1):
        raise ValueError("QE-M variance moment does not exist on this grid. Increase Heston time steps.")
    # For V_next = (sqrt(ab²) + sqrt(a) Z)^2, the centered increment
    # below keeps the correlation term well scaled as vol of vol tends to zero.
    z = rng.standard_normal(qm.size)
    normal = np.sqrt(a) * z
    root_ab2 = np.sqrt(ab2)
    following = np.empty_like(mean)
    centered = np.empty_like(mean)
    log_mgf = np.empty_like(mean)
    following[quadratic] = (root_ab2 + normal)**2
    centered[quadratic] = 2 * root_ab2 * normal + normal**2 - a
    log_mgf[quadratic] = -.5 * (np.log1p(-x) + x) + (a_mgf * ab2) * x / (1 - x)

    exponential = ~quadratic
    em, ep = mean[exponential], psi[exponential]
    survival = 2 / (ep + 1)
    scale = em / survival
    x = a_mgf * scale
    if np.any(x >= 1):
        raise ValueError("QE-M variance moment does not exist on this grid. Increase Heston time steps.")
    # The exponential mixture also has a point mass of 1 - survival at zero.
    uniform = 1 - rng.random(em.size)
    draws = scale * np.maximum(np.log(survival) - np.log(uniform), 0.)
    following[exponential] = draws
    centered[exponential] = draws - em
    log_mgf[exponential] = np.log1p(survival * x / (1 - x)) - a_mgf * em
    return following, centered, log_mgf


def _qem_step(rng, carry, dt, kappa, theta, xi, rho):
    decay, moved, time_integral = _cir_decay(kappa, dt)
    target = theta * moved
    if not xi:
        # Deterministic variance allows exact integration over the time step.
        x = kappa * dt
        mean_reverted_time = dt * x * (.5 - x / 6 + x*x / 24) if x < 1e-4 else dt - time_integral

        def deterministic(spot, current):
            integrated = current * time_integral + theta * mean_reverted_time
            shock = rng.standard_normal(current.size)
            return spot * np.exp(carry - .5 * integrated + np.sqrt(integrated) * shock), decay * current + target

        return deterministic

    variance_scale = xi**2 * time_integral
    residual_weight = .5 * dt * (1 - rho**2)
    # In Andersen's notation this is K2 + K4/2 for equal integration weights.
    # The centered log MGF and the Gaussian drift enforce E[S_next | S,V].
    a_mgf = (rho / xi) * (1 + .5 * dt * kappa) - .25 * dt * rho**2

    def advance(spot, current):
        following, centered, log_mgf = _qem_transition(
            current, rng, a_mgf, decay=decay, target=target, variance_scale=variance_scale,
        )
        residual_var = residual_weight * (current + following)
        shock = rng.standard_normal(current.size)
        log_return = carry + a_mgf * centered - log_mgf - .5 * residual_var + np.sqrt(residual_var) * shock
        return spot * np.exp(log_return), following

    return advance


def _simulate(s, t, r, q, v, steps, count, seed, model, params, scheme, *, history):
    if not np.isfinite([s, t, r, q, v]).all() or min(s, t) <= 0 or v < 0:
        raise ValueError("Invalid process inputs")
    try:
        steps, count = index(steps), index(count)
    except TypeError as exc:
        raise ValueError("Step and path counts must be integers") from exc
    if min(steps, count) < 1:
        raise ValueError("Step and path counts must be positive")
    schemes = {"GBM": ("exact",), "Heston": ("full_truncation", "qe_m"), "Merton": ("exact",)}
    if model not in schemes:
        raise ValueError("Unknown process")
    scheme = schemes[model][0] if scheme is None else scheme
    if scheme not in schemes[model]:
        raise ValueError(f"Unsupported simulation scheme for {model}: {scheme}")
    if model == "Merton":
        jumps = MertonJumps() if params is None else params
        if not isinstance(jumps, MertonJumps):
            raise ValueError("Merton requires MertonJumps parameters")
    else:
        kappa, theta, xi, rho, v0 = (2, .04, .3, -.7, .04) if params is None else params
        if not np.isfinite([kappa, theta, xi, rho, v0]).all() or min(kappa, theta, xi, v0) < 0 or abs(rho) > 1:
            raise ValueError("Invalid variance process")

    rng = np.random.default_rng(seed)
    dt = t / steps
    current_spot = np.full(count, s, dtype=float)
    raw = np.full(count, v0 if model == "Heston" else v*v, dtype=float)
    if history:
        spot = np.empty((steps + 1, count))
        variance = np.empty_like(spot)
        spot[0], variance[0] = current_spot, raw

    def euler(current_spot, raw):
        z = rng.standard_normal(count)
        vt = np.maximum(raw, 0.)
        current_spot = current_spot * np.exp((r - q - .5 * vt) * dt + np.sqrt(vt * dt) * z)
        if model == "Heston":
            zv = rho * z + np.sqrt(1 - rho*rho) * rng.standard_normal(count)
            raw = raw + kappa*(theta - vt)*dt + xi*np.sqrt(vt*dt)*zv
        return current_spot, raw

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        advance = euler
        if scheme == "qe_m":
            advance = _qem_step(rng, (r-q)*dt, dt, kappa, theta, xi, rho)
        elif model == "Merton":
            jump_count, _, compensator, _ = _jump_terms(dt, jumps)
            if jump_count:
                diffusion_variance = v*v*dt
                drift = (r-q)*dt - diffusion_variance/2 - compensator
                jump_variance = jumps.jump_vol**2

                def advance(spot, raw):
                    counts = rng.poisson(jump_count, count)
                    variance = diffusion_variance + counts*jump_variance
                    increment = drift + counts*jumps.mean_log_jump + np.sqrt(variance)*rng.standard_normal(count)
                    return spot*np.exp(increment), raw
        for j in range(steps):
            current_spot, raw = advance(current_spot, raw)
            if history:
                spot[j+1], variance[j+1] = current_spot, np.maximum(raw, 0.)
    return (spot, variance) if history else (current_spot, np.maximum(raw, 0.))

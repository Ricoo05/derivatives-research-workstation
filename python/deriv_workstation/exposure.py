"""Monte Carlo counterparty exposure and CVA with wrong-way risk.

Interest-rate exposure uses the Hull-White one-factor model fitted to an
initial curve: r(t) = x(t) + phi(t) with dx = -a x dt + sigma dW. The pair
(x, integral of x) is jointly Gaussian over each step and is simulated
exactly, so the bank-account discount factor has no time-discretization
error. Zero-coupon bonds are closed-form in x. FX exposure uses geometric
Brownian motion with flat domestic and foreign rates.

Exposure profiles report expected exposure E[V+], discounted expected
exposure E[D V+], expected negative exposure, potential future exposure (a
quantile of V+) and expected positive exposure averaged over time.

Wrong-way CVA links the default time to the exposure driver with a one-factor
Gaussian copula: U = Phi(rho Z + sqrt(1 - rho^2) e), where Z is the driver's
standardized terminal Brownian value, and tau solves Q(tau) = U for the
survival curve Q. Positive rho makes default early when the driver is high.
With rho = 0 the result reduces to the independent CVA. The copula is a
modelling choice, not a calibrated dependence.
"""
from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy.special import ndtr

from . import Contract, price


@dataclass(frozen=True)
class HullWhite:
    curve: object          # deriv_workstation.rates.Curve (time-based)
    a: float
    sigma: float

    def __post_init__(self):
        if self.a <= 0 or self.sigma <= 0:
            raise ValueError("Hull-White mean reversion and volatility must be positive")

    def B(self, t, T):
        return (1 - np.exp(-self.a*(T - t)))/self.a

    def forward(self, t, h=1e-5):
        lo = max(t - h, 0.)
        return -(np.log(self.curve.discount(t + h)) - np.log(self.curve.discount(lo)))/(t + h - lo)

    def zero_bond(self, t, T, x):
        """P(t, T) given x(t), vectorized over x."""
        if T < t:
            raise ValueError("Bond maturity precedes the valuation time")
        b = self.B(t, T)
        a, s = self.a, self.sigma
        ratio = self.curve.discount(T)/self.curve.discount(t)
        drift = b*s*s/(2*a*a)*(1 - np.exp(-a*t))**2 + s*s/(4*a)*(1 - np.exp(-2*a*t))*b*b
        return ratio*np.exp(-b*x - drift)

    def phi_integral(self, t):
        a, s = self.a, self.sigma
        return -np.log(self.curve.discount(t)) + s*s/(2*a*a)*(t - 2*(1 - np.exp(-a*t))/a + (1 - np.exp(-2*a*t))/(2*a))

    def simulate(self, times, paths, seed=0):
        """Exact joint simulation of x(t) and Y(t) = integral of x. Returns (x, discount, normals)."""
        times = np.asarray(times, float)
        if times.ndim != 1 or times[0] != 0 or np.any(np.diff(times) <= 0):
            raise ValueError("Times must start at 0 and increase")
        a, s = self.a, self.sigma
        rng = np.random.default_rng(seed)
        x = np.zeros((times.size, paths))
        y = np.zeros((times.size, paths))
        brownian = np.zeros((times.size, paths))
        for i, dt in enumerate(np.diff(times)):
            e = np.exp(-a*dt)
            b = (1 - e)/a
            var_x = s*s*(1 - e*e)/(2*a)
            var_y = s*s/(a*a)*(dt - 2*b + (1 - e*e)/(2*a))
            cov = s*s/(2*a*a)*(1 - e)**2
            corr = cov/sqrt(var_x*var_y)
            z1, z2 = rng.standard_normal((2, paths))
            shock_x = sqrt(var_x)*z1
            shock_y = sqrt(var_y)*(corr*z1 + sqrt(max(1 - corr*corr, 0.))*z2)
            x[i + 1] = x[i]*e + shock_x
            y[i + 1] = y[i] + x[i]*b + shock_y
            # The driving Brownian increment over the step, for the copula: dW = dx/sigma + a x dt/sigma,
            # integrated exactly as (x(t) - x(s) + a * integral x)/sigma.
            brownian[i + 1] = brownian[i] + (x[i + 1] - x[i] + a*(y[i + 1] - y[i]))/s
        discount = np.exp(-np.array([self.phi_integral(t) for t in times])[:, None] - y)
        return x, discount, brownian


def payer_swap_values(model, times, x, maturity, fixed_rate, frequency=1, notional=1.):
    """Payer swap value on each (time, path). Single curve. Fixings are taken from the simulated
    bond at each reset; the times grid must contain every reset date."""
    step = 1/frequency
    resets = np.arange(0, maturity, step)
    pay = resets + step
    times = np.asarray(times)
    index = {round(t, 10): i for i, t in enumerate(times)}
    missing = [t for t in resets if round(t, 10) not in index]
    if missing:
        raise ValueError("Simulation times must include every reset date")
    fixings = {r: (1/model.zero_bond(r, r + step, x[index[round(r, 10)]]) - 1)/step for r in resets}
    values = np.zeros_like(x)
    for i, t in enumerate(times):
        if t >= maturity:
            continue
        total = 0.
        for r, p in zip(resets, pay):
            if p <= t:
                continue
            bond = model.zero_bond(t, p, x[i])
            if r < t or np.isclose(r, t):
                # Floating rate already fixed at r (fixed when r == t is the same as the bond pair).
                total = total + step*(fixings[r] - fixed_rate)*bond
            else:
                total = total + model.zero_bond(t, r, x[i]) - bond - step*fixed_rate*bond
        values[i] = notional*total
    return values


def jamshidian_payer_swaption(model, expiry, maturity, fixed_rate, frequency=1, notional=1.):
    """Closed-form Hull-White price of a payer swaption on the swap from expiry to maturity."""
    from scipy.optimize import brentq
    step = 1/frequency
    pay = expiry + step*np.arange(1, int(round((maturity - expiry)*frequency)) + 1)
    coupons = np.full(pay.size, fixed_rate*step)
    coupons[-1] += 1

    def bond_sum(x):
        return float(sum(c*model.zero_bond(expiry, t, np.array([x]))[0] for c, t in zip(coupons, pay))) - 1
    x_star = brentq(bond_sum, -1, 1, xtol=1e-14)
    a, s = model.a, model.sigma
    total = 0.
    p0 = model.curve.discount(expiry)
    for c, t in zip(coupons, pay):
        strike = model.zero_bond(expiry, t, np.array([x_star]))[0]
        vol = s*model.B(expiry, t)*sqrt((1 - np.exp(-2*a*expiry))/(2*a))
        pt = model.curve.discount(t)
        h = np.log(pt/(p0*strike))/vol + vol/2
        put = strike*p0*ndtr(-h + vol) - pt*ndtr(-h)
        total += c*put
    return notional*total


def fx_forward_values(spot, strike, maturity, rd, rf, vol, times, paths, seed=0, notional=1.):
    """Long-foreign FX forward value V(t) = S(t) e^{-rf(T-t)} - K e^{-rd(T-t)} under GBM, with driver W(t)."""
    times = np.asarray(times, float)
    rng = np.random.default_rng(seed)
    increments = rng.standard_normal((times.size - 1, paths))*np.sqrt(np.diff(times))[:, None]
    brownian = np.vstack([np.zeros(paths), np.cumsum(increments, axis=0)])
    s = spot*np.exp((rd - rf - vol*vol/2)*times[:, None] + vol*brownian)
    tau = np.maximum(maturity - times, 0)[:, None]
    values = notional*(s*np.exp(-rf*tau) - strike*np.exp(-rd*tau))
    values[times >= maturity] = 0
    discount = np.exp(-rd*times)[:, None]*np.ones((1, paths))
    return values, discount, brownian


def fx_forward_discounted_ee(spot, strike, maturity, rd, rf, vol, t, notional=1.):
    """Closed form E[e^{-rd t} V(t)+] for the FX forward."""
    if t <= 0:
        return notional*max(spot*np.exp(-rf*maturity) - strike*np.exp(-rd*maturity), 0)
    tau = maturity - t
    adjusted = strike*np.exp(-(rd - rf)*tau)
    return notional*np.exp(-rf*tau)*price(Contract(spot, adjusted, t, rd, rf, vol, True))


def profile(times, values, discount, quantile=.975):
    """Exposure profile statistics with Monte Carlo standard errors for EE."""
    positive = np.maximum(values, 0)
    paths = values.shape[1]
    ee = positive.mean(axis=1)
    dee = (discount*positive).mean(axis=1)
    times = np.asarray(times, float)
    weights = np.diff(times)
    epe = float(np.sum(weights*(ee[:-1] + ee[1:])/2)/(times[-1] - times[0])) if times.size > 1 else float(ee[0])
    horizon = times <= 1 + 1e-12
    effective = np.maximum.accumulate(ee[horizon])
    eff_t = times[horizon]
    eepe = float(np.sum(np.diff(eff_t)*effective[1:])/(eff_t[-1] - eff_t[0])) if eff_t.size > 1 else float(ee[0])
    return dict(times=times.tolist(), ee=ee.tolist(), ee_standard_error=(positive.std(axis=1, ddof=1)/sqrt(paths)).tolist(),
                discounted_ee=dee.tolist(), ene=np.minimum(values, 0).mean(axis=1).tolist(),
                pfe=np.quantile(positive, quantile, axis=1).tolist(), quantile=quantile, epe=epe,
                effective_epe_1y=eepe)


def cva_wrong_way(times, values, discount, brownian, credit, recovery=.4, rho=0., seed=1):
    """Unilateral CVA with default linked to the exposure driver by a Gaussian copula.

    Exposure at default is taken at the first grid time at or after the default
    time. Returns the estimate, its Monte Carlo standard error, and the
    independent-default CVA on the same paths for comparison.
    """
    if not -1 <= rho <= 1:
        raise ValueError("Copula correlation must lie in [-1, 1]")
    if not 0 <= recovery < 1:
        raise ValueError("Recovery must lie in [0, 1)")
    times = np.asarray(times, float)
    horizon = times[-1]
    z = brownian[-1]/sqrt(horizon)
    rng = np.random.default_rng(seed)
    u = ndtr(rho*z + sqrt(1 - rho*rho)*rng.standard_normal(z.size))
    # tau solves Q(tau) = U, so default falls inside the horizon exactly when U > Q(horizon).
    survival = credit.survival(times)
    defaulted = u > survival[-1]
    # Grid index of the first time with Q(t) <= U.
    index = np.searchsorted(-survival, -u, side="left")
    index = np.clip(index, 1, times.size - 1)
    loss = np.zeros(z.size)
    cols = np.arange(z.size)
    loss[defaulted] = (1 - recovery)*(discount[index, cols]*np.maximum(values[index, cols], 0))[defaulted]
    independent = 0.
    dee = (discount*np.maximum(values, 0)).mean(axis=1)
    for i in range(1, times.size):
        independent += (1 - recovery)*dee[i]*(survival[i - 1] - survival[i])
    return dict(cva=float(loss.mean()), standard_error=float(loss.std(ddof=1)/sqrt(z.size)), rho=rho,
                independent_cva=float(independent), default_probability=float(1 - survival[-1]))


__all__ = ["HullWhite", "cva_wrong_way", "fx_forward_discounted_ee", "fx_forward_values",
           "jamshidian_payer_swaption", "payer_swap_values", "profile"]

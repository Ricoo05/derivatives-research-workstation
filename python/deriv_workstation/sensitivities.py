"""Monte Carlo sensitivity estimators for European payoffs under geometric Brownian motion.

Three estimators of delta, gamma and vega share one set of terminal normals:

- pathwise: differentiate the discounted payoff along each path. Unbiased when the payoff is
  Lipschitz (calls and puts). It fails for discontinuous payoffs such as digitals, and gives no
  gamma for a vanilla payoff.
- likelihood_ratio: weight the payoff by the score of the terminal density. Unbiased for any
  integrable payoff, digitals included, but with higher variance, especially for gamma.
- finite_difference: central bumps with common random numbers. Biased by O(h^2) and, for
  discontinuous payoffs, noisy as h shrinks.

Each estimate carries its standard error. A closed-form reference is available from
deriv_workstation.analytics.greeks for comparison.
"""
from math import exp, log, sqrt

import numpy as np
from scipy.special import ndtr

PAYOFFS = ("call", "put", "digital_call", "digital_put")
METHODS = ("pathwise", "likelihood_ratio", "finite_difference")


def _payoff(kind, terminal, k):
    if kind == "call":
        return np.maximum(terminal - k, 0)
    if kind == "put":
        return np.maximum(k - terminal, 0)
    if kind == "digital_call":
        return (terminal > k).astype(float)
    if kind == "digital_put":
        return (terminal < k).astype(float)
    raise ValueError(f"Unknown payoff. Use one of {', '.join(PAYOFFS)}")


def _summary(samples):
    samples = np.asarray(samples, float)
    error = float(samples.std(ddof=1)/sqrt(samples.size))
    return dict(value=float(samples.mean()), standard_error=error)


def mc_sensitivities(s, k, t, r, q, v, *, payoff="call", method="pathwise", paths=200_000, seed=0,
                     antithetic=True, bump=1e-2):
    """Estimate price, delta, gamma and vega with standard errors.

    bump is the relative spot bump, and the absolute volatility bump, for finite differences.
    Unavailable combinations are reported as None with a reason in "unavailable".
    """
    if min(s, k, t, v) <= 0 or not np.isfinite([s, k, t, r, q, v]).all():
        raise ValueError("Finite inputs with positive spot, strike, maturity and volatility required")
    if method not in METHODS:
        raise ValueError(f"Unknown sensitivity method. Use one of {', '.join(METHODS)}")
    if payoff not in PAYOFFS:
        raise ValueError(f"Unknown payoff. Use one of {', '.join(PAYOFFS)}")
    if not 1_000 <= paths <= 5_000_000:
        raise ValueError("Use between 1,000 and 5,000,000 paths")
    if not 1e-5 <= bump <= .2:
        raise ValueError("Finite-difference bump must lie in [1e-5, 0.2]")
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(paths//2 if antithetic else paths)
    if antithetic:
        z = np.concatenate([z, -z])
    root = sqrt(t)
    discount = exp(-r*t)

    def terminal(spot, vol):
        return spot*np.exp((r - q - .5*vol*vol)*t + vol*root*z)

    st = terminal(s, v)
    value = discount*_payoff(payoff, st, k)
    result = dict(method=method, payoff=payoff, paths=int(z.size), seed=seed, antithetic=antithetic,
                  price=_summary(_pair(value, antithetic)), unavailable={})

    if method == "pathwise":
        if payoff.startswith("digital"):
            for name in ("delta", "gamma", "vega"):
                result[name] = None
                result["unavailable"][name] = "The payoff is discontinuous, so its pathwise derivative is zero almost surely."
            return result
        itm = (st > k) if payoff == "call" else (st < k)
        sign = 1. if payoff == "call" else -1.
        # dS_T/dS0 = S_T/S0 and dS_T/dsigma = S_T (ln(S_T/S0) - (r-q+sigma^2/2) T)/sigma.
        delta = discount*sign*itm*st/s
        vega = discount*sign*itm*st*(np.log(st/s) - (r - q + .5*v*v)*t)/v
        result["delta"] = _summary(_pair(delta, antithetic))
        result["vega"] = _summary(_pair(vega, antithetic))
        result["gamma"] = None
        result["unavailable"]["gamma"] = ("The pathwise delta has a jump at the strike. Use the "
                                          "likelihood-ratio method for gamma.")
        return result

    if method == "likelihood_ratio":
        # Scores of the lognormal terminal density with respect to S0 and sigma.
        score_s = z/(s*v*root)
        score_v = (z*z - 1)/v - z*root
        second_s = (z*z - 1)/(s*s*v*v*t) - z/(s*s*v*root)
        result["delta"] = _summary(_pair(value*score_s, antithetic))
        result["gamma"] = _summary(_pair(value*second_s, antithetic))
        result["vega"] = _summary(_pair(value*score_v, antithetic))
        return result

    h = bump*s
    up, down = (discount*_payoff(payoff, terminal(x, v), k) for x in (s + h, s - h))
    result["delta"] = _summary(_pair((up - down)/(2*h), antithetic))
    result["gamma"] = _summary(_pair((up - 2*value + down)/(h*h), antithetic))
    vu, vd = (discount*_payoff(payoff, terminal(s, x), k) for x in (v + bump, max(v - bump, 1e-8)))
    result["vega"] = _summary(_pair((vu - vd)/(v + bump - max(v - bump, 1e-8)), antithetic))
    result["bump"] = bump
    return result


def digital_greeks(s, k, t, r, q, v, call=True):
    """Closed-form price, delta, gamma and vega of a cash-or-nothing digital paying 1."""
    w = v*sqrt(t)
    d1 = (log(s/k) + (r - q)*t)/w + w/2
    d2 = d1 - w
    disc = exp(-r*t)
    density = exp(-d2*d2/2)/sqrt(2*np.pi)
    sign = 1 if call else -1
    return dict(price=disc*float(ndtr(sign*d2)), delta=sign*disc*density/(s*w),
                gamma=-sign*disc*density*d1/(s*s*w*w), vega=-sign*disc*density*d1/v)


def _pair(samples, antithetic):
    """Average antithetic pairs so the standard error counts independent pairs."""
    if not antithetic:
        return samples
    half = samples.size//2
    return .5*(samples[:half] + samples[half:])


__all__ = ["mc_sensitivities", "digital_greeks", "PAYOFFS", "METHODS"]

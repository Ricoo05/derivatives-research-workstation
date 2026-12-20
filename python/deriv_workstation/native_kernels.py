"""Native C++ kernels beyond European pricing: Heston QE-M and discretely monitored Asian options.

They are available only when the compiled extension loads (DERIVWS_ENGINE native or
auto-detected). Each Monte Carlo result is (estimate, standard error) and is
identical for any worker count, because blocks are seeded independently.
"""
from . import ENGINE

try:
    from . import _native
except ImportError:  # pragma: no cover - exercised on hosts without the extension
    _native = None

AVAILABLE = ENGINE == "C++20" and _native is not None and hasattr(_native, "heston_monte_carlo")


def _require():
    if not AVAILABLE:
        raise RuntimeError("Native kernels need the compiled C++ extension (DERIVWS_ENGINE=native)")


def heston_monte_carlo(s, k, t, r, q, call, params, *, steps=64, paths=200_000, seed=0, workers=1):
    """European option under Heston by Andersen QE-M. params = (kappa, theta, xi, rho, v0)."""
    _require()
    contract = _native.Contract(s, k, t, r, q, .2, call)  # volatility is unused by this kernel
    return _native.heston_monte_carlo(contract, *map(float, params), steps, paths, seed, workers)


def geometric_asian(s, k, t, r, q, v, call=True, fixings=12):
    _require()
    return _native.geometric_asian(_native.Contract(s, k, t, r, q, v, call), fixings)


def asian_monte_carlo(s, k, t, r, q, v, call=True, *, fixings=12, paths=200_000, seed=0, workers=1,
                      control_variate=True):
    """Arithmetic Asian on equally spaced fixings t/n, ..., t, optionally with the geometric control variate."""
    _require()
    return _native.asian_monte_carlo(_native.Contract(s, k, t, r, q, v, call), fixings, paths, seed, workers,
                                     control_variate)

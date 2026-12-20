"""Local derivatives research engine. Rates, yields and volatilities are decimals."""
import os
if os.environ.get("DERIVWS_ENGINE") == "numpy":
    from .reference import Contract, digital, monte_carlo, price
    ENGINE = "NumPy reference"
else:
    try:
        from ._native import Contract, digital, monte_carlo, price
        ENGINE = "C++20"
    except ImportError:
        if os.environ.get("DERIVWS_ENGINE") == "native":
            raise
        from .reference import Contract, digital, monte_carlo, price
        ENGINE = "NumPy reference"

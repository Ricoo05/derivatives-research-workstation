"""Validate the rates code against real 2025 US Treasury curves.

Three checks, from exact to empirical:

1. The Svensson zero-yield formula applied to the Federal Reserve's published
   parameters reproduces its published zero yields to their 4-decimal rounding.
2. Converting those zero curves to semiannual par yields with the same par
   formula as deriv_workstation.rates reproduces the Federal Reserve's published par
   yields to rounding.
3. Bootstrapping each Treasury par curve with deriv_workstation.rates reprices every
   quote. Its zero rates are then compared with the Federal Reserve's fitted
   zeros. The two sources use different securities and fitting methods, so the
   differences are reported, not asserted to vanish.

Bills of 6 months or less are treated as single-payment instruments with
simple yield, P = 1/(1 + y t). Coupon tenors are semiannual par bonds. The
stored files and their provenance are in research/data.
"""
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from deriv_workstation.rates import Deposit, Swap, bootstrap, par_swap_rate

DATA = Path(__file__).resolve().parent / "data"
TENORS = {"1 Mo": 1/12, "1.5 Month": 1.5/12, "2 Mo": 2/12, "3 Mo": .25, "4 Mo": 4/12, "6 Mo": .5, "1 Yr": 1.,
          "2 Yr": 2., "3 Yr": 3., "5 Yr": 5., "7 Yr": 7., "10 Yr": 10., "20 Yr": 20., "30 Yr": 30.}
ZERO_MATURITIES = (1, 2, 3, 5, 7, 10, 20, 30)
PAR_MATURITIES = (2, 3, 5, 7, 10, 20, 30)


def load_treasury(path=DATA / "treasury-par-2025.csv"):
    """{iso date: {tenor in years: par yield as a decimal}}."""
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    header = rows[0]
    unknown = [c for c in header[1:] if c not in TENORS]
    if header[0] != "Date" or unknown:
        raise ValueError(f"Unexpected Treasury columns {unknown or header[:1]}")
    curves = {}
    for row in rows[1:]:
        day = datetime.strptime(row[0], "%m/%d/%Y").date().isoformat()
        curves[day] = {TENORS[c]: float(v)/100 for c, v in zip(header[1:], row[1:]) if v.strip()}
    return dict(sorted(curves.items()))


def load_gsw(path=DATA / "gsw-2025.csv"):
    """{iso date: {column: value}} with yields in percent, as published."""
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return {row["Date"]: {k: float(v) for k, v in row.items() if k != "Date"} for row in reader}


def svensson_zero(params, years):
    """Continuously compounded zero yield in percent from Svensson parameters."""
    a, b = years/params["TAU1"], years/params["TAU2"]
    level = (1 - np.exp(-a))/a
    return (params["BETA0"] + params["BETA1"]*level + params["BETA2"]*(level - np.exp(-a))
            + params["BETA3"]*((1 - np.exp(-b))/b - np.exp(-b)))


def semiannual_par(discount, years):
    """Coupon-equivalent par yield in percent from a discount function of time in years."""
    annuity = sum(discount(k/2) for k in range(1, int(round(2*years)) + 1))/2
    return 100*(1 - discount(years))/annuity


def bootstrap_treasury(quotes):
    instruments = [Deposit(t, y) if t <= .5 else Swap(t, y, 2) for t, y in sorted(quotes.items())]
    return bootstrap(instruments), instruments


def run(treasury=None, gsw=None):
    treasury = treasury if treasury is not None else load_treasury()
    gsw = gsw if gsw is not None else load_gsw()
    common = [d for d in treasury if d in gsw]
    svensson_error = par_error = repricing_error = 0.
    zero_diff = {n: [] for n in ZERO_MATURITIES}
    source_par_diff = {n: [] for n in PAR_MATURITIES}
    for day in common:
        params = gsw[day]
        for n in range(1, 31):
            svensson_error = max(svensson_error, abs(svensson_zero(params, n) - params[f"SVENY{n:02d}"]))
            discount = lambda t, p=params: np.exp(-svensson_zero(p, t)/100*t)  # noqa: E731
            par_error = max(par_error, abs(semiannual_par(discount, n) - params[f"SVENPY{n:02d}"]))
        curve, instruments = bootstrap_treasury(treasury[day])
        repricing_error = max(repricing_error, max(abs(par_swap_rate(curve, i.maturity, 2) - i.rate)
                                                   for i in instruments if isinstance(i, Swap)))
        for n in ZERO_MATURITIES:
            zero_diff[n].append(1e4*(curve.zero(n) - params[f"SVENY{n:02d}"]/100))
        for n in PAR_MATURITIES:
            source_par_diff[n].append(1e4*(treasury[day][n] - params[f"SVENPY{n:02d}"]/100))

    def summary(values):
        v = np.array(values)
        return dict(mean_bp=float(v.mean()), median_abs_bp=float(np.median(abs(v))),
                    p95_abs_bp=float(np.quantile(abs(v), .95)), max_abs_bp=float(abs(v).max()))
    return dict(days=len(common), first=common[0], last=common[-1],
                svensson_zero_max_error_pct=float(svensson_error), par_conversion_max_error_pct=float(par_error),
                bootstrap_repricing_max_error=float(repricing_error),
                zero_vs_gsw={n: summary(v) for n, v in zero_diff.items()},
                treasury_par_vs_gsw_par={n: summary(v) for n, v in source_par_diff.items()})


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=2))

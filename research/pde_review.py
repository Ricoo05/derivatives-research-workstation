"""Compare fixed and workstation grids on the same synthetic European contracts."""
from itertools import product
import json
from statistics import median

from backend.workflows import european_grid
from deriv_workstation import Contract, ENGINE, price
from deriv_workstation.pde import european_pde


def review():
    cases = product((75, 95, 100, 105, 150), (.02, .25, 1., 5.),
                    ((-.05, .03), (0., 0.), (.10, .01)), (.01, .20, .50, 1.))
    results = {"fixed": [], "workstation": []}
    for strike, years, (rate, dividend), vol in cases:
        inputs = (100, strike, years, rate, dividend, vol, True)
        reference = price(Contract(*inputs))
        grids = {"fixed": dict(n=200, steps=150), "workstation": european_grid(vol, years)}
        for label, grid in grids.items():
            value = european_pde(*inputs, **grid)
            results[label].append(dict(
                strike=strike, years=years, rate=rate, dividend=dividend, vol=vol,
                grid=grid, reference=reference, value=value, error=abs(value-reference),
            ))

    summary = dict(reference_engine=ENGINE, spot=100, contract="synthetic European call")
    for label, rows in results.items():
        summary[label] = dict(
            cases=len(rows), median_absolute_error=median(row["error"] for row in rows),
            above_one_cent=sum(row["error"] > .01 for row in rows),
            largest_error_case=max(rows, key=lambda row: row["error"]),
        )
    return summary


if __name__ == "__main__":
    print(json.dumps(review(), indent=2, allow_nan=False))

"""Full-revaluation scenario matrices for a single-underlying option book."""

from dataclasses import dataclass
from itertools import permutations
from math import fsum

import numpy as np

from . import Contract, price
from .risk import book


@dataclass(frozen=True)
class MarketStress:
    name: str
    spot_move: float
    volatility_move: float
    rate_move: float

    def __post_init__(self):
        if (not self.name.strip() or not np.isfinite([self.spot_move, self.volatility_move, self.rate_move]).all()
                or self.spot_move <= -1):
            raise ValueError("Require a scenario name, finite shocks and a spot move greater than -100%")


def _factor_contributions(values):
    # Average the incremental revaluation over all six orders of applying the three shocks.
    contribution = np.zeros((3, values.shape[1]))
    for order in permutations(range(3)):
        present = 0
        for factor in order:
            next_mask = present | (1 << factor)
            contribution[factor] += (values[next_mask] - values[present])/6
            present = next_mask
    return contribution


def scenario_matrix(spot, rate, dividend, volatility, positions, stresses):
    """Apply relative spot and absolute annualized volatility and flat-rate shocks.

    Returns before/after values, a local Greek approximation, and exact instrument
    contributions by factor averaged across bump order. The portfolio is frozen
    at its current marks and maturities. All scenarios are hypothetical.
    """
    if not np.isfinite([spot, rate, dividend, volatility]).all() or min(spot, volatility) <= 0:
        raise ValueError("Require positive spot and starting volatility and finite rates")
    stresses = tuple(stresses)
    if not stresses or len({stress.name.strip() for stress in stresses}) != len(stresses):
        raise ValueError("Scenario names must be distinct")
    base = book(spot, rate, dividend, volatility, positions)
    if not base:
        raise ValueError("Scenario analysis requires at least one position")
    values = np.empty((8, len(base)))
    values[0] = [row["value"] for row in base]
    reports = []
    for scenario in stresses:
        shocked_spot = spot*(1+scenario.spot_move)
        shocked_volatility = volatility+scenario.volatility_move
        shocked_rate = rate+scenario.rate_move
        if shocked_volatility < 0:
            raise ValueError(f"{scenario.name}: stressed volatility must be nonnegative")
        for mask in range(1, 8):
            local_spot = shocked_spot if mask & 1 else spot
            local_vol = shocked_volatility if mask & 2 else volatility
            local_rate = shocked_rate if mask & 4 else rate
            values[mask] = [
                row["quantity"] * price(Contract(
                    local_spot, row["strike"], row["years"], local_rate, dividend, local_vol, row["call"],
                )) for row in base
            ]
        contribution = _factor_contributions(values)
        pnl = values[-1]-values[0]
        ds = shocked_spot-spot
        approximation = [
            row["delta"]*ds + .5*row["gamma"]*ds**2
            + row["vega"]*scenario.volatility_move + row["rho"]*scenario.rate_move
            for row in base
        ]
        reports.append(dict(
            name=scenario.name.strip(), spot=shocked_spot, volatility=shocked_volatility, rate=shocked_rate,
            value=fsum(values[-1]), pnl=fsum(pnl), approximation=fsum(approximation),
            factor_contribution=[fsum(row) for row in contribution],
            instruments=[dict(value=float(value), pnl=float(change), approximation=float(approx),
                              factor_contribution=attribution.tolist())
                         for value, change, approx, attribution in zip(
                             values[-1], pnl, approximation, contribution.T, strict=True,
                         )],
        ))
    return dict(base_value=fsum(values[0]), base=base, scenarios=reports)

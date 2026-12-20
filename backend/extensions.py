"""Request schemas and handlers for the rates, FX and credit research extensions."""
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from finos_core.credit import bootstrap_hazards, cds_legs, cva
from finos_core.fx import CONVENTIONS, atm_strike, delta, fx_forward, garman_kohlhagen, strike_from_delta
from finos_core.rates import (Deposit, Swap, bond_price, bond_risk, bond_yield, bootstrap, cap_price, flat_curve,
                              key_rate_dv01, par_swap_rate, swap_value)

from .schemas import StrictModel

LIMITS = ("Research use only: no holiday calendars, business-day adjustment or day counts beyond the "
          "supplied year fractions.")
Frequency = Literal[1, 2, 4, 12]


class RateQuote(StrictModel):
    kind: Literal["deposit", "swap"]
    maturity: float = Field(gt=0, le=50)
    rate: float = Field(ge=-.05, le=.3)
    frequency: Frequency = 1


class BondRequest(StrictModel):
    maturity: float = Field(gt=0, le=50)
    coupon: float = Field(ge=0, le=.3)
    frequency: Frequency = 2


class SwapRequest(StrictModel):
    maturity: float = Field(gt=0, le=50)
    fixed_rate: float = Field(ge=-.05, le=.3)
    frequency: Frequency = 1
    notional: float = Field(1e6, gt=0, le=1e10)
    payer: bool = True


class CapRequest(StrictModel):
    maturity: float = Field(gt=0, le=30)
    strike: float = Field(ge=-.05, le=.3)
    vol: float = Field(gt=0, le=5)
    model: Literal["black", "normal"] = "black"
    frequency: Frequency = 4
    notional: float = Field(1e6, gt=0, le=1e10)


class CurveRequest(StrictModel):
    quotes: list[RateQuote] = Field(min_length=1, max_length=40)
    bond: BondRequest | None = None
    swap: SwapRequest | None = None
    cap: CapRequest | None = None


class FXRequest(StrictModel):
    spot: float = Field(gt=0, le=1e5)
    years: float = Field(gt=0, le=30)
    rate_domestic: float = Field(ge=-.1, le=.5)
    rate_foreign: float = Field(ge=-.1, le=.5)
    vol: float = Field(gt=0, le=3)
    strike: float = Field(gt=0, le=1e5)
    call: bool = True
    convention: Literal["spot", "forward", "premium_adjusted_spot", "premium_adjusted_forward"] = "spot"


class SpreadQuote(StrictModel):
    maturity: float = Field(gt=0, le=30)
    spread: float = Field(gt=0, le=.5)


class ExposureProfile(StrictModel):
    times: list[float] = Field(min_length=2, max_length=400)
    expected_exposure: list[float] = Field(min_length=2, max_length=400)

    @model_validator(mode="after")
    def same_length(self):
        if len(self.times) != len(self.expected_exposure):
            raise ValueError("Exposure times and values must have the same length")
        return self


class CreditRequest(StrictModel):
    rate: float = Field(ge=-.05, le=.3, description="Flat continuously compounded discount rate.")
    quotes: list[SpreadQuote] = Field(min_length=1, max_length=20)
    recovery: float = Field(.4, ge=0, lt=1)
    frequency: Frequency = 4
    exposure: ExposureProfile | None = None


def _instrument(quote):
    return Deposit(quote.maturity, quote.rate) if quote.kind == "deposit" else Swap(quote.maturity, quote.rate,
                                                                                    quote.frequency)


def curve_analytics(spec: CurveRequest):
    instruments = [_instrument(q) for q in spec.quotes]
    curve = bootstrap(instruments)
    horizon = max(curve.times)
    grid = np.linspace(horizon/120, horizon, 120)
    step = min(.25, horizon/120)
    result = dict(
        nodes=[dict(maturity=t, discount=d, zero=curve.zero(t)) for t, d in zip(curve.times, curve.discounts)],
        grid=dict(years=grid.tolist(), zero=[curve.zero(t) for t in grid],
                  forward=[curve.forward(t, t + step) for t in grid], forward_tenor=step),
        repricing=[dict(maturity=i.maturity, kind=type(i).__name__.lower(), quote=i.rate,
                        model=par_swap_rate(curve, i.maturity, i.frequency) if isinstance(i, Swap)
                        else (1/curve.discount(i.maturity) - 1)/i.maturity) for i in instruments],
        limitations=LIMITS + " Single curve for discounting and projection.",
    )
    if spec.bond is not None:
        b = spec.bond
        dirty = bond_price(curve, b.maturity, b.coupon, b.frequency)
        result["bond"] = dict(price=dirty, ytm=bond_yield(dirty, b.maturity, b.coupon, b.frequency),
                              **{k: v for k, v in bond_risk(b.maturity, b.coupon,
                                                            bond_yield(dirty, b.maturity, b.coupon, b.frequency),
                                                            b.frequency).items() if k != "price"},
                              key_rate_dv01=key_rate_dv01(instruments, lambda c: bond_price(c, b.maturity, b.coupon,
                                                                                           b.frequency)))
    if spec.swap is not None:
        w = spec.swap
        pricer = lambda c: swap_value(c, w.maturity, w.fixed_rate, w.frequency, w.notional, w.payer)  # noqa: E731
        result["swap"] = dict(value=pricer(curve), par_rate=par_swap_rate(curve, w.maturity, w.frequency),
                              key_rate_dv01=key_rate_dv01(instruments, pricer))
    if spec.cap is not None:
        c = spec.cap
        cap = cap_price(curve, c.maturity, c.strike, c.vol, c.frequency, c.model, notional=c.notional)
        floor = cap_price(curve, c.maturity, c.strike, c.vol, c.frequency, c.model, floor=True, notional=c.notional)
        result["cap"] = dict(cap=cap["value"], floor=floor["value"], caplets=cap["caplets"], model=c.model)
    return result


def fx_analytics(spec: FXRequest):
    args = spec.spot, spec.years, spec.rate_domestic, spec.rate_foreign, spec.vol
    strikes = {}
    for convention in CONVENTIONS:
        row = {}
        for label, target, call in (("call_25", .25, True), ("put_25", -.25, False),
                                    ("call_10", .10, True), ("put_10", -.10, False)):
            try:
                row[label] = strike_from_delta(target, *args, call, convention)
            except ValueError as exc:
                row[label] = None
                row.setdefault("unavailable", {})[label] = str(exc)
        strikes[convention] = row
    return dict(
        forward=fx_forward(spec.spot, spec.years, spec.rate_domestic, spec.rate_foreign),
        price=garman_kohlhagen(spec.spot, spec.strike, spec.years, spec.rate_domestic, spec.rate_foreign,
                               spec.vol, spec.call),
        deltas={c: delta(spec.spot, spec.strike, spec.years, spec.rate_domestic, spec.rate_foreign, spec.vol,
                         spec.call, c) for c in CONVENTIONS},
        delta=delta(spec.spot, spec.strike, spec.years, spec.rate_domestic, spec.rate_foreign, spec.vol,
                    spec.call, spec.convention),
        convention=spec.convention,
        strikes_from_delta=strikes,
        atm=dict(forward=atm_strike(*args, "forward"), delta_neutral=atm_strike(*args),
                 delta_neutral_premium_adjusted=atm_strike(*args, premium_adjusted=True)),
        price_units="Domestic currency per unit of foreign notional",
        limitations="Flat volatility. No smile construction from risk reversals and butterflies.",
    )


def credit_analytics(spec: CreditRequest):
    discount = flat_curve(spec.rate, horizon=max(50., 2*max(q.maturity for q in spec.quotes)))
    quotes = [(q.maturity, q.spread) for q in spec.quotes]
    credit = bootstrap_hazards(discount, quotes, spec.recovery, spec.frequency)
    horizon = max(m for m, _ in quotes)
    grid = np.linspace(0, horizon, 121)
    result = dict(
        hazards=[dict(until=t, hazard=h) for t, h in zip(credit.times, credit.hazards)],
        survival=dict(years=grid.tolist(), probability=credit.survival(grid).tolist()),
        cds=[dict(maturity=m, quote=s, **cds_legs(discount, credit, m, spec.recovery, spec.frequency))
             for m, s in quotes],
        recovery=spec.recovery,
        limitations=LIMITS + " Piecewise-constant hazards, fixed recovery, default independent of rates.",
    )
    if spec.exposure is not None:
        e = spec.exposure
        result["cva"] = cva(discount, credit, e.times, e.expected_exposure, spec.recovery)
        result["cva"]["assumptions"] = "Unilateral, exposure independent of default (no wrong-way risk), no collateral."
    return result

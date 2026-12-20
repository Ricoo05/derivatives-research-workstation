"""Request schemas and handlers for the rates, FX and credit research extensions."""
from datetime import date as _date, timedelta
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from deriv_workstation.credit import bootstrap_hazards, cds_legs, cva
from deriv_workstation.fx import CONVENTIONS, atm_strike, delta, fx_forward, garman_kohlhagen, strike_from_delta
from deriv_workstation.rates import (Deposit, Swap, bond_price, bond_risk, bond_yield, bootstrap, cap_price, flat_curve,
                              key_rate_dv01, par_swap_rate, swap_value)

from deriv_workstation.conventions import Calendar, schedule, year_fraction
from deriv_workstation.exposure import HullWhite, cva_wrong_way, fx_forward_values, payer_swap_values, profile
from deriv_workstation.fx_smile import FXSmile
from deriv_workstation.multicurve import (Conventions, DepositQuote, FRAQuote, OISQuote, SwapQuote, bootstrap_ois,
                                   bootstrap_projection, fra_dates, ois_par_rate, swap_par_rate)
from deriv_workstation.multicurve import swap_value as _dual_swap_value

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


# ---- Conventions, multi-curve, FX smile and exposure -------------------------------------------
CalendarName = Literal["weekends", "us_settlement", "target"]
BusinessDay = Literal["following", "modified_following", "preceding", "modified_preceding", "unadjusted"]
DayCount = Literal["act360", "act365f", "thirty360", "thirty_e_360", "act_act_isda"]


class ScheduleRequest(StrictModel):
    effective: _date
    termination: _date
    months: int = Field(ge=1, le=120)
    calendars: list[CalendarName] = Field(default_factory=lambda: ["weekends"], min_length=1, max_length=3)
    convention: BusinessDay = "modified_following"
    end_of_month: bool = False
    day_count: DayCount = "act360"


def schedule_analytics(spec: ScheduleRequest):
    if (spec.termination - spec.effective).days > 366*60:
        raise ValueError("Schedules are limited to 60 years")
    calendar = Calendar(*spec.calendars)
    dates = schedule(spec.effective, spec.termination, spec.months, calendar, spec.convention,
                     end_of_month=spec.end_of_month)
    periods = [dict(start=a.isoformat(), end=b.isoformat(), days=(b - a).days,
                    accrual=year_fraction(a, b, spec.day_count)) for a, b in zip(dates[:-1], dates[1:])]
    return dict(dates=[d.isoformat() for d in dates], periods=periods, day_count=spec.day_count,
                calendars=spec.calendars, convention=spec.convention,
                limitations="Calendars cover 1990-2099 and follow QuantLib's US settlement and TARGET rules.")


class OISItem(StrictModel):
    months: int = Field(ge=1, le=600)
    rate: float = Field(ge=-.05, le=.3)


class FRAItem(StrictModel):
    start_months: int = Field(ge=1, le=120)
    rate: float = Field(ge=-.05, le=.3)


class SwapItem(StrictModel):
    years: int = Field(ge=1, le=50)
    rate: float = Field(ge=-.05, le=.3)


class DualSwapRequest(StrictModel):
    years: int = Field(ge=1, le=50)
    fixed_rate: float = Field(ge=-.05, le=.3)
    notional: float = Field(1e6, gt=0, le=1e10)
    payer: bool = True


class MultiCurveRequest(StrictModel):
    reference_date: _date
    calendars: list[CalendarName] = Field(default_factory=lambda: ["us_settlement"], min_length=1, max_length=3)
    ois: list[OISItem] = Field(min_length=1, max_length=40)
    deposit: float | None = Field(None, ge=-.05, le=.3)
    fras: list[FRAItem] = Field(default_factory=list, max_length=20)
    swaps: list[SwapItem] = Field(default_factory=list, max_length=40)
    swap: DualSwapRequest | None = None


def multicurve_analytics(spec: MultiCurveRequest):
    conv = Conventions(calendar=tuple(spec.calendars))
    if not conv.cal().is_business_day(spec.reference_date):
        raise ValueError("The reference date must be a business day on the chosen calendars")
    discount = bootstrap_ois(spec.reference_date, [OISQuote(q.months, q.rate) for q in spec.ois], conv)
    projection = bootstrap_projection(discount, DepositQuote(spec.deposit) if spec.deposit is not None else None,
                                      [FRAQuote(q.start_months, q.rate) for q in spec.fras],
                                      [SwapQuote(q.years, q.rate) for q in spec.swaps], conv)
    horizon = max(discount.dates[-1], projection.dates[-1])
    span = (horizon - spec.reference_date).days
    days = [spec.reference_date + timedelta(days=int(round(span*i/100))) for i in range(1, 101)]
    grid = []
    for day in days:
        end = conv.tenor_end(day, conv.index_months)
        grid.append(dict(date=day.isoformat(), ois_zero=discount.zero(day), projection_zero=projection.zero(day),
                         forward_3m=projection.forward(day, end), ois_forward_3m=discount.forward(day, end)))
    repricing = [dict(kind="ois", tenor=f"{q.months}M", quote=q.rate, model=ois_par_rate(discount, q.months, conv))
                 for q in spec.ois]
    if spec.deposit is not None:
        start, end = spec.reference_date, conv.tenor_end(spec.reference_date, conv.index_months)
        repricing.append(dict(kind="deposit", tenor="3M", quote=spec.deposit, model=projection.forward(start, end)))
    for q in spec.fras:
        start, end = fra_dates(spec.reference_date, q.start_months, conv)
        repricing.append(dict(kind="fra", tenor=f"{q.start_months}x{q.start_months + 3}", quote=q.rate,
                              model=projection.forward(start, end)))
    for q in spec.swaps:
        repricing.append(dict(kind="swap", tenor=f"{q.years}Y", quote=q.rate,
                              model=swap_par_rate(discount, projection, q.years, conv)))
    result = dict(
        discount_nodes=[dict(date=d.isoformat(), discount=v) for d, v in zip(discount.dates, discount.discounts)],
        projection_nodes=[dict(date=d.isoformat(), discount=v) for d, v in zip(projection.dates, projection.discounts)],
        grid=grid, repricing=repricing,
        conventions=dict(ois="annual ACT/360, compounded overnight", index="3M ACT/360",
                         swap_fixed="semiannual 30/360", business_day=conv.business_day, settlement_days=0),
        limitations="Zero settlement lag; par floating coupons; log-linear discount interpolation in ACT/365F time.",
    )
    if spec.swap is not None:
        s = spec.swap
        result["swap"] = dict(value=_dual_swap_value(discount, projection, s.years, s.fixed_rate, s.notional, s.payer,
                                                     conv),
                              par_rate=swap_par_rate(discount, projection, s.years, conv),
                              single_curve_par_rate=swap_par_rate(projection, projection, s.years, conv))
    return result


class SmileRequest(StrictModel):
    spot: float = Field(gt=0, le=1e5)
    years: float = Field(gt=0, le=30)
    rate_domestic: float = Field(ge=-.1, le=.5)
    rate_foreign: float = Field(ge=-.1, le=.5)
    atm_vol: float = Field(gt=0, le=3)
    risk_reversal: float = Field(ge=-1, le=1)
    butterfly: float = Field(ge=-.5, le=1)
    convention: Literal["spot", "forward", "premium_adjusted_spot", "premium_adjusted_forward"] = "spot"
    strangle: Literal["smile", "market"] = "smile"
    points: int = Field(41, ge=5, le=201)


def smile_analytics(spec: SmileRequest):
    smile = FXSmile(spec.spot, spec.years, spec.rate_domestic, spec.rate_foreign, spec.atm_vol, spec.risk_reversal,
                    spec.butterfly, spec.convention, spec.strangle)
    (k_put, _), _, (k_call, _) = smile.pillars
    strikes = np.exp(np.linspace(np.log(k_put) - .6*np.log(k_call/k_put), np.log(k_call) + .6*np.log(k_call/k_put),
                                 spec.points))
    grid = []
    for k in strikes:
        try:
            vol = smile.vol(float(k))
            grid.append(dict(strike=float(k), vol=vol, first_order_vol=smile.first_order_vol(float(k))))
        except ValueError as exc:
            grid.append(dict(strike=float(k), vol=None, first_order_vol=smile.first_order_vol(float(k)),
                             unavailable=str(exc)))
    return dict(pillars=smile.strikes_and_vols(), smile_butterfly=smile.smile_butterfly, grid=grid,
                method="Castagna-Mercurio vanna-volga (exact pillar replication)",
                limitations="Far-wing vanna-volga prices can leave arbitrage bounds; those strikes are unavailable.")


class ExposureRequest(StrictModel):
    product: Literal["fx_forward", "payer_swap"]
    maturity: float = Field(gt=0, le=30)
    notional: float = Field(1e6, gt=0, le=1e10)
    paths: int = Field(50_000, ge=1_000, le=200_000)
    seed: int = Field(0, ge=0, le=2147483647)
    steps_per_year: int = Field(4, ge=1, le=52)
    spot: float = Field(1., gt=0, le=1e5)
    strike: float = Field(1.05, gt=0, le=1e5)
    rate_domestic: float = Field(.035, ge=-.1, le=.5)
    rate_foreign: float = Field(.02, ge=-.1, le=.5)
    vol: float = Field(.1, gt=0, le=3)
    curve: list[RateQuote] = Field(default_factory=list, max_length=40)
    fixed_rate: float = Field(.039, ge=-.05, le=.3)
    mean_reversion: float = Field(.05, gt=0, le=2)
    rate_vol: float = Field(.01, gt=0, le=.2)
    spreads: list[SpreadQuote] = Field(min_length=1, max_length=20)
    recovery: float = Field(.4, ge=0, lt=1)
    rho: float = Field(0., ge=-1, le=1)
    quantile: float = Field(.975, ge=.5, lt=1)


def exposure_analytics(spec: ExposureRequest):
    steps = max(1, int(round(spec.maturity*spec.steps_per_year)))
    times = np.round(np.linspace(0, spec.maturity, steps + 1), 10)
    if spec.product == "fx_forward":
        values, discount, driver = fx_forward_values(spec.spot, spec.strike, spec.maturity, spec.rate_domestic,
                                                     spec.rate_foreign, spec.vol, times, spec.paths, spec.seed,
                                                     spec.notional)
        flat = spec.rate_domestic
    else:
        if not spec.curve:
            raise ValueError("A payer swap needs curve quotes")
        if abs(spec.maturity - round(spec.maturity)) > 1e-12:
            raise ValueError("Swap exposure uses annual resets, so the maturity must be a whole number of years")
        curve = bootstrap([_instrument(q) for q in spec.curve])
        model = HullWhite(curve, spec.mean_reversion, spec.rate_vol)
        x, discount, driver = model.simulate(times, spec.paths, spec.seed)
        values = payer_swap_values(model, times, x, spec.maturity, spec.fixed_rate, 1, spec.notional)
        flat = curve.zero(min(spec.maturity, max(curve.times)))
    credit = bootstrap_hazards(flat_curve(flat, horizon=max(50., 2*spec.maturity)),
                               [(q.maturity, q.spread) for q in spec.spreads], spec.recovery)
    stats = profile(times, values, discount, spec.quantile)
    wrong_way = cva_wrong_way(times, values, discount, driver, credit, spec.recovery, spec.rho, seed=spec.seed + 1)
    return dict(profile=stats, cva=wrong_way, product=spec.product, paths=spec.paths, seed=spec.seed,
                model="GBM" if spec.product == "fx_forward" else "Hull-White one-factor (exact joint simulation)",
                limitations=("Gaussian copula between default and the exposure driver's terminal value; no "
                             "collateral, netting or margin period of risk. Credit curve discounting uses a flat "
                             "rate."))

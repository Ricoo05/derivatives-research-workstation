from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from deriv_workstation.merton import MertonJumps

class StrictModel(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)

class Position(StrictModel):
    strike:float=Field(gt=0,le=100000)
    years:float=Field(gt=0,le=10)
    call:bool=True
    quantity:float=Field(ge=-1e6,le=1e6)

class HestonParameters(StrictModel):
    kappa:float=Field(2,ge=.1,le=8)
    theta:float=Field(.04,ge=.005,le=.25)
    xi:float=Field(.35,ge=.05,le=1.5)
    rho:float=Field(-.65,ge=-.95,le=.95)
    v0:float=Field(.05,ge=.005,le=.25)

    @property
    def heston(self): return (self.kappa,self.theta,self.xi,self.rho,self.v0)

class AmericanMonteCarlo(StrictModel):
    steps: int = Field(50, ge=2, le=128)
    training_paths: int = Field(32_768, ge=1024, le=65_536)
    valuation_paths: int = Field(65_536, ge=1024, le=1_000_000)

class FFTSettings(StrictModel):
    model: Literal["BSM", "Heston", "Merton"] = "BSM"
    points: Literal[4096, 8192, 16384] = 8192
    damping: float = Field(1.5, ge=.2, le=4)

class MCSensitivitySettings(StrictModel):
    method: Literal["pathwise", "likelihood_ratio", "finite_difference"] = Field(
        "pathwise", description="Pathwise, likelihood-ratio or common-random-number finite-difference estimator.")
    payoff: Literal["vanilla", "digital"] = Field(
        "vanilla", description="The contract's call or put, or the cash-or-nothing digital with the same strike.")
    paths: int = Field(200_000, ge=1_000, le=2_000_000, multiple_of=2)
    bump: float = Field(1e-2, ge=1e-5, le=.2, description="Relative spot bump and absolute vol bump.")

class BasketAsset(StrictModel):
    spot: float = Field(ge=1, le=10000)
    dividend: float = Field(ge=0, le=.2)
    vol: float = Field(ge=0, le=1)
    quantity: float = Field(ge=0, le=1000)

class BasketSettings(StrictModel):
    assets: list[BasketAsset] = Field(default_factory=lambda: [
        BasketAsset(spot=95, dividend=.01, vol=.22, quantity=.45),
        BasketAsset(spot=110, dividend=.025, vol=.34, quantity=.55),
    ], min_length=2, max_length=6)
    correlation: list[Annotated[list[float], Field(min_length=2, max_length=6)]] = Field(
        default_factory=lambda: [[1., .55], [.55, 1.]], min_length=2, max_length=6,
    )

class SobolRun(StrictModel):
    points_per_scramble: Literal[256, 512, 1024, 2048, 4096, 8192, 16384] = 4096
    scrambles: int = Field(16, ge=8, le=32)

class AsianSettings(StrictModel):
    fixings: int = Field(12, ge=2, le=64)
    bridge: bool = True
    sobol: SobolRun = Field(default_factory=SobolRun)

class PathMonitoring(StrictModel):
    monitoring: Literal["continuous", "discrete"] = "continuous"
    dates: int = Field(50, ge=1, le=252)

class BarrierSettings(PathMonitoring):
    level: float = Field(90, gt=0, le=100000)
    direction: Literal["down", "up"] = "down"

class LookbackSettings(PathMonitoring):
    strike_type: Literal["floating", "fixed"] = "floating"
    prior_extremum: float | None = Field(None, gt=0, le=100000)

class SABRCalibrationSettings(StrictModel):
    beta: float = Field(.5, ge=0, le=1)
    initial_atm_scale: float = Field(.24, ge=1e-6, le=5)
    initial_nu: float = Field(.35, ge=0, le=5)
    initial_rho: float = Field(-.25, ge=-.999, le=.999)

class HestonCalibrationSettings(StrictModel):
    objective: Literal["price", "vega", "implied_vol"] = Field(
        "price", description="Price residuals, vega-weighted price residuals or implied-volatility residuals.")
    method: Literal["trf", "lm", "lbfgsb", "nelder_mead"] = Field(
        "trf", description="Bounded trust region, Levenberg-Marquardt on a box transform, L-BFGS-B or Nelder-Mead.")
    starts: int = Field(1, ge=1, le=16, description="The initial point plus starts-1 scrambled Sobol starts.")
    seed: int = Field(0, ge=0, le=2147483647)
    holdout_every: int = Field(0, ge=0, le=10, description=(
        "Hold out every n-th strike in each maturity for out-of-sample error. 0 fits all quotes."))
    max_evaluations: int = Field(150, ge=20, le=2000)

class HedgeComparisonSettings(StrictModel):
    base_intervals: int = Field(12, ge=1, le=12)
    paths: int = Field(8192, ge=128, le=16384)

class GreekHedgeSettings(StrictModel):
    near_strike_ratio: float = Field(.99, ge=.5, le=1.5)
    far_strike_ratio: float = Field(1.03, ge=.5, le=1.5)
    near_extension: float = Field(.35, ge=.05, le=2.)
    far_extension: float = Field(1., ge=.1, le=5.)
    stock_half_spread_bps: float = Field(1., ge=0, le=100)
    option_half_spread_bps: float = Field(15., ge=0, le=500)
    slippage_bps: float = Field(2., ge=0, le=100)
    option_limit: float = Field(20., gt=0, le=200)
    paths: int = Field(4096, ge=128, le=4096)

class RiskBacktestSettings(StrictModel):
    window: int = Field(126, ge=60, le=252)
    observations: int = Field(252, ge=60, le=504)
    decay: float = Field(.94, ge=.8, le=.999)

class StressCase(StrictModel):
    name: str = Field(min_length=1, max_length=36)
    spot_pct: float = Field(0., gt=-100, le=100)
    vol_points: float = Field(0., ge=-100, le=100)
    rate_bps: float = Field(0., ge=-1500, le=1500)

class MultiAssetPosition(Position):
    asset: int = Field(ge=0, le=2)

class MultiAssetRiskSettings(StrictModel):
    method: Literal["sample", "ewma"] = "sample"
    decay: float = Field(.94, ge=.8, le=.999)
    shrinkage: float = Field(.1, ge=0, le=1)
    positions: list[MultiAssetPosition] = Field(min_length=1, max_length=30)

class Settings(HestonParameters):
    multiasset_risk: MultiAssetRiskSettings | None = None
    stress_matrix: Annotated[list[StressCase], Field(min_length=1, max_length=8)] | None = None
    risk_backtest: RiskBacktestSettings | None = None
    greek_hedge: GreekHedgeSettings | None = None
    hedge_comparison: HedgeComparisonSettings | None = None
    ssvi_quotes: Literal["reference", "distorted"] | None = None
    sabr_calibration: SABRCalibrationSettings | None = None
    heston_calibration: HestonCalibrationSettings | None = Field(
        None, description="Optional Heston calibration objective, optimizer, multi-start and holdout settings.")
    barrier: BarrierSettings = Field(default_factory=BarrierSettings)
    lookback: LookbackSettings = Field(default_factory=LookbackSettings)
    sobol: SobolRun | None = Field(None, description="Optional Sobol comparison for European and basket options.")
    asian: AsianSettings = Field(default_factory=AsianSettings)
    basket: BasketSettings = Field(default_factory=BasketSettings)
    snapshot:Literal["SYN-EQ-01"]="SYN-EQ-01"
    model:Literal["Heston","GBM","Merton"]="Heston"
    jump_intensity: float = Field(.6, ge=0, le=50)
    mean_log_jump: float = Field(-.12, ge=-1.5, le=1.5)
    jump_vol: float = Field(.25, ge=0, le=1.)

    @property
    def jumps(self):
        return MertonJumps(self.jump_intensity, self.mean_log_jump, self.jump_vol)

    heston_scheme: Literal["full_truncation", "qe_m"] = Field(
        "full_truncation", description="Variance discretization for Heston workbench paths."
    )
    spot:float=Field(100,ge=1,le=10000)
    strike:float=Field(100,ge=1,le=10000)
    years:float=Field(1,ge=.02,le=5)
    rate:float=Field(.035,ge=-.1,le=.25)
    dividend:float=Field(.012,ge=0,le=.2)
    vol:float=Field(.2,ge=.01,le=1.)
    call:bool=True
    calibration_initial:HestonParameters|None=None
    exercise_style:Literal["european","american"]=Field(
        "european", description="Exercise style in the pricing laboratory."
    )
    american_mc: AmericanMonteCarlo | None = Field(
        None, description="Optional Longstaff–Schwartz comparison in the American pricing laboratory."
    )
    fft: FFTSettings | None = Field(None, description="Optional European strike-grid comparison.")
    mc_sensitivities: MCSensitivitySettings | None = Field(
        None, description="Optional Monte Carlo Greeks with standard errors for the European contract.")
    seed:int=Field(42,ge=0,le=2147483647)
    steps:int=Field(96,ge=8,le=512)
    paths:int=Field(65536,ge=1024,le=1000000,multiple_of=2)
    confidence:float=Field(.975,ge=.9,le=.995)
    days:int=Field(1,ge=1,le=20)
    physical_vol:float=Field(.24,ge=.01,le=1)
    shock:float=Field(-.1,ge=-.85,le=1.)
    vol_shock:float=Field(.06,ge=-.5,le=1)
    costs:float=Field(2,ge=0,le=100)
    positions:list[Position]=Field(default_factory=lambda:[Position(strike=100,years=1,quantity=10),Position(strike=95,years=.5,call=False,quantity=-6)],min_length=1,max_length=100)

Module=Literal["workbench","pricing","surface","calibration","risk","scenario","hedging","basket","asian","barrier","lookback"]
class Run(StrictModel):
    module:Module="workbench"
    settings:Settings=Field(default_factory=Settings)
    market_snapshot_id: str | None = Field(None, pattern=r"^csv-[0-9a-f]{64}$")

    @model_validator(mode="after")
    def supports_imported_chain(self):
        if self.market_snapshot_id is not None and (
            self.module != "calibration" or self.settings.sabr_calibration is not None
        ):
            raise ValueError("Imported call chains support Heston calibration only")
        return self

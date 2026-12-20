export type Module = 'workbench'|'pricing'|'surface'|'calibration'|'risk'|'scenario'|'hedging'|'basket'|'asian'|'barrier'|'lookback';
export const names:Record<Module,string>={workbench:'Research workbench',pricing:'Pricing laboratory',surface:'Volatility laboratory',calibration:'Calibration studio',risk:'Portfolio risk',scenario:'Scenario analysis',hedging:'Hedging laboratory',basket:'Basket laboratory',asian:'Asian laboratory',barrier:'Barrier laboratory',lookback:'Lookback laboratory'};
export interface Position {strike:number;years:number;quantity:number;call:boolean}
export type HestonInitial = Record<'kappa'|'theta'|'xi'|'rho'|'v0',number>;
export interface AmericanMonteCarlo {steps:number;training_paths:number;valuation_paths:number}
export interface LSMEstimate {
 value:number;
 standard_error:number;
 confidence_interval:[number,number]|null;
 raw_standard_error:number;
 training_paths:number;
 valuation_paths:number;
 exercise_steps:number;
 fitted_dates:number;
 early_exercise_fraction:number;
 positive_payoffs:number;
 control_coefficient:number;
 method:'longstaff_schwartz'|'analytical'|'immediate_exercise'|'deterministic'|'expired';
}
export const hestonSchemes = {
 full_truncation:'Full-truncation Euler',
 qe_m:'Quadratic exponential (QE-M)',
} as const;
type HestonScheme=keyof typeof hestonSchemes;
export interface FFTSettings {model:'BSM'|'Heston'|'Merton';points:number;damping:number}
export type MCSensitivityMethod='pathwise'|'likelihood_ratio'|'finite_difference';
export type MCSensitivityPayoff='vanilla'|'digital';
export interface MCSensitivitySettings{
 method:MCSensitivityMethod;
 payoff:MCSensitivityPayoff;
 paths:number;
 bump:number;
}
export interface MCSensitivityEstimate{value:number;standard_error:number}
export interface MCSensitivitiesResult{
 method:MCSensitivityMethod;
 payoff:string;
 paths:number;
 seed:number;
 antithetic:boolean;
 bump?:number;
 price:MCSensitivityEstimate|null;
 delta:MCSensitivityEstimate|null;
 gamma:MCSensitivityEstimate|null;
 vega:MCSensitivityEstimate|null;
 unavailable:Record<string,string>;
 reference:{price:number;delta:number;gamma:number;vega:number};
}
export interface FFTComparison {
 model:FFTSettings['model'];strikes:number[];prices:number[];reference:number[];
 grids:{points:number;frequency_step:number}[];
 jump_count_range?:[number,number];max_truncation_bound?:number;
 max_reference_difference:number;max_cutoff_difference:number;max_period_difference:number;
}
export interface BasketAsset {spot:number;dividend:number;vol:number;quantity:number}
export interface BasketSettings {assets:BasketAsset[];correlation:number[][]}
export interface SobolSettings {points_per_scramble:number;scrambles:number}
export interface SobolResult {
 value:number;standard_error:number;confidence_interval:[number,number]|null;confidence_level:number;
 points_per_scramble:number;valuation_paths:number;replicate_values:number[];
}
export interface AsianSettings {fixings:number;bridge:boolean;sobol:SobolSettings}
export interface AsianResult {sobol:SobolResult;fixing_times:number[];bridge:boolean}
export interface BasketResult {sobol?:SobolResult;
 estimate:{
  value:number;standard_error:number;confidence_interval:[number,number]|null;
  raw_value:number;raw_standard_error:number;valuation_paths:number;observations:number;
  pilot_paths:number;geometric_reference:number;control_coefficient:number;method:string;
 };
 correlation_rank:number;times:number[];spot_paths:number[][];
}
export interface PathMonitoring {monitoring:'continuous'|'discrete';dates:number}
export interface BarrierSettings extends PathMonitoring {level:number;direction:'down'|'up'}
export interface LookbackSettings extends PathMonitoring {strike_type:'floating'|'fixed';prior_extremum:number|null}
export interface LookbackResult {
 continuous:number;monitoring_times:number[]|null;strike_type:LookbackSettings['strike_type'];
 extremum:'minimum'|'maximum';prior_extremum:number;
 simulation:BarrierEstimate&{
   paths:number;observations:number;monitoring:PathMonitoring['monitoring'];monitoring_dates:number;mean_extremum:number;
 };
}
interface BarrierEstimate {value:number;standard_error:number;confidence_interval:[number,number]|null}
export interface BarrierResult {
 continuous:{knock_out:number;knock_in:number;vanilla:number};
 simulation:{
  knock_out:BarrierEstimate;knock_in:BarrierEstimate;vanilla_estimate:number;survival_probability:number;
  paths:number;observations:number;monitoring:BarrierSettings['monitoring'];monitoring_dates:number;
 };
 monitoring_times:number[]|null;
}
export interface SABRCalibrationSettings {beta:number;initial_atm_scale:number;initial_nu:number;initial_rho:number}
export type CalibrationObjective='price'|'vega'|'implied_vol';
export type CalibrationMethod='trf'|'lm'|'lbfgsb'|'nelder_mead';
export interface HestonCalibrationSettings{
 objective:CalibrationObjective;
 method:CalibrationMethod;
 starts:number;
 seed:number;
 holdout_every:number;
 max_evaluations:number;
}
export interface SABRParameters {alpha:number;beta:number;nu:number;rho:number}
export interface SABRCalibration {
 model:'SABR';snapshot:string;forward:number;maturity:number;strikes:number[];observed_volatilities:number[];
 initial:SABRParameters;parameters:SABRParameters;fitted_volatilities:number[];residuals:number[];
 rmse:number;weighted_rmse:number;max_error:number;success:boolean;message:string;evaluations:number;
 rank:number;condition:number|null;active_bounds:string[];
}
interface SSVIChecks {
 calendar_violations:number|null;monotonicity_violations:number|null;convexity_violations:number|null;
 lower_slope_violations:number|null;call_bound_violations:number;
}
export interface SSVIResult {
 model:'SSVI';snapshot:string;log_moneyness:number[];tenors:number[];plot_tenors:number[];plot_vol:number[][];
 observed_volatilities:number[][];observed_checks:SSVIChecks;fitted_checks:SSVIChecks;
 surface:{maturities:number[];atm_total_variances:number[];eta:number;rho:number};
 fitted_volatilities:number[][];residuals:number[][];rmse:number;max_error:number;
 success:boolean;message:string;evaluations:number;rank:number;condition:number|null;
}
export interface HedgeComparisonSettings {base_intervals:number;paths:number}
export interface GreekHedgeSettings {
 near_strike_ratio:number;far_strike_ratio:number;near_extension:number;far_extension:number;
 stock_half_spread_bps:number;option_half_spread_bps:number;slippage_bps:number;option_limit:number;paths:number;
}
export interface RiskBacktestSettings {window:number;observations:number;decay:number}
interface CoverageStatistic {statistic:number;p_value:number}
export type BacktestMethod='historical'|'delta_normal'|'delta_gamma'|'monte_carlo';
interface BacktestForecast {
 var:number[];es:number[];
 coverage:{observations:number;exceptions:number;exception_indices:number[];expected_exceptions:number;
   transitions:number[][];unconditional_coverage:CoverageStatistic;independence:CoverageStatistic|null;
   conditional_coverage:CoverageStatistic|null};
}
export interface RiskBacktestResult {
 model:'VaR backtest';snapshot:string;day_indices:number[];losses:number[];
 methods:Record<BacktestMethod,BacktestForecast>;daily_volatility:number[];forecast_spot:number[];
 confidence:number;window:number;decay:number;samples:number;stress_start:number;stress_end:number;
}
export interface StressCase {name:string;spot_pct:number;vol_points:number;rate_bps:number}
interface StressImpact {value:number;pnl:number;approximation:number;factor_contribution:number[]}
export interface StressMatrix {
 model:'Stress matrix';base_value:number;
 base:(Position&{value:number})[];
 scenarios:(StressImpact&{name:string;spot:number;volatility:number;rate:number;instruments:StressImpact[]})[];
}
export interface MultiAssetPosition extends Position {asset:number}
export interface MultiAssetRiskSettings {
 method:'sample'|'ewma';decay:number;shrinkage:number;positions:MultiAssetPosition[];
}
interface ComponentRisk {value:number;component_es:number;incremental_es:number}
export interface MultiAssetRiskResult {
 model:'Multi-asset risk';snapshot:string;value:number;var:number;es:number;delta_normal_var:number;
 confidence:number;days:number;rank:number;observations:number;losses:number[];
 covariance:number[][];correlation:(number|null)[][];
 rows:(MultiAssetPosition&ComponentRisk&{delta:number;vega:number})[];
 assets:(ComponentRisk&{name:string;gross_npv_share:number|null;delta_dollars:number})[];
}
export interface Settings {multiasset_risk?:MultiAssetRiskSettings|null;stress_matrix?:StressCase[]|null;risk_backtest?:RiskBacktestSettings|null;greek_hedge?:GreekHedgeSettings|null;hedge_comparison?:HedgeComparisonSettings|null;ssvi_quotes?:'reference'|'distorted'|null;sabr_calibration?:SABRCalibrationSettings|null;heston_calibration?:HestonCalibrationSettings|null;lookback?:LookbackSettings;barrier?:BarrierSettings;sobol?:SobolSettings|null;asian?:AsianSettings;basket?:BasketSettings;fft?:FFTSettings|null;mc_sensitivities?:MCSensitivitySettings|null;american_mc?:AmericanMonteCarlo|null;calibration_initial?:HestonInitial|null;exercise_style?:'european'|'american';snapshot:string;model:'Heston'|'GBM'|'Merton';jump_intensity?:number;mean_log_jump?:number;jump_vol?:number;heston_scheme?:HestonScheme;spot:number;strike:number;years:number;rate:number;dividend:number;vol:number;call:boolean;kappa:number;theta:number;xi:number;rho:number;v0:number;seed:number;steps:number;paths:number;confidence:number;days:number;physical_vol:number;shock:number;vol_shock:number;costs:number;positions:Position[]}
export interface Surface {strikes:number[];tenors:number[];vol:number[][];prices:number[][];violations:Record<string,number|null>}
export interface Estimate {paths:number;value:number;se:number;expected_positive_pairs:number;low:number|null;high:number|null}
export interface Pricing {sobol?:SobolResult;fft?:FFTComparison;mc_sensitivities?:MCSensitivitiesResult;analytical:number;pde:number;pde_grid:{n:number;steps:number};mc:Estimate;convergence:Estimate[];spots:number[];curve:number[];payoff:number[];greeks:Record<string,number>}
export interface AmericanPricing {
 exercise_style:'american';
 method:'backward_euler_policy_iteration';
 value:number;
 lsm?:LSMEstimate;
 european_reference:number;
 intrinsic:number;
 grid_refinement:{spatial_intervals:number;time_steps:number;value:number}[];
}
export interface Workbench {simulation_scheme?:HestonScheme|'exact';times:number[];paths:number[][];variance:number[][];terminal:number[];mean:number[];quantiles:number[][];surface:Surface;pricing:Pricing}
export interface CalibrationAttempt{
 start:number[];
 parameters:number[];
 cost:number;
 success:boolean;
 message:string;
 evaluations:number;
 iterations:number|null;
}
export interface Calibration {
 parameters:number[];success:boolean;message:string;rmse:number;evaluations:number;condition:number|null;rank:number;refinement_error:number;residuals:number[][];
 snapshot?:string;provenance?:string;symbol?:string;
 parameter_names?:string[];objective?:CalibrationObjective;method?:CalibrationMethod;termination?:string;
 iterations?:number|null;starts?:CalibrationAttempt[]|null;objective_rmse?:number;out_of_sample_rmse?:number|null;
 holdout_count?:number;standard_errors?:number[]|null;correlation?:(number|null)[][]|null;
 weakly_identified?:string[];active_bounds?:string[];degrees_of_freedom?:number;
 feller?:{value:number;satisfied:boolean};bounds?:{lower:number[];upper:number[]};
}
export interface Risk {rows:(Position & {unit:number;value:number;delta:number;gamma:number;vega:number})[];npv:number;delta:number;var:number;es:number;losses:number[];impact:number[];scenario_pnl:number;approximation:number;delta_normal_var:number}
interface HedgeMetrics {
 errors:number[];mean:number;rms:number;gross_rms:number;mean_cost:number;mean_financed_cost:number;
 loss_var:number;loss_es:number;
}
interface PairedGap {mean:number;standard_error:number;confidence_interval:[number,number]}
interface HedgeLedgerPoint {time:number;spot:number;liability:number;shares:number[];cash:number[];fees:number[];pnl:number[]}
export interface HedgeComparisonRun {
 steps:number;matched:HedgeMetrics;proxy:HedgeMetrics;paired_pnl_gap:PairedGap;
 paired_squared_error_gap:PairedGap;trace:HedgeLedgerPoint[];
}
export interface HedgeComparison {
 model:'Merton hedge comparison';premium:number;proxy_vol:number;paths:number;confidence:number;
 unhedged:HedgeMetrics;runs:HedgeComparisonRun[];
}
export type GreekHedgeStrategy='delta'|'delta_gamma'|'delta_vega'|'delta_gamma_vega';
export interface GreekHedgeStudy {
 model:'Greek hedge comparison';premium:number;paths:number;steps:number;confidence:number;
 hedge_options:{strike:number;years:number;call:boolean}[];
 strategies:Record<GreekHedgeStrategy,HedgeMetrics&{
   mean_spread:number;mean_slippage:number;limited_rebalances:number;paired_squared_error_vs_delta:PairedGap
 }>;
 unhedged:HedgeMetrics;
 trace:{time:number;spot:number;volatility:number;liability:number;option_marks:number[];positions:number[][];
   cash:number[];pnl:number[];delta:number[];gamma:number[];vega:number[];cumulative_cost:number[]}[];
}
export interface Hedge {trace:number[][];errors:number[];mean:number;rms:number;mean_cost:number;loss95:number}
export interface MarketSnapshotSummary{
 id:string;
 schema_version:number;
 symbol:string;
 provenance:string;
 source:string;
 as_of:string;
 currency:'USD';
}
export interface MarketSnapshot extends MarketSnapshotSummary{
 settings:{spot:number;rate:number;dividend:number};
 chain:{tenors:number[];strikes:number[];prices:number[][]};
}
export interface ModelCatalogExtension{
 name:'rates'|'fx'|'credit';
 endpoint:string;
 instruments?:string[];
 analytics?:string[];
 cap_models?:string[];
 conventions?:string[];
}
export type RatesFrequency=1|2|4|12;
export interface RateQuote{kind:'deposit'|'swap';maturity:number;rate:number;frequency:RatesFrequency}
export interface BondRequest{maturity:number;coupon:number;frequency:RatesFrequency}
export interface SwapRequest{maturity:number;fixed_rate:number;frequency:RatesFrequency;notional:number;payer:boolean}
export interface CapRequest{maturity:number;strike:number;vol:number;model:'black'|'normal';frequency:RatesFrequency;notional:number}
export interface CurveRequest{quotes:RateQuote[];bond?:BondRequest;swap?:SwapRequest;cap?:CapRequest}
export type FXConvention='spot'|'forward'|'premium_adjusted_spot'|'premium_adjusted_forward';
export interface FXRequest{
 spot:number;
 years:number;
 rate_domestic:number;
 rate_foreign:number;
 vol:number;
 strike:number;
 call:boolean;
 convention:FXConvention;
}
export interface FXStrikesFromDelta{
 call_25:number|null;
 put_25:number|null;
 call_10:number|null;
 put_10:number|null;
 unavailable?:Record<string,string>;
}
export interface FXResult{
 forward:number;
 price:number;
 deltas:Record<FXConvention,number>;
 delta:number;
 convention:string;
 strikes_from_delta:Record<string,FXStrikesFromDelta>;
 atm:{forward:number;delta_neutral:number;delta_neutral_premium_adjusted:number};
 price_units:string;
 limitations:string;
}
export interface SpreadQuote{maturity:number;spread:number}
export interface ExposureProfile{times:number[];expected_exposure:number[]}
export interface CreditRequest{
 rate:number;
 quotes:SpreadQuote[];
 recovery:number;
 frequency:RatesFrequency;
 exposure?:ExposureProfile;
}
export interface CreditResult{
 hazards:{until:number;hazard:number}[];
 survival:{years:number[];probability:number[]};
 cds:{maturity:number;quote:number;protection:number;risky_annuity:number;par_spread:number}[];
 recovery:number;
 limitations:string;
 cva?:{
  cva:number;
  contributions:{start:number;end:number;cva:number}[];
  assumptions:string;
 };
}
export interface KeyRateDV01{maturity:number;kind:string;dv01:number}
export interface CurveResult{
 nodes:{maturity:number;discount:number;zero:number}[];
 grid:{years:number[];zero:number[];forward:number[];forward_tenor:number};
 repricing:{maturity:number;kind:string;quote:number;model:number}[];
 limitations:string;
 bond?:{price:number;ytm:number;macaulay_duration:number;modified_duration:number;convexity:number;dv01:number;key_rate_dv01:KeyRateDV01[]};
 swap?:{value:number;par_rate:number;key_rate_dv01:KeyRateDV01[]};
 cap?:{cap:number;floor:number;caplets:{start:number;end:number;forward:number;value:number}[];model:'black'|'normal'};
}
export interface ModelCatalog{
 modules:Module[];
 simulation:Settings['model'][];
 european_fft:NonNullable<Settings['fft']>['model'][];
 exercise_styles:NonNullable<Settings['exercise_style']>[];
 calibration:{model:string;snapshots:string[];objectives?:string[];optimizers?:string[]}[];
 european_engine:string;
 extensions?:ModelCatalogExtension[];
}
export interface Result {spec:{module:Module;settings:Settings;market_snapshot_id?:string|null};engine:string;seconds:number;version:string;result:Workbench|Pricing|AmericanPricing|Surface|SSVIResult|Calibration|SABRCalibration|Risk|RiskBacktestResult|MultiAssetRiskResult|StressMatrix|Hedge|HedgeComparison|GreekHedgeStudy|BasketResult|AsianResult|BarrierResult|LookbackResult}
export type JobStatus='queued'|'running'|'cancelling'|'succeeded'|'failed'|'cancelled';
export interface JobView{
 id:string;
 module:Module;
 status:JobStatus;
 created:string;
 started:string|null;
 finished:string|null;
 payload:Result|null;
 error:string|null;
}
export const TERMINAL_JOB_STATUSES=new Set<JobStatus>(['succeeded','failed','cancelled']);
export function shouldUseJob(module:Module,settings:Settings):boolean{
 if(module==='calibration'||module==='risk'||module==='hedging'||module==='basket'||module==='asian'||module==='barrier'||module==='lookback')return true;
 if(module==='pricing')return settings.paths>=100000||(settings.exercise_style!=='american'&&(settings.sobol!==null||(settings.mc_sensitivities?.paths??0)>=500000))||settings.american_mc!==null;
 return false;
}
export const num=(n:number,d=4)=>n.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
export async function api<T>(route:string,data?:unknown,init?:RequestInit):Promise<T>{
 const response=await fetch('/api/'+route,{
  ...init,
  ...(data===undefined?{}:{method:init?.method??'POST',headers:{'Content-Type':'application/json',...(init?.headers??{})},body:JSON.stringify(data)}),
 });
 const payload=await response.json();
 if(!response.ok)throw Error(typeof payload.detail==='string'?payload.detail:JSON.stringify(payload.detail));
 return payload;
}
export function subscribeJob(
 jobId:string,
 onUpdate:(job:JobView)=>void,
 onDone:(job:JobView)=>void,
 onError:(message:string)=>void,
):()=>void{
 let closed=false;
 let pollTimer:number|undefined;
 const es=new EventSource('/api/jobs/'+encodeURIComponent(jobId)+'/events');
 const finish=(job:JobView)=>{
  if(closed)return;
  closed=true;
  es.close();
  if(pollTimer!==undefined)window.clearTimeout(pollTimer);
  onDone(job);
 };
 const startPoll=()=>{
  if(closed)return;
  const tick=async()=>{
   if(closed)return;
   try{
    const job=await api<JobView>('jobs/'+encodeURIComponent(jobId));
    if(closed)return;
    onUpdate(job);
    if(TERMINAL_JOB_STATUSES.has(job.status)){finish(job);return}
    pollTimer=window.setTimeout(()=>{void tick()},250);
   }catch(err){
    if(!closed){closed=true;onError(String(err))}
   }
  };
  pollTimer=window.setTimeout(()=>{void tick()},250);
 };
 es.addEventListener('job',event=>{
  if(closed)return;
  try{
   const job=JSON.parse((event as MessageEvent<string>).data) as JobView;
   onUpdate(job);
   if(TERMINAL_JOB_STATUSES.has(job.status))finish(job);
  }catch(err){
   closed=true;
   es.close();
   onError(String(err));
  }
 });
 es.onerror=()=>{
  if(closed)return;
  es.close();
  startPoll();
 };
 return()=>{
  closed=true;
  es.close();
  if(pollTimer!==undefined)window.clearTimeout(pollTimer);
 };
}

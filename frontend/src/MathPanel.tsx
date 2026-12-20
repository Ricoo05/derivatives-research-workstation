import {useMemo,useState} from 'react';
import katex from 'katex';
import 'katex/dist/katex.min.css';
import type {Module,Settings} from './types';

export interface MathSpec{
 title:string;
 methodTag:string;
 equations:string[];
 assumptions:string[];
 parameters:{symbol:string;meaning:string}[];
 numericalMethod:string;
 boundaryConditions:string;
 limitations:string[];
 references:string[];
 validationStatus:string;
}

function MathTex({tex,display=false}:{tex:string;display?:boolean}){
 const html=useMemo(()=>katex.renderToString(tex,{displayMode:display,throwOnError:false,strict:'ignore'}),[tex,display]);
 return display
  ?<div className="math-block" dangerouslySetInnerHTML={{__html:html}}/>
  :<span className="math-inline" dangerouslySetInnerHTML={{__html:html}}/>;
}

function getMathSpec(module:Module,settings:Settings):MathSpec{
 if(module==='workbench'){
  if(settings.model==='GBM'){
   return {
    title:'Geometric Brownian Motion & European Valuation',
    methodTag:'Exact lognormal transitions',
    equations:[
     'dS_t = (r - q) S_t\\,dt + \\sigma S_t\\,dW_t,\\qquad S_{t+\\Delta t} = S_t\\exp\\!\\left((r - q - \\tfrac{1}{2}\\sigma^2)\\Delta t + \\sigma\\sqrt{\\Delta t}\\,Z\\right)',
    ],
    assumptions:['Constant risk-free rate r, continuous dividend yield q, and constant volatility σ.','Risk-neutral log-returns are independent Gaussian increments.'],
    parameters:[
     {symbol:'S_0',meaning:'Initial spot price (USD)'},
     {symbol:'r,\\,q',meaning:'Continuously compounded risk-free rate and dividend yield'},
     {symbol:'\\sigma',meaning:'Constant annualized diffusion volatility'},
    ],
    numericalMethod:'Exact time-grid lognormal transitions for spot trajectories, paired with analytical BSM, Crank–Nicolson PDE, and antithetic Monte Carlo European pricing.',
    boundaryConditions:'S_0 > 0; paths remain strictly positive under exponential transitions.',
    limitations:['Flat volatility cannot capture implied volatility skew or stochastic volatility clustering.'],
    references:['Black & Scholes (1973), J. Political Economy; Merton (1973), Bell J. Econ.'],
    validationStatus:'Verified: exact GBM terminal draws (1M paths, 13.074 ms median, SE $0.01042) and BSM closed-form agreement within 2e-12 USD.',
   };
  }
  if(settings.model==='Merton'){
   return {
    title:'Merton Jump Diffusion',
    methodTag:'Exact compound-Poisson grid transitions',
    equations:[
     '\\frac{dS_t}{S_{t^-}} = (r - q - \\lambda\\bar{k})\\,dt + \\sigma\\,dW_t + (e^J - 1)\\,dN_t,\\qquad \\bar{k} = e^{\\mu_J + \\delta_J^2/2} - 1',
    ],
    assumptions:['Compound Poisson jump arrivals N(t) ~ Poisson(λt) independent of W(t).','Logarithmic jump sizes J ~ N(μ_J, δ_J²) are i.i.d.'],
    parameters:[
     {symbol:'\\lambda',meaning:'Annualized risk-neutral jump intensity'},
     {symbol:'\\mu_J,\\,\\delta_J',meaning:'Mean and standard deviation of logarithmic jump sizes'},
     {symbol:'\\sigma',meaning:'Constant diffusion volatility between jumps'},
    ],
    numericalMethod:'Exact interval transitions sampling Poisson jump counts and aggregate normal log-moves; drift compensation preserves the discounted forward.',
    boundaryConditions:'Constant parameters over [0, T]; variance panel records constant diffusion variance σ².',
    limitations:['Single jump regime with constant diffusion volatility; independent of stochastic volatility.'],
    references:['Merton (1976), Option Pricing When Underlying Stock Returns Are Discontinuous, JFE.'],
    validationStatus:'Verified: matches Poisson series & 16,384-pt FFT within 9.41e-9 USD across 3 parameter regimes and QuantLib Haug fixtures.',
   };
  }
  return {
   title:'Heston Stochastic Volatility Model',
   methodTag:settings.heston_scheme==='qe_m'?'Andersen QE-M scheme':'Full-truncation Euler',
   equations:[
    'dS_t = (r - q)S_t\\,dt + \\sqrt{v_t}\\,S_t\\,dW_t^{(1)},\\qquad dv_t = \\kappa(\\theta - v_t)\\,dt + \\xi\\sqrt{v_t}\\,dW_t^{(2)}',
    'd\\langle W^{(1)}, W^{(2)}\\rangle_t = \\rho\\,dt',
   ],
   assumptions:['Risk-neutral spot and CIR variance processes with constant parameters and instantaneous correlation ρ.','Surface and pricing panels evaluate characteristic-function inversion and European BSM convergence.'],
   parameters:[
    {symbol:'\\kappa,\\,\\theta',meaning:'Variance mean-reversion speed and long-run level'},
    {symbol:'\\xi,\\,\\rho,\\,v_0',meaning:'Volatility of variance, spot-variance correlation, and initial variance'},
   ],
   numericalMethod:settings.heston_scheme==='qe_m'
    ?'Andersen quadratic-exponential martingale-corrected (QE-M) discretization matching the first two conditional CIR moments.'
    :'Full-truncation Euler scheme flooring negative variance proposals inside diffusion/drift terms.',
   boundaryConditions:'Feller parameter 2κθ / ξ² governs origin accessibility; QE-M enforces E[S(t+Δt) | S(t), v(t), v(t+Δt)] martingale consistency.',
   limitations:['Full-truncation Euler exhibits discretization bias on coarse grids under strong vol-of-vol; QE-M rejects steps where exponential moment diverges.'],
   references:['Heston (1993), RFS; Andersen (2008), Efficient Simulation of the Heston Stochastic Volatility Model.'],
   validationStatus:'Verified: QE-M 16-step stress call within $0.0032 of transform reference vs $1.0912 for full-truncation Euler.',
  };
 }
 if(module==='pricing'){
  if(settings.exercise_style==='american'){
   return {
    title:'American Option PDE & Longstaff–Schwartz',
    methodTag:settings.american_mc?'Backward Euler + LSM':'Backward Euler policy iteration',
    equations:[
     '\\min\\!\\left(-\\partial_t V - \\mathcal{L}_{\\text{BS}} V,\\; V - g(S)\\right) = 0,\\qquad \\mathcal{L}_{\\text{BS}}V = \\tfrac{1}{2}\\sigma^2 S^2 V_{SS} + (r-q)S V_S - rV',
    ],
    assumptions:['Continuous early exercise allowed on log-spot PDE grid; optional LSM evaluates discrete scheduled exercise dates.'],
    parameters:[
     {symbol:'g(S)',meaning:'Intrinsic exercise payoff max(±(S − K), 0)'},
     {symbol:'n,\\,M',meaning:'Log-spot spatial intervals and backward time steps'},
    ],
    numericalMethod:'Backward Euler in time with centered log-spot differences solved via Reisinger–Witte policy iteration (residual ≤ 2e-12·(K + |b|)); optional quadratic-basis LSM with independent valuation paths and European control variate.',
    boundaryConditions:'Terminal payoff V(T, S)=g(S); far boundaries use maximum discounted deterministic carry exercise payoff.',
    limitations:['Rejects drift-dominated spatial grids losing strict diagonal dominance; discrete LSM underestimates continuous American premium.'],
    references:['Reisinger & Witte (2012), SIAM J. Sci. Comput.; Longstaff & Schwartz (2001), RFS.'],
    validationStatus:'Verified: 800-interval PDE within $0.0024–$0.0031 of 4096/4097-step CRR trees; LSM matches Table 1 ($4.476 vs $4.478).',
   };
  }
  return {
   title:'European Valuation (Analytical, PDE, Monte Carlo & FFT)',
   methodTag:'BSM · Crank–Nicolson · Antithetic MC',
   equations:[
    'C_{\\text{BSM}} = S e^{-qT}\\Phi(d_1) - K e^{-rT}\\Phi(d_2),\\qquad d_{1,2} = \\frac{\\ln(S/K)+(r-q\\pm\\tfrac{1}{2}\\sigma^2)T}{\\sigma\\sqrt{T}}',
    'C(k) = \\frac{e^{-\\alpha k}}{\\pi}\\int_0^{\\infty}\\operatorname{Re}\\!\\left(e^{-iu k}\\frac{e^{-rT}\\phi_T(u - (\\alpha+1)i)}{\\alpha^2 + \\alpha - u^2 + i(2\\alpha+1)u}\\right)du',
   ],
   assumptions:['Constant parameters over [0, T]; optional Carr–Madan FFT and randomized Sobol quasi-Monte Carlo comparisons.'],
   parameters:[
    {symbol:'R = 8w + w^2/2',meaning:'Log-grid half-width with w = σ√T'},
    {symbol:'\\alpha,\\,\\eta',meaning:'Carr–Madan damping factor and frequency grid spacing'},
   ],
   numericalMethod:'Closed-form BSM, Rannacher-damped Crank–Nicolson PDE on discounted log-spot with strike-cell payoff integration, antithetic Monte Carlo with normal 95% intervals, plus optional scrambled Sobol RQMC and cubic-spline Carr–Madan FFT.',
   boundaryConditions:'OTM leg solved with parity reconstruction; MC interval withheld when expected paying pairs < 30 or zero sample variance.',
   limitations:['FFT enforces spline interpolation and periodic-alias error checks; finite PDE domain truncates extreme far-strike tails.'],
   references:['Black & Scholes (1973); Carr & Madan (1999); Lord & Kahl (2010); L’Ecuyer et al. (2023).'],
   validationStatus:'Verified: 512 unseen contracts max PDE error $0.004023; 18 Black prices <=2.85e-14 vs QuantLib on Linux; Greeks incl. charm/color/zomma verified.',
  };
 }
 if(module==='surface'){
  if(settings.ssvi_quotes){
   return {
    title:'SSVI Implied Volatility Surface & Static Arbitrage',
    methodTag:'Gatheral–Jacquier power-law SSVI',
    equations:[
     'w(k,\\theta_t) = \\frac{\\theta_t}{2}\\left(1 + \\rho\\varphi(\\theta_t)k + \\sqrt{(\\varphi(\\theta_t)k + \\rho)^2 + 1 - \\rho^2}\\right),\\qquad \\varphi(\\theta) = \\frac{\\eta}{\\sqrt{\\theta(1+\\theta)}}',
    ],
    assumptions:['Constant skew ρ and wing scale η across maturities; piecewise-linear ATM total variance θ_t from t = 0.'],
    parameters:[
     {symbol:'k = \\ln(K/F)',meaning:'Log-forward moneyness'},
     {symbol:'\\theta_t = t\\sigma_{\\text{ATM}}^2',meaning:'ATM total implied variance anchored at quoted expiries'},
    ],
    numericalMethod:'Bounded nonlinear least squares enforcing |ρ| < 1 and butterfly bound 0 ≤ η ≤ 2 / √(1 + |ρ|), plus discrete calendar/butterfly/monotonicity grid checks.',
    boundaryConditions:'Non-decreasing θ_t from origin (0, 0); rejects queries beyond the final quoted maturity.',
    limitations:['Discrete grid checks verify sampled points only; global arbitrage freedom relies on the SSVI sufficient bounds.'],
    references:['Gatheral & Jacquier (2014), Arbitrage-free SVI volatility surfaces, Quant. Finance.'],
    validationStatus:'Verified: zero static-arbitrage violations across 1001×71 grids at |ρ| ≤ 0.95; enforces constraints on distorted quote grids.',
   };
  }
  return {
   title:'Heston Implied Volatility Surface',
   methodTag:'Composite Gauss–Legendre inversion',
   equations:[
    'C(S,K,T) = S e^{-qT} P_1 - K e^{-rT} P_2,\\qquad \\sigma_{\\text{imp}}(K,T) = \\text{BSM}^{-1}(C(S,K,T))',
   ],
   assumptions:['Risk-neutral Heston characteristic function integrated over semi-infinite frequency axis and inverted to Black implied volatility.'],
   parameters:[
    {symbol:'P_1,\\,P_2',meaning:'Stock-numeraire and money-market exercise probabilities'},
    {symbol:'\\sigma_{\\text{imp}}',meaning:'Brent/Newton root of Black–Scholes call price'},
   ],
   numericalMethod:'Adaptive composite Gauss–Legendre quadrature checking tail magnitude monotonicity, self-convergence, and European no-arbitrage bounds before Brent IV inversion.',
   boundaryConditions:'Prices clipped within 10^{-8} tolerance of European bounds or rejected; unidentifiable deep-ITM IV raises cleanly.',
   limitations:['Extreme short-maturity or extreme vol-of-vol regimes that fail quadrature convergence within 65,536 nodes raise explicitly.'],
   references:['Heston (1993); Lord & Kahl (2010), Complex logarithms in Heston-like models.'],
   validationStatus:'Verified: matches QuantLib cached prices within 1e-8 and independent Riccati-COS reference within 1e-10 USD at 1 day to 1 week.',
  };
 }
 if(module==='calibration'){
  if(settings.sabr_calibration){
   return {
    title:'Hagan Lognormal SABR Smile Calibration',
    methodTag:'Multi-start bounded TRF least squares',
    equations:[
     'dF_t = \\alpha_t F_t^{\\beta}\\,dW_t^{(1)},\\qquad d\\alpha_t = \\nu\\alpha_t\\,dW_t^{(2)},\\qquad \\sigma_{\\text{imp}}(K) \\approx \\text{Hagan}_{2.17a}(F, K, T; \\alpha, \\beta, \\nu, \\rho)',
    ],
    assumptions:['Single-maturity forward smile with fixed elasticity β ∈ [0, 1] and cancellation-safe z/x(z) branch.'],
    parameters:[
     {symbol:'\\alpha,\\,\\beta',meaning:'Initial volatility scale and fixed CEV exponent'},
     {symbol:'\\nu,\\,\\rho',meaning:'Volatility of volatility and forward-vol correlation'},
    ],
    numericalMethod:'Three deterministic starts with trust-region reflective least squares over forward-normalized (α/F^(1−β), ν, ρ), Jacobian SVD rank/condition diagnostics, and ν = 0 degeneracy check.',
    boundaryConditions:'Bounds: α/F^(1−β) ∈ [1e-6, 5], ν ∈ [0, 5], ρ ∈ [-0.999, 0.999].',
    limitations:['Hagan 2.17a is an asymptotic expansion and does not enforce multi-expiry calendar arbitrage across smiles.'],
    references:['Hagan, Kumar, Lesniewski & Woodward (2002), Managing Smile Risk, Wilmott.'],
    validationStatus:'Verified: agrees with QuantLib 1.38 SABR fixture within 1.31e-13 decimal vol; synthetic recovery max error 1.67e-16.',
  };
  }
  return {
   title:'Heston Option-Chain Calibration',
   methodTag:'Bounded optimization + Jacobian diagnostics',
   equations:[
    '\\min_{\\Theta \\in \\mathcal{B}} \\sum_{i,j} w_{ij}\\,\\left(C_{\\text{Heston}}(K_i, T_j; \\Theta) - C_{ij}^{\\text{obs}}\\right)^2,\\qquad \\Theta = (\\kappa,\\theta,\\xi,\\rho,v_0)',
   ],
   assumptions:['Fits flat-rate European call surface (synthetic SYN-EQ-01 or imported CSV USD chain) against Heston characteristic-function prices.'],
   parameters:[
    {symbol:'J^\\top J',meaning:'Gauss–Newton Hessian approximation for rank, condition number, and asymptotic parameter SEs'},
   ],
   numericalMethod:'Trust-region reflective (default) or configurable objective/optimizer with composite Gauss–Legendre Heston pricing and numerical Jacobian diagnostics.',
   boundaryConditions:'Box constraints: κ ∈ [0.1, 8], θ, v₀ ∈ [0.005, 0.25], ξ ∈ [0.05, 1.5], ρ ∈ [-0.95, 0.95].',
   limitations:['Mean-reversion κ and vol-of-vol ξ can exhibit ridge correlation on short or low-curvature chains; local SEs assume i.i.d. residuals.'],
   references:['Heston (1993); Nocedal & Wright (2006), Numerical Optimization.'],
   validationStatus:'Verified: noiseless recovery RMSE 1.81e-12; holdout maturity errors < 2.82e-12 USD.',
  };
 }
 if(module==='risk'){
  if(settings.multiasset_risk){
   return {
    title:'Correlated Multi-Asset VaR & Expected Shortfall',
    methodTag:'Gaussian shock revaluation + Euler ES attribution',
    equations:[
     'R_h \\sim \\mathcal{N}(0, h\\,\\Sigma_{\\text{shrunk}}),\\qquad \\text{ES}_{\\alpha} = \\mathbb{E}[L \\mid L \\ge \\text{VaR}_{\\alpha}],\\qquad \\sum_i \\text{ComponentES}_i = \\text{ES}_{\\alpha}',
    ],
    assumptions:['Single USD book with daily sample or EWMA covariance and diagonal shrinkage; options marked at horizon spot/maturity with fixed quote volatilities.'],
    parameters:[
     {symbol:'\\Sigma_{\\text{shrunk}}',meaning:'(1 − γ)Σ + γ·diag(Σ)'},
     {symbol:'\\text{ComponentES}_i',meaning:'Tail conditional expectation contribution with equal tie splitting at VaR'},
    ],
    numericalMethod:'PSD-validated covariance scaling, full BSM revaluation across common shocks, fractional tail-mass VaR/ES integration, and leave-one-out incremental ES.',
    boundaryConditions:'Requires positive-semidefinite covariance; single-currency USD without FX translation.',
    limitations:['Gaussian return shocks omit fat tails and stochastic volatility dynamics over multi-day horizons.'],
    references:['Acerbi & Tasche (2002), On the coherence of expected shortfall, J. Banking & Finance.'],
    validationStatus:'Verified: exact Component ES sum reconciliation to total ES (<1e-9) and tie-splitting invariance.',
   };
  }
  if(settings.risk_backtest){
   return {
    title:'Walk-Forward VaR Backtesting',
    methodTag:'Rolling revaluation + Kupiec & Christoffersen tests',
    equations:[
     '\\text{LR}_{\\text{uc}} = -2\\ln\\!\\left(\\frac{(1-p)^{n_0} p^{n_1}}{(1-\\hat{\\pi})^{n_0}\\hat{\\pi}^{n_1}}\\right),\\qquad \\text{LR}_{\\text{cc}} = \\text{LR}_{\\text{uc}} + \\text{LR}_{\\text{ind}}',
    ],
    assumptions:['Daily rolling portfolio aged by 1 business day; EWMA variance updated strictly out-of-sample after each forecast is scored.'],
    parameters:[
     {symbol:'p = 1 - c',meaning:'Nominal tail exception probability'},
     {symbol:'\\lambda_{\\text{EWMA}}',meaning:'Daily variance decay factor'},
    ],
    numericalMethod:'Compares historical window, delta-normal (with theta aging), delta–gamma, and Gaussian Monte Carlo full revaluation against realized P&L.',
    boundaryConditions:'Exception defined strictly as L_t > VaR_t; independence test skipped when transition matrix lacks hits/misses.',
    limitations:['Overlapping windows and sparse consecutive hits limit asymptotic χ² p-value power.'],
    references:['Christoffersen (1998), Evaluating interval forecasts, Int. Econ. Rev.; RiskMetrics (1996).'],
    validationStatus:'Verified: zero-return aging check and clustered-exception fixture rejecting independence at 0.1%.',
   };
  }
  return {
   title:'Single-Asset Portfolio VaR & Expected Shortfall',
   methodTag:'Full BSM revaluation vs delta-normal',
   equations:[
    'L = V_0 - V_h(S_0 e^{R_h}, T - h),\\qquad \\text{VaR}_{\\alpha} = F_L^{-1}(\\alpha),\\qquad \\text{ES}_{\\alpha} = \\frac{1}{1-\\alpha}\\int_{\\alpha}^1 \\text{VaR}_u\\,du',
   ],
   assumptions:['Zero-mean Gaussian log-returns R_h ~ N(0, σ_phys² · h) with fixed quote volatility, rate, and dividend yield.'],
   parameters:[
    {symbol:'h = d / 252',meaning:'Business-day risk horizon in years'},
    {symbol:'\\alpha',meaning:'Confidence level (default 97.5%)'},
   ],
   numericalMethod:'Full Black–Scholes–Merton revaluation across 4,096 seeded shocks with fractional tail-mass ES integration and linear delta-normal benchmark.',
   boundaryConditions:'Horizon aging capped before expiry; offsetting positions cancel identically.',
   limitations:['Delta-normal approximation omits gamma convexity and theta aging present in full revaluation.'],
   references:['Jorion (2006), Value at Risk; Acerbi & Tasche (2002).'],
   validationStatus:'Verified: exact offsetting-trade cancellation and fractional tail-atom ES tests pass.',
  };
 }
 if(module==='scenario'){
  return {
   title:settings.stress_matrix?'Combined Stress Matrix & Order-Averaged Attribution':'Hypothetical Market Stress Revaluation',
   methodTag:settings.stress_matrix?'Shapley-style 6-order bump attribution':'Full revaluation + Taylor approximation',
   equations:[
    '\\Delta V \\approx \\Delta\\,\\delta S + \\tfrac{1}{2}\\Gamma(\\delta S)^2 + \\mathcal{V}\\,\\delta\\sigma + \\rho\\,\\delta r,\\qquad \\phi_k = \\frac{1}{6}\\sum_{\\pi \\in S_3} \\Delta_{\\pi, k} V',
   ],
   assumptions:['Instantaneous parallel shifts in spot (%), implied volatility (points), and flat interest rate (bp) at fixed maturities.'],
   parameters:[
    {symbol:'\\phi_k',meaning:'Factor attribution averaged over all 6 permutations of (spot, vol, rate)'},
   ],
   numericalMethod:settings.stress_matrix
    ?'Evaluates all 8 shock subsets and averages incremental factor impacts across the 3! = 6 application orders so contributions sum exactly to full P&L.'
    :'Full BSM revaluation under spot and vol shock compared against second-order spot + vega Taylor approximation.',
   boundaryConditions:'Spot shocks bounded to (-100%, +100%]; zero-magnitude shocks contribute zero.',
   limitations:['Parallel single-underlying shocks without term-structure twists or correlation shifts.'],
   references:['Shapley (1953) order-averaged attribution; BSM analytical sensitivities.'],
   validationStatus:'Verified: sum of factor contributions reconciles to full P&L (<1e-9 USD) across all 6 paths.',
  };
 }
 if(module==='hedging'){
  return {
   title:settings.greek_hedge?'Multi-Option Greek Hedging Under Heston QE-M':settings.hedge_comparison?'Paired Delta Hedging Under Merton Jumps':'Discrete Delta Hedging Error',
   methodTag:settings.greek_hedge?'Heston QE-M + BSM quote Greeks':settings.hedge_comparison?'Exact Merton paths + paired variance':'Self-financing financed stock hedge',
   equations:[
    '\\Pi_T = B_T + \\Delta_T S_T - g(S_T),\\qquad B_{t_{k+1}} = B_{t_k} e^{r\\Delta t} - (\\Delta_{k+1} - \\Delta_k) S_{t_k} - c_{\\text{tc}} |\\Delta_{k+1} - \\Delta_k| S_{t_k}',
   ],
   assumptions:[
    settings.greek_hedge
     ?'Spot and variance follow Heston QE-M; hedge options are marked via BSM at simulated instantaneous volatility (floored at 0.01%).'
     :'Self-financing cash account financed at r, continuous dividend reinvestment, and proportional half-spread/slippage costs on traded notional.',
   ],
   parameters:[
    {symbol:'\\Pi_T',meaning:'Terminal hedged P&L after transaction costs and liability settlement'},
    {symbol:'c_{\\text{tc}}',meaning:'Proportional execution cost (basis points)'},
   ],
   numericalMethod:settings.greek_hedge
    ?'Solves 2×2 gamma/vega hedge ratios against near/far calls subject to unit caps, neutralizing residual delta with stock.'
    :'Simulates common paths across rebalancing frequencies and reports RMS error, funded fees, loss VaR/ES, and paired intervals.',
   boundaryConditions:'Full position liquidation at expiry less execution costs; option holdings zeroed after settlement.',
   limitations:['Discrete rebalancing leaves residual gamma/jump/model-misspecification error; transaction costs penalize over-frequent rebalancing.'],
   references:['Merton (1976); Leland (1985); Andersen (2008) QE-M simulation.'],
   validationStatus:'Verified: deterministic cash/dividend/fee ledger reconciliation and RMS 1/sqrt(steps) convergence in GBM limit.',
  };
 }
 if(module==='basket'){
  return {
   title:'Arithmetic Basket Option Valuation',
   methodTag:'Geometric control variate + Cholesky/spectral GBM',
   equations:[
    '\\hat{V}_{\\text{CV}} = \\bar{Y}_{\\text{arith}} + \\hat{b}\\left(V_{\\text{geom}}^{\\text{exact}} - \\bar{Y}_{\\text{geom}}\\right),\\qquad C = L L^\\top',
   ],
   assumptions:['Correlated multi-asset GBM under flat r with positive-semidefinite correlation matrix C.'],
   parameters:[
    {symbol:'\\hat{b}',meaning:'Control-variate coefficient fitted on independent pilot paths'},
    {symbol:'V_{\\text{geom}}^{\\text{exact}}',meaning:'Closed-form Black value of normalized geometric basket average'},
   ],
   numericalMethod:'Cholesky (or spectral for singular PSD) correlation factorization, independent pilot control-variate fit, antithetic MC valuation, and optional scrambled Sobol RQMC.',
   boundaryConditions:'Rejects non-PSD correlation matrices (HTTP 422); omits 95% interval when variance is zero or payoffs are sparse.',
   limitations:['Normal confidence interval conditions on the pilot-fitted control coefficient b̂.'],
   references:['Boyle, Broadie & Glasserman (1997), Monte Carlo methods for security pricing, JEDC.'],
   validationStatus:'Verified: agrees with conditional quadrature to <=$0.0084 across correlations -0.65, 0, +0.55; SE reduced ~9× at rho=0.55.',
  };
 }
 if(module==='asian'){
  return {
   title:'Arithmetic Asian Option via Randomized Sobol',
   methodTag:settings.asian?.bridge!==false?'Scrambled Sobol + Brownian bridge':'Scrambled Sobol + chronological increments',
   equations:[
    '\\bar{S} = \\frac{1}{m}\\sum_{j=1}^m S_{t_j},\\qquad V_0 = e^{-rT}\\mathbb{E}[(\\pm(\\bar{S} - K))^+]',
   ],
   assumptions:['Equally weighted arithmetic spot average over future fixing schedule under flat GBM.'],
   parameters:[
    {symbol:'m',meaning:'Number of future fixing dates'},
    {symbol:'R',meaning:'Independent linear-matrix Sobol scrambles for Student-t confidence interval'},
   ],
   numericalMethod:'Batched digital-shifted scrambled Sobol sequences mapped via 52-bit midpoint inverse-normal CDF, using recursive Brownian bridge (or chronological) Gaussian factor ordering.',
   boundaryConditions:'Settles at last fixing t_m = T; bridge covariance verified against Cov(W_s, W_t) = min(s, t).',
   limitations:['Student-t interval requires sufficient nonzero scramble replicates and finite dispersion across scrambles.'],
   references:['L’Ecuyer, Nakayama, Owen & Tuffin (2023); Glasserman (2003), Monte Carlo Methods in Financial Engineering.'],
   validationStatus:'Verified: 2-fixing Sobol RMSE $0.000387 vs $0.030382 antithetic MC; 16-fixing bridge cuts SD 2.76× vs chronological.',
  };
 }
 if(module==='barrier'){
  return {
   title:'European Barrier Option (Continuous & Discrete)',
   methodTag:'Reflected density + Brownian bridge survival',
   equations:[
    'P_{\\text{hit}}(S_t, S_{t+\\Delta t}) = \\exp\\!\\left(-\\frac{2\\,d_0 d_t}{\\sigma^2\\Delta t}\\right),\\qquad d_t = |\\ln(S_t / B)|',
   ],
   assumptions:['Zero-rebate knock-in / knock-out barrier under flat GBM; touching the barrier counts as a hit.'],
   parameters:[
    {symbol:'B',meaning:'Upper or lower barrier level (USD)'},
    {symbol:'d_0,\\,d_t',meaning:'Log-distances from barrier at interval endpoints'},
   ],
   numericalMethod:'Continuous analytical reflection integral (or killed positive density near contact) + bridge survival-weighted antithetic MC; discrete mode simulates exact GBM transitions across future monitoring dates.',
   boundaryConditions:'Monitoring spans [0, T] including inception and maturity; continuous knock-in + knock-out satisfies in–out parity.',
   limitations:['Discrete monitoring allows undetected crossings between dates, shifting knock-out prices systematically above continuous values.'],
   references:['Broadie, Glasserman & Kou (1997), Continuity correction for discrete barrier options, Math. Finance.'],
   validationStatus:'Verified: continuous down-and-out call $3.059563 vs $3.060 published; 50-date discrete MC $3.818 vs $3.834 published.',
  };
 }
 return {
  title:'European Lookback Option (Continuous & Discrete)',
  methodTag:'Reflected extrema integration + conditional bridge MC',
  equations:[
   'C_{\\text{float}} = S_T - \\min_{0\\le t\\le T} S_t,\\qquad P_{\\text{float}} = \\max_{0\\le t\\le T} S_t - S_T',
  ],
  assumptions:['European fixed or floating strike lookback under flat GBM with optional prior realized extremum M_0.'],
  parameters:[
   {symbol:'M_0',meaning:'Starting running minimum or maximum at valuation time'},
  ],
  numericalMethod:'Continuous reference integrates reflected extremum tail (using stock-numeraire return reversal for floating strikes); continuous MC draws exact conditional bridge extrema given terminal log-spot, while discrete MC tracks exact grid extrema.',
  boundaryConditions:'M_0 defaults to current spot S_0; monitored interval includes inception and maturity.',
  limitations:['Discrete monitoring understates pathwise extremum range relative to continuous monitoring.'],
  references:['Broadie, Glasserman & Kou (1999); Glasserman (2003), Exact conditional extrema, p. 383.'],
  validationStatus:'Verified: floating call $25.353355 vs $25.3533 published; floating put $16.846773 integration vs $16.842273 bridge MC.',
 };
}

export const ratesMathSpec:MathSpec={
 title:'Single-Curve Interest Rate Bootstrapping, Bonds, Swaps & Caps',
 methodTag:'Linear log-discount · Black-76 & Bachelier',
 equations:[
  'P(t) = \\exp\\!\\left(-t\\,z(t)\\right),\\qquad S_{\\text{par}} = \\frac{1 - P(T_N)}{\\sum_{i=1}^N \\tau_i P(T_i)}',
  'C_{\\text{Black}}(F_i, K) = N\\tau_i P(T_i)\\!\\left[F_i\\Phi(d_1) - K\\Phi(d_2)\\right],\\qquad C_{\\text{Normal}}(F_i, K) = N\\tau_i P(T_i)\\sigma_N\\sqrt{T_{i-1}}\\!\\left[d_N\\Phi(d_N) + \\phi(d_N)\\right]',
 ],
 assumptions:[
  'Single curve for both discounting and forward projection.',
  'Linear interpolation on log discount factors ln P(t) with flat forward extrapolation past the last pillar; the curve chart plots continuously compounded zero rates and simply compounded forwards over grid.forward_tenor years.',
  'No holiday calendars, business-day adjustments, IMM dates, or day-count conventions beyond supplied year fractions.',
 ],
 parameters:[
  {symbol:'P(t)',meaning:'Zero-coupon discount factor at year fraction t'},
  {symbol:'F_i = \\frac{P(T_{i-1})/P(T_i) - 1}{\\tau_i}',meaning:'Simply compounded forward rate over accrual interval [T_{i-1}, T_i]'},
  {symbol:'\\text{KR-DV01}_j',meaning:'Quote-bumped 1 bp re-bootstrapped dollar sensitivity per curve pillar'},
 ],
 numericalMethod:'Sequential deposit discount extraction followed by Brent par-swap root solving on remaining curve pillars; key-rate DV01 re-bootstraps the curve after bumping each quote by 1 bp.',
 boundaryConditions:'Black-76 requires strictly positive forwards and strikes; Normal (Bachelier) caplets support zero and negative rates.',
 limitations:['No multi-curve discounting, convexity adjustment, or volatility cube; research implementation unsuitable for trade booking.'],
 references:['Black (1976); Bachelier (1900); QuantLib blackFormula / bachelierBlackFormula conventions.'],
 validationStatus:'Verified: quotes reprice to 1e-12; bond yields round-trip to 1e-12; cap-floor parity to 1e-14; Black/Bachelier agree with QuantLib to 1e-14.',
};

export const fxMathSpec:MathSpec={
 title:'Garman–Kohlhagen FX Options & Market Delta Conventions',
 methodTag:'CIP forward · Four market deltas · Brent inversion',
 equations:[
  'F = S_0 e^{(r_d - r_f)T},\\qquad C_{\\text{GK}} = e^{-r_f T} S_0\\Phi(d_1) - e^{-r_d T} K\\Phi(d_2)',
  '\\Delta_{\\text{fwd}} = \\omega\\Phi(\\omega d_1),\\quad \\Delta_{\\text{spot}} = e^{-r_f T}\\Delta_{\\text{fwd}},\\quad \\Delta_{\\text{PA-fwd}} = \\omega\\frac{K}{F}\\Phi(\\omega d_2),\\quad K_{\\text{DNS}}^{\\pm} = F\\exp\\!\\left(\\pm\\tfrac{1}{2}\\sigma^2 T\\right)',
 ],
 assumptions:[
  'Flat domestic rate r_d, foreign rate r_f, and constant FX volatility σ over maturity T; ω = +1 for calls and −1 for puts.',
  'Option prices are quoted in domestic currency per unit of foreign notional; premium-adjusted deltas subtract foreign-currency option premium.',
 ],
 parameters:[
  {symbol:'d_{1,2}',meaning:'Garman–Kohlhagen standardized moneyness with drift (r_d − r_f ± ½σ²)T'},
  {symbol:'K_{\\text{DNS}} / K_{\\text{PA-DNS}}',meaning:'Delta-neutral straddle strike F·exp(+½σ²T) vs premium-adjusted F·exp(−½σ²T)'},
 ],
 numericalMethod:'Closed-form Garman–Kohlhagen pricing and deltas; analytic log-normal inversion for unadjusted spot/forward deltas and Brent root finding above the delta maximum for premium-adjusted calls.',
 boundaryConditions:'Premium-adjusted call delta is non-monotone in strike; when a target 25Δ or 10Δ cannot be attained, no number is invented and an explicit reason is returned.',
 limitations:['Flat volatility; no smile construction from risk reversals and butterflies; not suitable for trade booking.'],
 references:['Garman & Kohlhagen (1983); Reiswich & Wystup (2010), A Guide to FX Options Quoting Conventions, Journal of Derivatives.'],
 validationStatus:'Verified: all four delta conventions agree with QuantLib BlackDeltaCalculator to 1e-12 in delta and 1e-9 relative in strike.',
};

export const creditMathSpec:MathSpec={
 title:'Reduced-Form Credit: Hazard Bootstrapping, CDS & Unilateral CVA',
 methodTag:'Piecewise-constant λ(t) · Exact segment integration',
 equations:[
  'Q(t) = \\exp\\!\\left(-\\int_0^t \\lambda(s)\\,ds\\right),\\qquad V_{\\text{prot}} = (1-R)\\sum_j \\int_{a_j}^{b_j} P(t)Q(t)\\lambda(t)\\,dt',
  '\\text{CVA} = (1-R)\\int_0^T P(t)\\,\\text{EE}(t)\\,(-dQ(t)) \\approx (1-R)\\sum_k \\overline{\\text{EE}}_k \\int_{t_{k-1}}^{t_k} P(t)Q(t)\\lambda(t)\\,dt',
 ],
 assumptions:[
  'Piecewise-constant default intensity λ(t), fixed recovery R ∈ [0, 1), and default independent of interest rates.',
  'Unilateral CVA assumes interval-average expected positive exposure and independence between default and exposure (no wrong-way risk, no collateral or netting sets).',
 ],
 parameters:[
  {symbol:'\\lambda_k',meaning:'Bootstrapped default intensity on segment (t_{k-1}, t_k]'},
  {symbol:'\\text{EE}(t)',meaning:'User-supplied expected positive exposure profile by year fraction'},
 ],
 numericalMethod:'Exact exponential segment integration across combined discount, payment, and hazard knots (with small-exponent Taylor series), Brent bootstrapping of par spread quotes, and exact segment CVA integration.',
 boundaryConditions:'Quotes require distinct positive maturities and positive spreads; exposure times must be strictly increasing and nonnegative.',
 limitations:['Single-name reduced-form framework without rate-credit correlation, wrong-way risk, collateral, or netting simulation.'],
 references:['O’Kane (2008), Modelling Single-name and Multi-name Credit Derivatives.'],
 validationStatus:'Verified: segment integration agrees with adaptive quadrature to 1e-11; spread bootstrap reprices to 1e-13; par spread checks 1e-12 (r=0) and 2e-5 (r>0); CVA matches constant-EE closed form to 1e-12.',
};

export function MathSpecPanel({spec}:{spec:MathSpec}){
 const [open,setOpen]=useState(false);
 return <section className="panel wide math-panel">
  <header>
   <h2>Mathematical specification</h2>
   <small>{spec.methodTag}</small>
   <button
    type="button"
    className="math-toggle"
    aria-expanded={open}
    onClick={()=>setOpen(v=>!v)}
   >
    {open?'Hide math panel':'Open math panel'}
   </button>
  </header>
  {open&&<div className="math-body">
   <div className="math-lead">
    <strong>{spec.title}</strong>
    <span className="math-badge">{spec.validationStatus}</span>
   </div>
   <div className="math-equations">
    <h3>Governing equations</h3>
    {spec.equations.map((eq,i)=><MathTex key={i} tex={eq} display/>)}
   </div>
   <div className="math-grid">
    <div>
     <h3>Assumptions</h3>
     <ul>{spec.assumptions.map((a,i)=><li key={i}>{a}</li>)}</ul>
    </div>
    <div>
     <h3>Parameter definitions</h3>
     <ul>{spec.parameters.map((p,i)=><li key={i}><MathTex tex={p.symbol}/> — {p.meaning}</li>)}</ul>
    </div>
    <div>
     <h3>Numerical method</h3>
     <p>{spec.numericalMethod}</p>
     <h3>Boundary conditions</h3>
     <p>{spec.boundaryConditions}</p>
    </div>
    <div>
     <h3>Limitations</h3>
     <ul>{spec.limitations.map((l,i)=><li key={i}>{l}</li>)}</ul>
     <h3>References</h3>
     <ul>{spec.references.map((r,i)=><li key={i}>{r}</li>)}</ul>
    </div>
   </div>
  </div>}
 </section>;
}

export function MathPanel({module,settings}:{module:Module;settings:Settings}){
 const spec=useMemo(()=>getMathSpec(module,settings),[module,settings]);
 return <MathSpecPanel spec={spec}/>;
}

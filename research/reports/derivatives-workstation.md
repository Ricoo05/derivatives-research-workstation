# Derivatives Research Workstation

## A High-Performance Framework for Stochastic Derivatives Valuation, Numerical Calibration and Portfolio Risk Analytics

**Research report · Version 0.1.2 · revised 20 December 2026**

### 1. Abstract

Derivatives Research Workstation combines analytical, simulation, finite-difference, and transform pricing with calibration, portfolio risk, and a reproducible browser workstation. Independent numerical references agreed within USD 2e-11 on a 12-price Heston fixture. The constrained SSVI demo removed one calendar crossing and three negative butterflies from a distorted synthetic quote grid.

The December revision corrects Heston pricing at maturities of a few days and rejects FFT strike grids that cannot resolve interpolation. Implied volatility now refuses quotes that identify no volatility. Calibration gains selectable objectives and optimizers, multi-start, holdout error and parameter-uncertainty diagnostics. Monte Carlo Greeks, Parquet market snapshots and memory-aware benchmarks complete the core. Research extensions add rates on business-day calendars with OIS discounting and a separate projection curve, FX delta conventions with a vanna–volga smile, and reduced-form credit. Credit includes simulated exposure and wrong-way CVA. Native C++ kernels now also cover Heston and Asian Monte Carlo. On Linux CI at commit 4fa7ab7, 465 tests passed with the native engine and QuantLib required, at 93.54% Python core statement coverage. The workstation's background jobs, cancellation and five-viewport browser acceptance also passed.

### 2. Introduction

A valuation stack needs cross-checks that exercise different numerical mechanisms. The platform uses a closed-form European baseline to study discretization and sampling error, then uses an independent Heston solver and withheld quotes to probe the calibration pipeline. The portfolio studies use a distinct scenario distribution for risk.

### 3. Related literature

Black and Scholes and Merton establish the option-pricing baseline [1–2]. Heston derives stochastic-volatility valuation [3]. Glasserman and Shreve cover simulation and risk-neutral valuation [4–5]. Hull and Gatheral provide practical background on derivatives and volatility [6–7]. The independent Fourier-cosine check follows the method of Fang and Oosterlee [12]. Broadie and Glasserman introduced pathwise and likelihood-ratio Greeks [13]. Black's forward formula and the Bachelier normal model price rate options [14–15]. Garman and Kohlhagen adapt Black–Scholes to currencies [16]. Reiswich and Wystup document FX delta conventions [17]. Hagan and West survey curve interpolation [18]. O'Kane covers reduced-form CDS valuation [19].

### 4. Mathematical foundations

For spot S, strike K, maturity T, flat rate r and dividend yield q, the discounted forward terms are A = S exp(−qT) and B = K exp(−rT). With total volatility w = σ√T, set d₁ = log(A/B)/w + w/2 and d₂ = d₁ − w. The European call is AΦ(d₁) − BΦ(d₂). The put follows from parity, C − P = A − B. Those formulas support bounds and an out-of-the-money premium inversion.

### 5. Stochastic modelling

For valuation the spot drift is r − q. Constant-volatility GBM uses exact lognormal increments. Heston uses the coupled dynamics below, with correlation ρ between the Brownian increments.

> dS/S = (r − q) dt + √v dWₛ
> dv = κ(θ − v) dt + ξ√v dWᵥ

Full-truncation Euler and martingale-corrected quadratic-exponential schemes are available for Heston. The Merton process uses exact grid transitions for the compound Poisson jumps and lognormal diffusion. Path-dependent experiments label the observation schedule and use bridge or exact transition methods when applicable.

<!-- page -->

### 6. Numerical pricing techniques

Exact GBM terminal draws eliminate time-discretization error for the European Monte Carlo baseline. Antithetic pairs are independent observations for standard errors. Randomized Sobol experiments use independent scrambles to estimate uncertainty. Carr-Madan FFT pricing is compared with analytical BSM, refined Heston quadrature, and the Merton Poisson series.

Heston inversion uses composite Gauss–Legendre panels. Panels are added until a dyadic estimate of the integrand tail falls below 1e-10 and the sampled characteristic function stops rising. The rule then doubles until two successive prices agree within 1e-9·max(F, K). At one day to expiry the previous fixed rule erred by USD 2.7e-2. The adaptive rule agrees with a Fourier-cosine reference within USD 3.2e-13 from one day to one week. Strikes from 5 to 2,000 match the Black–Scholes limit within 1e-8·max(100, K).

The FFT estimates its spline error by comparing a spline through alternate log-strike nodes with the full spline. It rejects grids whose estimated error exceeds 1e-6 of the price scale. At 20% volatility a 0.02-year maturity needs 16,384 points, 0.05 to 0.25 years need 8,192, and one year needs 4,096.

Monte Carlo Greeks offer pathwise, likelihood-ratio and common-random-number finite-difference estimators with standard errors [13]. Where an estimator does not exist, the result says so: there is no pathwise gamma for a vanilla payoff and no pathwise Greek for a digital. In the report's test case, pathwise delta has a standard error 3.3 times smaller than the likelihood-ratio estimator at every path count. The likelihood-ratio method still prices digital Greeks.

![Monte Carlo delta standard error](figures/mc-greeks.png)

Crank-Nicolson uses a prepaid-forward grid, strike-cell smoothing and implicit initial half-steps. The grid width scales with total volatility. The American solver uses backward Euler with policy iteration. Longstaff-Schwartz trains the exercise policy and values it on independent paths, with a control variate on the holdout sample. Barrier and lookback notebooks compare continuous monitoring with explicitly scheduled observations.

### 7. Model calibration

Heston calibration fits price residuals, vega-weighted price residuals or implied-volatility residuals, optionally divided by bid-ask widths. The optimizers are bounded trust region, Levenberg–Marquardt on a logistic box transform, L-BFGS-B and Nelder–Mead. Scrambled Sobol multi-start reports every start. Holdout quotes give out-of-sample error. Standard errors come from s²(JᵀJ)⁺. They describe local curvature under independent equal-variance residuals and do not form a confidence set for a misspecified model. Correlations of at least 0.98, or loading on a rank-deficient direction, flag weak identification. The Feller condition and active bounds are reported.

On a 36-quote synthetic chain with USD 0.01 noise and every third strike held out, the default fit gave USD 0.0072 in-sample and 0.0097 out-of-sample RMSE. κ = 2.043 ± 0.041 against a true 2, and the largest absolute parameter correlation was 0.81. The vega-weighted and implied-volatility objectives agreed with each other to three decimals in every parameter. Levenberg–Marquardt and four-start fits reproduced the default solution.

Implied volatility is not identified by a quote at its intrinsic value. A 300 put on 100 at 30% volatility rounds to exactly USD 200. Every volatility up to 0.467 reproduces that price, so the solver raises an error and reports the bound instead of returning zero. A call worth USD 3.6e-31 still inverts to 0.3 within 1e-12 with all three solvers. Fixed-beta SABR fits Black implied-volatility quotes for one expiry, with residual and identification diagnostics. Seven published QuantLib fixture values matched within 1.31e-13 in decimal volatility. [Hagan et al.](https://www.wilmott.com/managing-smile-risk/)

SSVI anchors each expiry to its ATM total variance. Nondecreasing interpolation and the shape bound enforce the Gatheral-Jacquier sufficient conditions through the last expiry. The separate grid checker compares observed and fitted call-price and calendar diagnostics. The distorted example has 88.13 volatility basis points of fit RMSE, showing the trade-off between the quotes and the constraints. [Gatheral and Jacquier](https://arxiv.org/abs/1204.0646)

### 8. Portfolio risk methodology

Portfolio loss is starting NPV minus horizon NPV. The walk-forward one-day study compares historical and Gaussian full revaluation with delta-normal and delta-gamma forecasts. Forecasts use only preceding returns. Expected shortfall integrates the tail quantile function and includes fractional mass at the VaR boundary.

![Rolling VaR and exceptions](figures/risk-backtest.png)

The figure reproduces the original study with 750 forecasts at 97.5% confidence. It records 21 exceptions against a nominal expectation of 18.75. The newer four-method lab uses a separate fixed synthetic tape with a labeled high-volatility block.

<!-- page -->

#### Multi-asset risk and stress testing

For correlated USD options, sample or EWMA covariance and optional diagonal shrinkage drive common physical scenarios. Component ES allocates the portfolio tail by position and underlying. Incremental ES measures the change from removing a position on the same shocks. Scenario Analysis compares combined equity, volatility and flat-rate stresses and reconciles P&L by instrument and factor.

#### Rates, FX and credit extensions

The first versions of these modules worked in year fractions on a single curve. The dated extensions described next add calendars, day counts, OIS discounting, a smile and simulated exposure. A single curve is bootstrapped from deposits and par swaps with log-linear discount interpolation [18], and every quote reprices within 1e-12. In the example curve, a 7-year payer swap's key-rate DV01 sits only in the 7-year bucket, at USD 6,027 per 10 million notional. Caps and floors use Black-76 or Bachelier [14–15]. Cap minus floor equals the swaplet strip within 1e-14, and both formulas agree with QuantLib within 1e-14.

FX options use Garman–Kohlhagen [16] with spot, forward and premium-adjusted deltas [17]. Premium-adjusted call deltas are not monotone in strike, so the market branch above the delta maximum is returned. Deltas, strikes from delta and delta-neutral ATM strikes agree with QuantLib's BlackDeltaCalculator.

Credit uses piecewise-constant hazards and fixed recovery, independent of rates [19]. Both CDS legs, including the premium accrued on default, are integrated exactly on each segment and agree with adaptive quadrature within 1e-11. Five spread quotes from 60 to 150 bp bootstrap to survival of 0.770 at ten years. Unilateral CVA on a 10 million 5-year FX forward, from a simulated expected-exposure profile, is about USD 41,600. Wrong-way risk, collateral and netting are excluded.

![Curve, FX delta conventions and CDS survival](figures/extensions.png)

**Calendars and multi-curve.** The US settlement and TARGET calendars, five day counts and backward schedules match QuantLib 1.44 on every day from 1990 to 2099 and on 60,000 random schedules. An OIS discount curve and a 3-month projection curve, the latter calibrated to a fixing deposit, FRAs and swaps discounted on OIS, both match QuantLib's bootstrap with the same helpers within 2e-12 in discount factor. In the example, the 3×6 term basis over compounded OIS is 40.5 bp and the 6×9 basis is 60.2 bp. Discounting a 10-year swap on its own projection curve instead of OIS moves its par rate by about 0.5 bp.

**FX smile.** From an ATM volatility of 9.5%, a 25-delta risk reversal of −1.2% and a broker butterfly of 0.35%, all in premium-adjusted spot delta, the implied smile strangle is 0.394%. The vanna–volga smile then passes exactly through the three pillars. It agrees with the first-order Castagna–Mercurio formula within 0.001 in volatility between the pillars and diverges in the far wings, as expected.

**Real Treasury curves.** The rates code was checked on real, public 2025 data: 249 daily US Treasury par curves and the Federal Reserve's Gürkaynak–Sack–Wright fitted curves for the same days.
- From the Fed's published Svensson parameters, our code reproduces its published zero yields, and through our par formula its published par yields, to the 4-decimal rounding of the published figures.
- Every Treasury curve bootstraps and reprices its quotes.
- Our bootstrapped zero rates differ from the Fed's fitted zeros by a median of 0.6–9.4 bp, depending on maturity. That tracks the 1.1–5.1 bp gap between the two sources' own par yields, which reflect different securities and fitting methods.

**Exposure and wrong-way CVA.** A 5-year payer swap simulated under Hull–White, with mean reversion 0.05 and volatility 1%, has a discounted EE at each reset that matches the Jamshidian swaption price within sampling error: USD 15,355 against 15,368 per million at two years. For a 5-year FX forward with a 3% hazard rate, CVA per million is USD 2,208, 5,125 and 8,796 at copula correlations −0.5, 0 and +0.5. The independent-default value is 5,220.

### 9. High-performance computing architecture

The C++20 layer covers analytical European pricing, terminal Monte Carlo, Heston QE-M Monte Carlo and discretely monitored Asian Monte Carlo with a geometric control variate. It uses deterministic chunks, streaming moments and a stable reduction order. pybind11 releases the GIL for the native simulation. Python and SciPy provide PDE, Heston, calibration and risk orchestration. FastAPI supplies computed results to the React workstation and SQLite stores experiment metadata and outputs. Expensive modules run as bounded background jobs in separate processes. Progress is streamed over server-sent events, and cancellation stops the worker process. Imported USD call chains are stored immutably by content hash and can be exported to Parquet with their provenance.

### 10. Experimental methodology

The European call uses S = K = 100, T = 1, r = 5%, q = 0 and σ = 20%. Monte Carlo uses seeds 42–65. PDE time and space counts increase together. Timings are medians of five repetitions after warm-up. The portable studies used NumPy/SciPy on an Intel i7-10750H with Python 3.13.2.

### 11. Empirical validation

Twelve Heston prices agreed with a Riccati ODE and Fourier-cosine reference within USD 1.87e-11. A fit to noiseless quotes priced three withheld strikes at a new maturity within USD 2.82e-12. The Linux native baseline at commit c13e339 passed 67 tests, one Release CTest, and one ASan/UBSan CTest. Maximum QuantLib differences were USD 2.85e-14 or less for 18 Black prices and USD 8.73e-12 or less for 12 Heston prices.

At ac43697, Linux passed all 317 tests with the native engine and QuantLib required. Python core statement coverage was 92%. The same 0.1.2 C++ sources passed Release and ASan/UBSan CTest. Windows passed 296 portable tests with 21 live QuantLib skips. Edge verified five viewport sizes, experiment replay and export.

GitHub Actions run 50618724330 at 4fa7ab7 passed 465 tests on Ubuntu, with the native engine and QuantLib required and no skips. Python core statement coverage was 93.54%. It also passed Release and sanitizer CTest, notebook execution, npm audit with no high-severity findings, Chromium acceptance at five viewport sizes, and container persistence after recreation. All 25 research notebooks execute with assertions. The first four workstation tasks were merged in trial onto 4fa7ab7 and passed the same suite plus Edge acceptance at five viewport sizes.

### 12. Performance benchmarks

The 20 December rerun on the same Windows NumPy host adds peak traced memory per call. tracemalloc covers Python and NumPy allocations only, so native rows would be lower bounds.

| Workload | Size | Median | Peak traced memory |
| --- | ---: | ---: | ---: |
| Antithetic terminal GBM | 1 million paths | 13.649 ms | 1.5 MiB |
| Portfolio marks and Greeks | 10,000 positions | 84.972 ms | 4.0 MiB |
| Crank–Nicolson | 320 intervals | 19.067 ms | below 0.1 MiB |
| Heston surface | 78 quotes | 20.639 ms | 0.2 MiB |
| Heston calibration | 78 quotes | 493.738 ms | 0.4 MiB |
| Heston calibration, vega objective, 4 starts | 78 quotes | 1,905 ms | 0.4 MiB |
| Monte Carlo Greeks, pathwise | 800,000 paths | 51.375 ms | 43.5 MiB |
| Monte Carlo Greeks, likelihood ratio | 800,000 paths | 53.289 ms | 48.8 MiB |

Fitted exponents give time growing as n^0.91 and memory as n^0.45 for chunked GBM paths. Portfolio marking is linear in both. The Monte Carlo Greeks keep every draw for their standard errors, so memory grows linearly. The default Heston calibration rose from 86 ms at the first checkpoint to 494 ms. The increase comes from the short-maturity convergence check and the Jacobian behind the new standard errors.

<!-- page -->

### 13. Numerical convergence analysis

![Monte Carlo and PDE convergence](figures/convergence.png)

At 65,536 terminal draws the observed RMSE was USD 0.0700 for plain sampling and USD 0.0423 for antithetic sampling. Refining the PDE from 80 to 640 intervals reduced absolute error from USD 0.000166 to 0.00000108. On the 240 synthetic calls used to select the mesh rule, scaling the grid reduced the largest error from USD 0.1243 to 0.00481. On a separate 512-contract sample the maximum was USD 0.00402.

### 14. Limitations

Experiments use synthetic data, and the option studies use flat rates. The rates code has been validated on real public Treasury curves; the option and credit models have not been validated against market quotes. Calibration standard errors are local and asymptotic. The rates modules have no settlement lags, IMM dates or convexity adjustment. The FX smile uses vanna–volga, whose far wings can leave arbitrage bounds. Wrong-way risk uses an uncalibrated Gaussian copula and ignores collateral and netting. The library is a research tool, not a trade-booking system. The multi-asset risk example covers three USD underlyings and fixed quote volatilities within each horizon. The stock-and-option hedge marks use Black-Scholes evaluated at the simulated volatility state, with stock and option spreads, slippage, and liquidation. A model-consistent price delta can leave jump exposure. In one seeded study at 192 rebalances the RMS errors were USD 8.94 for Merton delta, USD 8.17 for the premium-matched Black-Scholes delta, and USD 21.69 unhedged.

The Linux baseline measurements were 25.479 ms with one worker and 12.065 ms with four for one million antithetic paths on a two-CPU-quota AMD EPYC 7763 VM. At 10,000 paths four workers were slightly slower. Hardware and engine differences preclude a cross-platform speedup claim.

### 15. Future research

Validate calibration and backtests on licensed observed quotes and returns. Connect the rates and FX extensions to the portfolio factor maps, and add multi-curve discounting and an FX smile. Add independent hedge performance studies across contract, jump, and volatility regimes. Further validation should measure tail accuracy on additional payoff types and under changes in market regime.

<!-- page -->

### 16. References

1. Black, F., and Scholes, M. (1973). [The Pricing of Options and Corporate Liabilities](https://www.journals.uchicago.edu/doi/10.1086/260062).
2. Merton, R. C. (1973). [Theory of Rational Option Pricing](https://doi.org/10.2307/3003143).
3. Heston, S. L. (1993). [A Closed-Form Solution for Options with Stochastic Volatility](https://doi.org/10.1093/rfs/6.2.327).
4. Glasserman, P. (2004). [Monte Carlo Methods in Financial Engineering](https://link.springer.com/book/10.1007/978-0-387-21617-1).
5. Shreve, S. E. (2004). [Stochastic Calculus for Finance II](https://link.springer.com/book/9780387401010).
6. Hull, J. C. [Options, Futures, and Other Derivatives](https://www.pearson.com/en-gb/subject-catalog/p/options-futures-and-other-derivatives-global-edition/P200000004519/9781292410654).
7. Gatheral, J. (2006). [The Volatility Surface](https://onlinelibrary.wiley.com/doi/book/10.1002/9781119202073).
8. Longstaff, F. A., and Schwartz, E. S. (2001). [Valuing American Options by Simulation](https://doi.org/10.1093/rfs/14.1.113).
9. Carr, P., and Madan, D. (1999). [Option Valuation Using the Fast Fourier Transform](https://engineering.nyu.edu/sites/default/files/2018-08/CarrMadan2_0.pdf).
10. Hagan, P. S., Kumar, D., Lesniewski, A. S., and Woodward, D. E. (2002). [Managing Smile Risk](https://www.wilmott.com/managing-smile-risk/).
11. Boyd, S., and Vandenberghe, L. (2004). [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/).
12. Fang, F., and Oosterlee, C. W. (2008). [A Novel Pricing Method for European Options Based on Fourier-Cosine Series Expansions](https://epubs.siam.org/doi/10.1137/080718061).
13. Broadie, M., and Glasserman, P. (1996). [Estimating Security Price Derivatives Using Simulation](https://doi.org/10.1287/mnsc.42.2.269). Management Science 42(2).
14. Black, F. (1976). [The Pricing of Commodity Contracts](https://doi.org/10.1016/0304-405X(76)90024-6). Journal of Financial Economics 3.
15. Bachelier, L. (1900). Théorie de la spéculation. Annales scientifiques de l'École Normale Supérieure 17.
16. Garman, M. B., and Kohlhagen, S. W. (1983). [Foreign Currency Option Values](https://doi.org/10.1016/S0261-5606(83)80001-1). Journal of International Money and Finance 2(3).
17. Reiswich, D., and Wystup, U. (2010). A Guide to FX Options Quoting Conventions. The Journal of Derivatives 18(2).
18. Hagan, P. S., and West, G. (2006). Interpolation Methods for Curve Construction. Applied Mathematical Finance 13(2).
19. O'Kane, D. (2008). Modelling Single-name and Multi-name Credit Derivatives. Wiley.
20. Castagna, A., and Mercurio, F. (2007). The Vanna-Volga Method for Implied Volatilities. Risk, January.
21. Andersen, L. (2008). Simple and Efficient Simulation of the Heston Stochastic Volatility Model. Journal of Computational Finance 11(3).
22. Brigo, D., and Mercurio, F. (2006). Interest Rate Models: Theory and Practice. Springer.
23. Gregory, J. (2020). The xVA Challenge. Wiley.
24. Gürkaynak, R. S., Sack, B., and Wright, J. H. (2007). [The U.S. Treasury Yield Curve: 1961 to the Present](https://www.federalreserve.gov/data/yield-curve-tables/feds200628_1.html). Journal of Monetary Economics 54(8).
25. U.S. Department of the Treasury. [Daily Treasury Par Yield Curve Rates](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve), 2025.

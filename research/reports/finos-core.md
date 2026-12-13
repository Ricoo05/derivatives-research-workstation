# FINOS Core

## A High-Performance Framework for Stochastic Derivatives Valuation, Numerical Calibration and Portfolio Risk Analytics

**Research report · Version 0.1.2 · 13 December 2026**

### 1. Abstract

FINOS Core combines analytical, simulation, finite-difference, and transform pricing with calibration, portfolio risk, and a reproducible browser workstation. Independent numerical references agreed within USD 2e-11 on a 12-price Heston fixture. The constrained SSVI demo removed one calendar crossing and three negative butterflies from a distorted synthetic quote grid. The portable regression checkpoint passed 296 tests, and the workstation reproduced saved research results through its API and browser.

### 2. Introduction

A valuation stack needs cross-checks that exercise different numerical mechanisms. The platform uses a closed-form European baseline to study discretization and sampling error, then uses an independent Heston solver and withheld quotes to probe the calibration pipeline. The portfolio studies use a distinct scenario distribution for risk.

### 3. Related literature

Black and Scholes and Merton establish the option-pricing baseline [1–2]. Heston derives stochastic-volatility valuation [3]. Glasserman and Shreve cover simulation and risk-neutral valuation [4–5]. Hull and Gatheral provide practical background on derivatives and volatility [6–7]. The independent Fourier-cosine check follows the method of Fang and Oosterlee [12].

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

Crank-Nicolson uses a prepaid-forward grid, strike-cell smoothing and implicit initial half-steps. The grid width scales with total volatility. The American solver uses backward Euler with policy iteration. Longstaff-Schwartz trains the exercise policy and values it on independent paths, with a control variate on the holdout sample. Barrier and lookback notebooks compare continuous monitoring with explicitly scheduled observations.

### 7. Model calibration

Heston calibration reports price errors, Jacobian rank, and refined quadrature at the solution. Fixed-beta SABR fits Black implied-volatility quotes for one expiry, with residual and identification diagnostics. Seven published QuantLib fixture values matched within 1.31e-13 in decimal volatility. [Hagan et al.](https://www.wilmott.com/managing-smile-risk/)

SSVI anchors each expiry to its ATM total variance. Nondecreasing interpolation and the shape bound enforce the Gatheral-Jacquier sufficient conditions through the last expiry. The separate grid checker compares observed and fitted call-price and calendar diagnostics. The distorted example has 88.13 volatility basis points of fit RMSE, showing the trade-off between the quotes and the constraints. [Gatheral and Jacquier](https://arxiv.org/abs/1204.0646)

### 8. Portfolio risk methodology

Portfolio loss is starting NPV minus horizon NPV. The walk-forward one-day study compares historical and Gaussian full revaluation with delta-normal and delta-gamma forecasts. Forecasts use only preceding returns. Expected shortfall integrates the tail quantile function and includes fractional mass at the VaR boundary.

![Rolling VaR and exceptions](figures/risk-backtest.png)

The figure reproduces the original study with 750 forecasts at 97.5% confidence. It records 21 exceptions against a nominal expectation of 18.75. The newer four-method lab uses a separate fixed synthetic tape with a labeled high-volatility block.

<!-- page -->

#### Multi-asset risk and stress testing

For correlated USD options, sample or EWMA covariance and optional diagonal shrinkage drive common physical scenarios. Component ES allocates the portfolio tail by position and underlying. Incremental ES measures the change from removing a position on the same shocks. Scenario Analysis compares combined equity, volatility and flat-rate stresses and reconciles P&L by instrument and factor.

### 9. High-performance computing architecture

The C++20 layer covers analytical European pricing and terminal Monte Carlo. It uses deterministic chunks, streaming moments and a stable reduction order. pybind11 releases the GIL for the native simulation. Python and SciPy provide PDE, Heston, calibration and risk orchestration. FastAPI supplies computed results to the React workstation and SQLite stores experiment metadata and outputs.

### 10. Experimental methodology

The European call uses S = K = 100, T = 1, r = 5%, q = 0 and σ = 20%. Monte Carlo uses seeds 42–65. PDE time and space counts increase together. Timings are medians of five repetitions after warm-up. The portable studies used NumPy/SciPy on an Intel i7-10750H with Python 3.13.2.

### 11. Empirical validation

Twelve Heston prices agreed with a Riccati ODE and Fourier-cosine reference within USD 1.87e-11. A fit to noiseless quotes priced three withheld strikes at a new maturity within USD 2.82e-12. The Linux native baseline at commit c13e339 passed 67 tests, one Release CTest, and one ASan/UBSan CTest. Maximum QuantLib differences were USD 2.85e-14 or less for 18 Black prices and USD 8.73e-12 or less for 12 Heston prices.

At ac43697, Linux passed all 317 tests with the native engine and QuantLib required. Python core statement coverage was 92%. The same 0.1.2 C++ sources passed Release and ASan/UBSan CTest. Windows passed 296 portable tests with 21 live QuantLib skips. Edge verified five viewport sizes, experiment replay and export.

### 12. Performance benchmarks

| Workload | Size | Windows NumPy/SciPy median |
| --- | ---: | ---: |
| Antithetic terminal GBM | 1 million paths | 13.074 ms |
| Portfolio marks and Greeks | 10,000 positions | 78.293 ms |
| Heston calibration | 78 quotes | 86.363 ms |

<!-- page -->

### 13. Numerical convergence analysis

![Monte Carlo and PDE convergence](figures/convergence.png)

At 65,536 terminal draws the observed RMSE was USD 0.0700 for plain sampling and USD 0.0423 for antithetic sampling. Refining the PDE from 80 to 640 intervals reduced absolute error from USD 0.000166 to 0.00000108. On the 240 synthetic calls used to select the mesh rule, scaling the grid reduced the largest error from USD 0.1243 to 0.00481. On a separate 512-contract sample the maximum was USD 0.00402.

### 14. Limitations

Experiments use synthetic data and flat rates. The multi-asset risk example covers three USD underlyings and fixed quote volatilities within each horizon. The stock-and-option hedge marks use Black-Scholes evaluated at the simulated volatility state, with stock and option spreads, slippage, and liquidation. A model-consistent price delta can leave jump exposure. In one seeded study at 192 rebalances the RMS errors were USD 8.94 for Merton delta, USD 8.17 for the premium-matched Black-Scholes delta, and USD 21.69 unhedged.

The Linux baseline measurements were 25.479 ms with one worker and 12.065 ms with four for one million antithetic paths on a two-CPU-quota AMD EPYC 7763 VM. At 10,000 paths four workers were slightly slower. Hardware and engine differences preclude a cross-platform speedup claim.

### 15. Future research

Validate calibration and backtests on licensed observed quotes and returns. Extend factor maps to currencies and rate curves. Add independent hedge performance studies across contract, jump, and volatility regimes. Further validation should measure tail accuracy on additional payoff types and under changes in market regime.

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

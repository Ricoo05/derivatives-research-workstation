# FINOS Core

## A High-Performance Framework for Stochastic Derivatives Valuation, Numerical Calibration and Portfolio Risk Analytics

**Research report · Version 0.1.1 · 5 December 2026**

### 1. Abstract

FINOS Core combines analytical, Monte Carlo and finite-difference European pricing with stochastic-volatility simulation, model calibration and a browser research workstation. On the documented portable checkpoint, independent numerical references agreed within USD 2e-11 on a 12-price Heston fixture. A converging PDE grid reduced the at-the-money pricing error to USD 0.000587. A seeded synthetic backtest registered 21 daily VaR exceptions over 750 forecasts.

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

The simulation truncates the variance entering drift and diffusion at zero and advances the price in log space. This discretization preserves positive spot and incurs finite-step bias in the variance law.

<!-- page -->

### 6. Numerical pricing techniques

For European Monte Carlo, exact GBM terminal draws eliminate time-discretization error. Antithetic sampling evaluates Z and −Z. Each paired payoff average is treated as one observation for standard errors.

The finite-difference solver changes variables to x = log(S/S₀). In time to expiry τ, its equation is Vτ = (σ²/2)Vₓₓ + (r − q − σ²/2)Vₓ − rV. Crank–Nicolson uses centered differences and initial implicit half-steps to damp high-frequency error from the payoff kink. The fitted Heston pricer uses characteristic-function inversion via Gauss–Legendre quadrature.

### 7. Model calibration

The objective minimizes the sum of squared price residuals over a bounded parameter domain. The application starts away from the parameters used to generate its synthetic chain. It reports price RMSE, local Jacobian rank and conditioning, and reprices the fit with wider, finer quadrature. The surface checks strike monotonicity, convexity and calendar consistency at sampled or interpolated forward moneyness. Observations were noiseless, and local rank alone does not establish global identifiability.

### 8. Portfolio risk methodology

A portfolio loss is baseline present value minus horizon revaluation. The workbench shocks one equity factor, rolls option maturities and holds implied volatility constant for the horizon. Empirical VaR is the loss quantile. Expected shortfall averages the quantile function above that confidence level and includes fractional boundary mass. The separate stress workflow can shock spot and implied volatility together.

![Rolling VaR and exceptions](figures/risk-backtest.png)

The backtest uses 1,000 seeded Gaussian log returns, a rolling window of 250 prior shocks, and a constant-maturity call/put book with frozen implied volatility. It observes 21 exceptions in 750 forecasts at 97.5% VaR. The nominal expectation is 18.75. Serial dependence from overlapping windows and the synthetic data-generating process limit interpretation.

<!-- page -->

### 9. High-performance computing architecture

The C++20 layer covers analytical European pricing and terminal Monte Carlo. It uses deterministic chunks, streaming moments and a stable reduction order. pybind11 releases the GIL for the native simulation. Python and SciPy provide PDE, Heston, calibration and risk orchestration. FastAPI supplies computed results to the React workstation and SQLite stores experiment metadata and outputs.

### 10. Experimental methodology

Convergence studies use a European call with S = K = 100, T = 1, r = 5%, q = 0 and σ = 20%. Monte Carlo uses 24 replications with seeds 42–65. PDE time and spatial counts increase together. Benchmarks use five timed repetitions after a warm-up on an Intel Core i7-10750H with Python 3.13.2. The executed study backend is NumPy with SciPy.

### 11. Empirical validation

Direct discounted-payoff integration independently validates European prices. A numerical Riccati ODE and Fourier-cosine put expansion, converted by parity, independently validate 12 Heston call prices. Their maximum absolute discrepancy is USD 1.87e-11. A displaced fit to independent noiseless quotes achieved a maximum error below USD 2.82e-12 at three withheld strikes and a withheld maturity. The portable suite passed 46 cases and skipped 21 cases requiring live QuantLib.

### 12. Performance benchmarks

| Workload | Size | Median |
| --- | ---: | ---: |
| Antithetic terminal GBM | 1 million paths | 13.074 ms |
| Portfolio marks and Greeks | 10,000 positions | 78.293 ms |
| Heston calibration | 78 quotes | 86.363 ms |

### 13. Numerical convergence analysis

![Monte Carlo and PDE convergence](figures/convergence.png)

At 65,536 terminal draws the observed RMSE was USD 0.0700 for plain sampling and USD 0.0423 for antithetic sampling. Refining the PDE from 80 to 640 intervals reduced error from USD 0.0379 to 0.000587, with approximately a factor of four per doubling on this fixture.

<!-- page -->

### 14. Limitations

The experiments use synthetic data and flat rates. The risk study covers one equity factor and one currency and uses a constant-volatility marking rule. Hedge simulation approximates continuous dividend accrual between discrete rebalances. The reported results cover European contracts. The 21 live QuantLib tests and native runtime checks remain open because Windows Application Control blocked the libraries and locally compiled executable. Native throughput and sanitizers still require measured runs.

### 15. Future research

Execute native C++ and QuantLib checks on a compatible runner. Add observed chains and spread-aware calibration to test parameter stability. Extend valuation to American options and transform grids using the methods in [8–9], and evaluate SABR and constrained surface fits with [10–11]. Extend the portfolio backtest to observed multivariate returns and compare exceptions and tail loss under model changes.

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

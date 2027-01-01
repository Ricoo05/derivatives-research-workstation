# Validation checkpoints

The Windows checkpoint used Python 3.13.2, NumPy 2.5.5, and Microsoft Edge 158.0.4370.61. The native C++20 library, CTest executable and Python extension built with MSVC 19.44. Windows Application Control blocked the test executable, the Python extension and QuantLib. The backend used its explicitly selected NumPy implementation for the measurements below.

## Current main

At `310050a`, the Python and API suite was run on Linux with Python 3.13.18, QuantLib 1.44 and one BLAS/OpenMP thread. It used the native engine with `DERIVWS_REQUIRE_QUANTLIB=1`.

| Check | Observed result |
| --- | --- |
| Linux native Python and API suite, QuantLib required | 533 passed, no skips, 94% Python core statement coverage |

This run covered pytest only. Windows, CTest, sanitizer and browser results below belong to their own revisions.

## Version 0.1.2

The application under test was `ac4369774d7838d81f1d36888cbe3714b296795f`. The Linux runner compared package and C++ sources with `92e9a69` before reusing that wheel. The later revision changed the workstation grid policy and added a regression case and a study. The tables and figures from older checkpoints below retain their original dates or revisions.

| Check | Observed result |
| --- | --- |
| Linux native Python and API suite, QuantLib required | 317 passed, 92% Python core statement coverage |
| Release CTest and ASan/UBSan CTest on identical C++ sources | 1/1 in each configuration |
| Windows CPython 3.13 installed wheel with `DERIVWS_ENGINE=numpy` | 296 passed, 21 live QuantLib skips, two dependency warnings, 94% Python core statement coverage |
| Notebook execution | 15/15 on Windows, 15/15 on Linux at `92e9a69` with unchanged notebook sources |
| Edge with local FastAPI and temporary SQLite | Acceptance passed at five viewport sizes, including rare-event screening and replay |

Coverage concerns the Python library only. Windows Application Control prevented native execution. The Windows command used `-p no:hypothesispytest` because the reporting plug-in was blocked. No project test relies on that plug-in.

| Artifact | SHA-256 |
| --- | --- |
| Git archive of `ac43697` | `1710ca0914481b93acc68641921a2d6e1b60ee8d91fb99665df102e2f777265a` |
| Git archive of `92e9a69` | `ec9fb95e6f966b43c8294fdfc1714bae49bcd03a0d16c6bace0f6ba2b163374d` |
| Windows wheel built from `92e9a69` | `66a592c678e98bc206af2cca905b202c097507c02c00f3c419bb2651c60ed2d4` |
| Source distribution built from `92e9a69` | `0c3f40ee840975d96cc8d549d9e1493940266b32486a9244fdbdd67783e059fe` |

## Pricing release review

A regression at spot and strike 100, zero rates and yields, maturity 0.02 years and annual volatility 1% exposed an over-wide spatial grid. The old European calculation returned USD 0.00990090 against the analytical USD 0.05641895. The revised grid returned USD 0.05641870. At zero carry, waiting is optimal for either convex payoff. The 800-interval American price was USD 0.05640732, compared with USD 0.03449637 before the fix.

The European scheme works with discounted spot and strike. It solves the out-of-the-money leg and adds intrinsic by parity. With total volatility `w = σ√T`, the log-grid half-width is `R = 8w + w²/2`. The up and down intensities sum to `σ²/h²` and have ratio `exp(−h)`, so the discrete generator annihilates both a constant and the underlying. In the strike cell, integrating the linear part of the payoff kink adds `B × max(h/2 − d, 0)²/(2h)` to the nearest interior node, where B is discounted strike and d is its log-distance from that node. Two initial pairs of implicit half-steps damp high frequencies. American exercise retains the original carry and obstacle system, with the arbitrary minimum log-width removed.

The workstation chooses `n = max(200, 2 ceil(R / 0.04))` spatial intervals and `max(150, floor(n/2))` time steps. The exported `pde_grid` records both. The library still accepts explicit grid sizes for convergence experiments.

| Synthetic European calls at spot 100 | Cases | Median absolute error (USD) | Maximum (USD) | Above USD 0.01 |
| --- | ---: | ---: | ---: | ---: |
| Fixed 200 × 150 grid | 240 | 0.000223 | 0.124265 | 43 |
| Workstation grid | 240 | 0.000223 | 0.004806 | 0 |

Run `python -m research.pde_review` to reproduce the comparison with analytical values. The largest error was the five-year, strike 150 call at zero carry and 100% volatility. The workstation used 1,020 × 510 intervals. Both rows use the revised solver. This grid helped select the resolution rule, so these numbers describe in-sample absolute error. They provide no bound on other inputs or relative accuracy for tiny premiums. An option with a strike beyond the truncated domain can have a positive analytical premium even if the PDE returns zero.

### Unseen parameter combinations

After freezing the mesh rule at `ac43697`, a second, independently drawn sample of 512 calls and puts had median absolute error USD 0.000660, 95th percentile USD 0.002830 and maximum USD 0.004023. This tests a wider set of parameters at the same spot scale. It does not test market fit. The reference is the closed-form implementation. The payoff integration tests independently check selected cases.

```python
import numpy as np
from deriv_workstation import Contract, price
from deriv_workstation.pde import european_pde
from backend.workflows import european_grid

errors = []
for i, (u, v, w, y, z) in enumerate(np.random.default_rng(13012027).random((512, 5))):
    t, vol = .02 * 250**v, .01 + .99*z
    args = (100., 100*np.exp(1.4*u-.7), t, -.1+.35*w, .2*y, vol, i % 2 == 0)
    errors.append(abs(european_pde(*args, **european_grid(vol, t)) - price(Contract(*args))))
print(np.quantile(errors, [.5, .95, 1.]))
```

### Confidence intervals and replay

The antithetic normal approximation now omits intervals when variance is zero or the expected number of paying pairs is below 30. For N paths and single-path exercise probability p, the expected count is `(N/2) min(1, 2p)`. This is a screening heuristic. Tail skewness can still cause poor interval coverage. Old experiments remain stored. Replay compares the returned result with the saved JSON and reports any differences.

Run `python -m pytest tests/test_pricing_review.py tests/test_american_pde.py` for zero-carry limits, discounted-payoff integration, parity, mesh stability and sparse-event checks. The integration cases allow USD 0.003 for first-order time stepping and USD 0.0003 for Crank–Nicolson on the specified grids. The separate tree comparisons below check the American exercise constraint.

## Mathematical and API tests

At the 0.1.1 checkpoint, 46 Python tests passed and 21 QuantLib-dependent cases were skipped. Python core statement coverage was 93%. Coverage excludes the C++ implementation. The exact commands appear in the project README.

| Check | Evidence and tolerance |
| --- | --- |
| European calls and puts | Six prices agreed with direct integration of the discounted terminal payoff within USD 2e-12 |
| Heston Fourier price | Matched the published cached value of 0.0404774515 within 1e-8 under the same model parameters and Actual/Actual ISDA year fraction |
| Independent Heston calculation | Twelve calls compared against independently integrated Riccati ODEs and cosine-series put payoffs with parity. The maximum absolute difference was 1.87e-11 USD |
| Calibration holdout | Fit five parameters from a displaced initial guess on 12 independent synthetic quotes. Three new strikes at a withheld maturity had absolute pricing errors below 2.82e-12 USD |
| Implied volatility in the tails | Newton, Brent and bisection recovered 0.35 to within 1e-11 for both a call and a put worth less than 1e-17 USD |
| European PDE refinement | Errors decreased at 80, 160 and 320 spatial steps. The tested 320-step error was below USD 0.004 |
| Greeks and cash digital | Central finite differences agreed within the test tolerances for delta, gamma, vega, rho, theta and the digital strike derivative |
| Variance and paths | Seeded GBM and Heston tests checked the simulated mean within five estimated standard errors and nonnegative reported variance |
| Heston fit | Recovered five parameters on a noiseless synthetic chain and passed the residual and parameter tolerances |
| Portfolio and hedge | Offsetting trades cancelled exactly, empirical expected shortfall accounted for fractional tail mass, and the hedge ledger matched cash plus stock less liability |

The [QuantLib cached Heston fixture](https://github.com/lballabio/QuantLib/blob/master/test-suite/hestonmodel.cpp#L404) provides the independent Heston target used on Windows.

## Browser acceptance

The local Edge run verified the synthetic snapshot, creation of a European option, comparison across three numerical methods, recalculation after editing the strike, Heston fitting, the interactive WebGL surface and maturity selector, editing a multi-instrument portfolio, portfolio risk, scenario analysis, hedging, saving an experiment, reproducible reload, JSON export and layout restore. It exercised the keyboard command palette and checked horizontal overflow at 1920×1080, 1440×900, 1366×768, 820×1180 and 390×844.

## Benchmark checkpoint

Each workload is timed five times after one warm-up. The first checkpoint ran on an Intel Core i7-10750H. The one-million-path result uses exact GBM terminal draws in antithetic pairs. It measured a 13.074 ms median runtime and USD 0.01042 standard error. Marking 10,000 options and computing Greeks measured a 78.293 ms median. The 78-quote Heston calibration measured an 86.363 ms median.

The 20 December rerun on the same Windows NumPy host adds peak traced memory per call and fitted scaling exponents. The one-million-path GBM median was 13.649 ms with a 1.5 MiB peak. Paths are simulated in chunks, so memory grows as n^0.45 while time grows as n^0.91. Marking 10,000 options took 84.972 ms, with time and memory both linear in the position count. Monte Carlo Greeks at 800,000 paths took 51 to 53 ms and 44 to 49 MiB. Their memory is linear because all terminal draws are kept to compute standard errors.

The default Heston calibration now takes a 493.7 ms median, against the earlier 86.4 ms. The increase comes from the convergence check on the integration rule added for short maturities. It also comes from the finite-difference Jacobian behind the new standard errors. The vega-weighted fit from four starts took 1.905 s.

Peak memory comes from tracemalloc. It covers Python and NumPy allocations but not memory inside the C++ engine, so native rows are lower bounds. These are local NumPy and SciPy measurements. See the [raw samples](../benchmarks/results.json) and `python -m scripts.benchmark`.

## Linux native validation

The runner verified source archive SHA-256 `838c85f68e29c47c7bba0d23e85b06ed4b7c828a877d58b73684575284668f4d` for commit `c13e339fee1a60137741c925edd76434e7f97130`. Debian 13.7 on an AMD EPYC 7763 used GCC 14.2, Python 3.12.14 and QuantLib 1.44. The VM had three CPUs in its affinity mask and a two-CPU quota. CTest and pytest ran serially with BLAS and OpenMP capped at one thread.

Release CTest passed 1/1. The same test passed 1/1 under AddressSanitizer and UndefinedBehaviorSanitizer. With the compiled extension required, pytest passed 67/67 in 2.16 seconds and emitted one Starlette TestClient deprecation warning. Maximum absolute price discrepancies against QuantLib were USD 2.85e-14 or less for 18 Black prices and USD 8.73e-12 or less for 12 Heston prices. The Heston prices exercise the Python/SciPy implementation. [Test and numerical log excerpts](validation/linux-c13e339.txt)

| Antithetic paths | One worker, median ms | Four workers, median ms | Absolute error, USD | Standard error, USD |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 0.228 | 0.240 | 0.253108 | 0.105742 |
| 100,000 | 2.860 | 1.279 | 0.004124 | 0.033093 |
| 1,000,000 | 25.479 | 12.065 | 0.012111 | 0.010412 |

One and four workers returned identical estimates and standard errors for all three path counts with seed 42. At one million paths the four-worker run achieved a 2.11× speedup (25.479 / 12.065). Four workers took slightly longer at 10,000 paths. Each configuration had one warm-up and five timed runs. [Original benchmark samples](../benchmarks/linux-native-c13e339.json)

## VaR exception backtest

At 97.5% confidence, the rolling synthetic study recorded 21 exceptions in 750 forecasts against an expectation of 18.75. An exception requires realized loss to strictly exceed the forecast. The successive miss/miss, miss/hit, hit/miss and hit/hit counts were 707, 21, 21 and 0.

| Likelihood-ratio test | Statistic | Asymptotic p-value |
| --- | ---: | ---: |
| Kupiec unconditional coverage | 0.267 | 0.606 |
| Christoffersen first-order independence | 1.212 | 0.271 |
| Conditional coverage | 1.485 | 0.476 |

The unconditional test uses all observations. Independence and joint coverage condition on the initial observation and use the same 749 transitions. Sparse consecutive exceptions and overlapping estimation windows limit interpretation of the asymptotic p-values. A separate regression fixture with five clustered exceptions in 100 forecasts has the nominal 5% exception rate and rejects independence at the 0.1% level. [Executable backtest](../research/notebooks/risk-backtest.ipynb) · [Evaluating interval forecasts](https://users.ssc.wisc.edu/~behansen/718/Christoffersen1998.pdf)

## American exercise

The Python solver uses backward Euler in time and centered differences in log spot. At each time step it solves the coupled equations for exercise and continuation by policy iteration. For price vector `u`, exercise payoff `g`, tridiagonal matrix `A` and right-hand side `b`, the nodewise acceptance criterion is `abs(min(Au − b, u − g)) ≤ 2e−12 × (strike + abs(b))`. This checks the algebraic solve. The grid comparisons below measure the additional discretization error. [Reisinger and Witte on policy iteration for American options](https://doi.org/10.1137/110823328)

Each contract below has a $100 strike and one year to maturity. A separate Cox–Ross–Rubinstein implementation supplied the reference by averaging prices from 4,096 and 4,097 steps to reduce even–odd oscillation. Using 2,048 and 2,049 steps instead changed the references by at most $0.000264. The four error columns are absolute differences per unit in USD. Each grid uses equal counts of time and log-spot intervals.

| Contract (spot, rate, yield, volatility) | Tree reference | 100 | 200 | 400 | 800 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Put ($100, 5%, 0%, 20%) | 6.090458 | 0.040960 | 0.014022 | 0.005410 | 0.002353 |
| Call ($100, 3%, 8%, 25%) | 7.838853 | 0.058503 | 0.019458 | 0.007289 | 0.003098 |
| Call ($110, −2%, 0%, 20%) | 13.319175 | 0.028182 | 0.009398 | 0.005652 | 0.002477 |

An external fixed-point benchmark gives an early-exercise premium of $0.238660 for a one-year put with $100 spot, $95 strike, 7.5% rate, 5% dividend yield and 25% volatility. The 800-interval PDE price less the analytical European price gave $0.235989. Regression thresholds are one cent on the default grid and half a cent on the finer grid for the three tree cases, and half a cent for the external premium. These thresholds apply to the tested contracts. [QuantLib standard American put benchmark](https://github.com/lballabio/QuantLib/blob/master/test-suite/americanoption.cpp#L2066)

The terminal value is intrinsic. Far from the strike, the boundary uses the largest discounted payoff achievable by exercising along the deterministic carry path. At zero volatility that calculation is exact, including when the optimal exercise time lies inside the contract term. The solver rejects drift-dominated spatial grids and time steps that lose strict diagonal dominance. Cash dividends and time-dependent model parameters are outside this solver's scope.

Run `python -m pytest tests/test_american_pde.py` to repeat the comparisons, immediate-exercise cases, deterministic limits, grid checks and coupled exercise test.

## Longstaff–Schwartz exercise policy

The Python estimator simulates exact risk-neutral GBM transitions at equally spaced exercise dates. Regression uses a quadratic basis on in-the-money training spots. It fits the discounted cash-flow difference between the first future exercise and holding to expiry. Adding the known conditional European value gives the continuation estimate. The estimated premium is floored at zero, since waiting until expiry is always feasible. Dates with too few observations or a rank-deficient regression are skipped. The fitted incremental premium is held at its edge value beyond the training range. The time-zero choice compares intrinsic value with both the training continuation estimate and the European value. [Longstaff and Schwartz, 2001](https://doi.org/10.1093/RFS/14.1.113)

A separate random stream values the frozen policy. A coefficient estimated on training paths adjusts the valuation cash flows using the discounted European payoff as a control variate. The normal 95% interval measures sampling error conditional on the fitted policy and coefficient. Regression error and the use of discrete exercise dates affect the comparison with the continuous American option. The normal interval is omitted for fewer than 30 positive simulated payoffs or when the sampled variance is zero. Exact branches report point intervals, including immediate exercise when selected by training.

All four examples below have one year to expiry and 50 exercise intervals. Each uses seed 42 with 32,768 training paths and 65,536 independent valuation paths. The comparison tree uses 4,000 time steps and permits exercise on the same dates. Refining the tree to 5,000 steps changed the reference by at most $0.000157 per unit in this set.

| Contract (spot, strike, rate, yield, volatility) | Aligned tree | LSM value | Holdout standard error | Unadjusted standard error |
| --- | ---: | ---: | ---: | ---: |
| Put ($36, $40, 6%, 0%, 20%) | 4.477927 | 4.475893 | 0.009153 | 0.010898 |
| Put ($100, $100, 5%, 0%, 20%) | 6.078488 | 6.068871 | 0.018580 | 0.026498 |
| Call ($100, $100, 3%, 8%, 25%) | 7.825248 | 7.800674 | 0.030116 | 0.041524 |
| Call ($110, $100, −2%, 0%, 20%) | 13.312345 | 13.292277 | 0.033960 | 0.048410 |

The first case compares to $4.478 in the finite-difference column of the original article. Independent changes to both random streams also move the estimates. For example, seeds 71 and 186 yielded $4.460948 and $4.467767 for the same put. [Published benchmark, Table 1](https://people.math.ethz.ch/~hjfurrer/teaching/LongstaffSchwartzAmericanOptionsLeastSquareMonteCarlo.pdf)

Keeping seed 42, the training sample and the 50-date policy fixed, one million valuation paths for the $100 put returned $6.061528 with a standard error of $0.004771 and conditional interval of [$6.052177, $6.070879]. The aligned tree was $0.016960 higher. The continuous-exercise PDE was $6.088105 on its 800-interval grid. The larger simulation resolves sampling uncertainty more tightly and exposes the gap from approximating the optimal policy. Training stores one spot matrix, and valuation streams in batches of at most 32,768 paths. Run `python -m pytest tests/test_lsm.py` to reproduce the automated comparisons.

## Heston quadratic-exponential simulation

The QE-M scheme matches the first two conditional moments of the CIR variance process. It uses a shifted Gaussian square when the conditional variance divided by the squared conditional mean is at most 1.5. Above that threshold it uses an exponential mixture with a point mass at zero. The log-stock step uses equal integration weights on both variance endpoints and normalizes the conditional stock expectation to `spot × exp((rate − dividend) × dt)`. A grid is rejected if the required variance exponential moment does not exist. Zero vol of vol uses the exact integrated deterministic variance. [Andersen’s derivation](https://www.maths.univ-evry.fr/pages_perso/crepey/Finance/andersen%20vol%20sto.pdf)

For a half-year step with 160,000 paths and seed 42, the standard variance case `(κ, θ, ξ, ρ, v₀) = (2, .04, .35, −.65, .05)` returned a mean of 0.043639 and a second central moment about the exact mean of 0.001213. The CIR targets were 0.043679 and 0.001202. The stress case `(.5, .04, 1, −.9, .04)` gave 0.039996 and 0.015589 versus 0.040000 and 0.015739. The stress case drew zero variance on 81.55% of paths at this step, consistent with the calculated mixture probability of 81.54%. The tests also exercise positive correlation, zero mean reversion, the deterministic and near-deterministic limits, and a grid where the exponential moment diverges.

The one-year stress grid uses the same stress parameters, $100 spot and strike, 3% rate, 1% continuous dividend yield, 600,000 paths per run and seed 42. The characteristic-function reference was $5.883300 at order 448 and cutoff 750. To reduce sampling noise, the payoff adds `0.6 × (forward − terminal_spot)` before discounting. This control has zero expected value under the target stock martingale. Parentheses show one sampling standard error in USD.

| Time steps | Full truncation estimate (SE) | QE-M estimate (SE) |
| ---: | ---: | ---: |
| 2 | 9.751415 (0.009738) | 5.778285 (0.008790) |
| 4 | 9.026157 (0.010489) | 5.847605 (0.008777) |
| 8 | 7.888504 (0.010335) | 5.866229 (0.008805) |
| 16 | 6.974487 (0.009847) | 5.880101 (0.008859) |
| 32 | 6.399332 (0.009363) | 5.873272 (0.008828) |

At 16 steps, the absolute discrepancies from the transform were $1.091186 for full truncation and $0.003200 for QE-M. Those runs took 0.75 s and 1.65 s respectively on the local Windows workstation, measured once per configuration. At finer QE-M grids the differences are comparable to sampling error, so this run does not establish an empirical convergence order. Terminal simulation uses memory proportional to path count and is sampled by the same transitions as the full-history API.

Run `python -m pytest tests/test_heston_qem.py` for the regression checks. They include the published QuantLib cached price and transform comparisons at three strikes across moderate, high-vol-of-vol and positive-correlation cases. [QuantLib Heston cached-price fixture](https://github.com/lballabio/QuantLib/blob/master/test-suite/hestonmodel.cpp#L404)

## Carr–Madan FFT

The FFT prices a single maturity on a grid centered on the requested forward log-moneyness, `log(K/F)`. The transform uses trapezoidal weights, with frequency spacing η and log-strike spacing 2π/(Nη). The algorithm interpolates the damped prices by cubic spline before undoing the exponential damping and converting to USD. Calls use positive α. Puts use α below −1 and their own contour, which avoids cancellation from put–call subtraction. For Heston, the code checks the real moment of order α + 1 against the Riccati explosion horizon. It rejects grids whose in-the-money periodic alias bound exceeds 1e−8 of the prepaid forward for calls or discounted strike for puts. The opposite tail, frequency cutoff and interpolation remain sources of error. The solver rejects material violations of the static price bounds at each requested strike. [Carr and Madan, 1999](https://engineering.nyu.edu/sites/default/files/2018-08/CarrMadan2_0.pdf) · [Lord and Kahl on complex logarithms](https://doi.org/10.1111/j.1467-9965.2010.00416.x)

For a short-dated Black–Scholes–Merton call strip with spot $100, maturity 0.05 years, 4% rate, 1% yield, 23% volatility and strikes 82, 91.2, 96.7, 99.8, 102.7, 108.2 and 117, changing N at η = 0.0625 and damping 1.5 gave these differences from closed form:

| FFT points | Maximum absolute difference (USD) |
| ---: | ---: |
| 2,048 | 0.007500 |
| 4,096 | 0.000121 |
| 8,192 | 0.00001612 |
| 16,384 | 0.00000061 |

Increasing N raises the frequency cutoff and tightens the strike spacing in this comparison. At damping 0.3, halving η and doubling N keeps both the cutoff and strike spacing approximately fixed while doubling the log-strike period. The maximum difference stayed at $0.00001734 in this case. The grid test also rejects a coarser spacing that would have generated a large alias from the in-the-money tail.

For one $100 at-the-money one-year call with 5% rate, 1% yield and 20% volatility, closed form and default FFT both gave $9.826298. The original Crank–Nicolson implementation at 800 spatial and time intervals gave $9.825923. The revised solver gave $9.826296 on the same grid. Antithetic Monte Carlo using one million paths and seed 42 gave $9.832156 with a standard error of $0.010382.

On 4,096 equally spaced strikes from $65 to $150, using $100 spot, one year, 3.5% rate, 1.2% yield and Heston parameters `(2, .04, .35, −.65, .05)`, default FFT and 128-node Gauss–Legendre inversion differed by at most $0.00000066. The local Windows medians over five timings after one warm-up, with BLAS and OpenMP capped at one thread, were 3.43 ms for FFT and 26.25 ms for direct quadrature. This dense-grid timing excludes calibration.

Run `python -m pytest tests/test_fft.py` to verify calls and puts against closed form and independently integrated Riccati equations with cosine payoff inversion. The regression cases cover inaccessible damping moments, the zero-discriminant contour limit and the approach to deterministic variance as vol of vol vanishes.

Since 20 December 2026, the call also rejects strike grids whose spline interpolation error is not resolved. The guard compares a spline through alternate log-strike nodes with the full spline. It takes one eighth of their maximum difference as the error estimate of the full spline and raises above 1e-6 of the price scale. Short maturities therefore need more points. For Black–Scholes–Merton at 20% volatility, 0.02 years needs 16,384 points and 0.05 to 0.1 years needs 8,192. `interpolation_tolerance=None` disables the guard for convergence studies.

## Heston short maturities

Gauss–Legendre inversion now uses composite panels. Panels are added until a dyadic estimate of the integrand tail falls below 1e-10 and the sampled characteristic function is not rising. The rule then doubles its panels until two successive prices agree within 1e-9·max(F, K) and returns the coarser of the pair. Default prices that were already resolved are unchanged to the bit. Prices outside the static bounds by more than 1e-8 of scale raise an error; smaller excursions are clipped onto the bounds. At one day to expiry, the error against the Black–Scholes limit fell from 2.7e-2 to 3.3e-9. Strikes from 5 to 2,000 at 0.25 years agree with that limit within 1e-8·max(100, K). Run `python -m pytest tests/test_heston_short_maturity.py`.

## Implied volatility identification

A quote equal to its intrinsic value, or to zero, is reproduced by every volatility up to some positive level, so it identifies no volatility. `implied_vol` raises `UnidentifiableVolatility` for such quotes and reports that upper level, instead of returning 0. A positive time value also raises when rounding of the quote moves the solved volatility by more than 1e-6 relative. That rounding is 4 ulp of max(quote, intrinsic). `intrinsic="zero"` keeps the previous result. Out-of-the-money quotes as small as 1e-31 USD still invert to 1e-9 relative with all three solvers. Run `python -m pytest tests/test_implied_vol_identification.py`.

## Calibration objectives and diagnostics

`heston.calibrate` fits price residuals, price residuals divided by Black–Scholes vega at each quote's implied volatility, or exact implied-volatility residuals. Residuals can be divided by bid-ask widths. The optimizers are bounded trust region, Levenberg–Marquardt on a logistic box transform, L-BFGS-B and Nelder–Mead. A fit can start from the initial point plus scrambled Sobol points, and every start is reported. Held-out quotes give an out-of-sample RMSE.

The diagnostics report the Jacobian rank and condition number. Standard errors are s²(JᵀJ)⁺ with s² equal to the residual sum of squares over its degrees of freedom. They describe local curvature under independent equal-variance residuals and are not a confidence statement for misspecified models. Parameters whose correlations reach 0.98, or that load on a rank-deficient direction, are flagged as weakly identified. The Feller condition is reported. Tests recover clean Heston parameters with every objective and with Levenberg–Marquardt and multi-start fits. They also check that standard errors match ordinary least squares on a linear model and that an unidentified sum of two parameters is flagged. L-BFGS-B and Nelder–Mead usually need 600 or more evaluations before they report success. Run `python -m pytest tests/test_calibration_framework.py`.

## Monte Carlo sensitivities

`sensitivities.mc_sensitivities` estimates delta, gamma and vega under GBM for calls, puts and cash-or-nothing digitals. It uses pathwise derivatives, likelihood-ratio weights or central bumps with common random numbers. Standard errors count antithetic pairs as independent observations. Pathwise gamma for vanilla payoffs and pathwise Greeks for digitals do not exist, so they are reported as unavailable with a reason. Each estimator agrees with closed form within 4.5 standard errors at 400,000 paths, and the likelihood-ratio estimator does so for digitals too. Closed-form charm, color and zomma agree with central differences to 1e-6 relative. Run `python -m pytest tests/test_sensitivities.py`.

## Parquet market snapshots

Imported chains export as long-format Parquet with symbol, source, timestamp, provenance, settings and the content ID in the schema metadata. Reading a file back revalidates every quote against the CSV import rules and rejects it if the recomputed ID differs. Parquet requires the optional `pyarrow` extra. GitHub CI pins `pyarrow==26.0.1` and runs the round-trip tests.

## Merton jump diffusion

The model uses constant risk-neutral jump intensity λ and independent normal log jumps with mean μ and standard deviation δ. The compensating drift subtracts λ times the mean proportional jump, `exp(μ + δ²/2) − 1`, to preserve the equity forward. Conditional on the jump count, the log stock is Gaussian. Calls can be summed under the stock measure, where the count has mean `λT exp(μ + δ²/2)`. Puts use the risk-neutral count with mean `λT`. In those respective forms the normalized conditional payoffs lie in [0, 1], so the omitted probability times the prepaid stock or discounted strike bounds the corresponding truncation error. The reported bound covers Poisson truncation. Floating-point rounding and FFT approximation have separate effects. [Merton’s 1976 paper](https://doi.org/10.1016/0304-405X(76)90022-2)

The series selects its lower and upper count limits using Poisson tails. A recurrence around the mode keeps weights representable when the probability of zero jumps underflows. The FFT comparison uses the log-return characteristic function directly. Grid simulation samples the Poisson count and the aggregate Gaussian log move over each interval. Its time-grid transitions are exact under the flat model. The simulated variance field records the diffusion variance and the jumps appear in the spot path.

For spot $100, one year, rate 3.5%, yield 1.2% and diffusion volatility 20%, the 16,384-point FFT was checked against the series for both option types at strikes $65, $90, $100, $125 and $165.

| Jump intensity, mean log jump, jump volatility | ATM call (USD) | ATM put (USD) | Call series window | Maximum FFT difference (USD) |
| --- | ---: | ---: | ---: | ---: |
| 0.6, −0.12, 0.25 | 11.749294 | 9.502665 | 0–12 | 9.41e−9 |
| 2, 0.25, 0.50 | 37.594894 | 35.348264 | 0–22 | 1.97e−9 |
| 5,000, −0.002, 0.001 | 11.070010 | 8.823380 | 4,495–5,502 | 8.72e−9 |

For the second model at four years, $100 strike and a deliberately loose 5% tail tolerance, tightening the series changed the call by $1.531679 and the put by $1.552110. The coarse series reported truncation bounds of $2.460305 and $2.695963. For the first model, 240,000 exact-grid paths over eight steps with seed 117 gave a one-year Monte Carlo call of $11.768545 with standard error $0.017702 using a fixed stock control variate. The series gave $11.749294.

Three Haug cases from QuantLib’s regression suite reported call prices of $20.67, $9.00 and $2.23. The same inputs in the series gave $20.667643, $9.001330 and $2.232272. Run `python -m pytest tests/test_merton.py` to reproduce the benchmark comparisons and verify parity, strike convexity, the no-jump limit, deterministic jumps and simulated moments. [QuantLib Merton fixture and parameter conversion](https://github.com/lballabio/QuantLib/blob/master/test-suite/jumpdiffusion.cpp#L90)

## Correlated GBM and basket valuation

The multi-asset model simulates exact time-grid transitions under a flat common rate and per-asset continuous yields and volatilities. It uses a Cholesky factor for positive-definite correlations and a spectral factor for singular matrices. The factorisation rejects materially negative eigenvalues and removes roundoff-sized modes. In a 70,000-path test over three independent half-year intervals, the observed pooled correlation was −0.397014 against a target of −0.400000. The tests also check each marginal forward, the covariance of the increments, and opposite and common-factor cases.

The arithmetic basket is the sum of each asset price times its fixed nonnegative quantity. The geometric control uses the same quantities normalized as geometric exponents and scales by their total. Its log has a known mean and variance, so the discounted option payoff has a closed-form Black value. An independent pilot fits the control coefficient, and the valuation stream estimates the arithmetic payoff. With antithetic sampling each pair is one independent observation. The normal 95% interval reflects valuation sampling conditional on the fitted coefficient. The pricer omits the interval for sparse payoffs or zero sampled variance. [Boyle, Broadie and Glasserman on geometric-average controls](https://business.columbia.edu/sites/default/files-efs/pubfiles/4336/monte_carlo_methods_security_pricing.pdf)

This test uses spots $95 and $110, quantities 0.45 and 0.55, volatilities 22% and 34%, yields 1% and 2.5%, strike $102, maturity 1.25 years and rate 4%. Each Monte Carlo estimate uses seed 42 with 4,096 pilot paths and 65,536 valuation paths. The independent reference conditions on the first normal factor and integrates the conditional Black payoff by adaptive quadrature. Unadjusted standard errors use the same antithetic valuations before applying the control.

| Correlation | Payoff | Quadrature (USD) | Estimate (USD) | Standard error (USD) | Unadjusted standard error (USD) |
| ---: | --- | ---: | ---: | ---: | ---: |
| −0.65 | Call | 8.870060 | 8.866991 | 0.021711 | 0.046027 |
| −0.65 | Put | 5.037900 | 5.039089 | 0.009369 | 0.020247 |
| 0.00 | Call | 11.623909 | 11.615479 | 0.014608 | 0.056728 |
| 0.00 | Put | 7.791748 | 7.792222 | 0.006225 | 0.029468 |
| 0.55 | Call | 13.422881 | 13.419508 | 0.007897 | 0.067987 |
| 0.55 | Put | 9.590721 | 9.592377 | 0.003008 | 0.033904 |

At correlation 0.55, a one-million-path valuation gave $13.423081 for the call with a standard error of $0.002043 and conditional interval [$13.419076, $13.427085]. Its unadjusted standard error was $0.017421. The local Windows median was 33.75 ms over five timed runs after one warm-up, with OpenBLAS limited to one thread. The valuation streams batches independently of the total path count. The numerical checks are executable with `python -m pytest tests/test_basket.py`.

## Randomized Sobol pricing

The engine uses independent linear-matrix scrambles with digital shifts. Each scramble draws a contiguous Sobol prefix with a power-of-two length. The Gaussian transform evaluates 52-bit cell midpoints, which keeps the inverse CDF away from 0 and 1. The pricer uses the scramble means as the observations for its standard error and Student t interval. A simulation with too few nonzero scramble means or zero dispersion reports no interval. The reference tests compare the batched engine with single-call Sobol prefixes, and recompute the standard error and interval directly from the saved replicate means. [SciPy Sobol algorithm](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.Sobol.html) · [L’Ecuyer, Nakayama, Owen and Tuffin on RQMC intervals](https://www.informs-sim.org/wsc23papers/037.pdf)

European payoffs use exact terminal GBM. Arithmetic baskets order the Gaussian factors by decreasing variance of the active log assets. Arithmetic Asian pricing supports future fixings on irregular dates and settles at the last fixing. Its default Brownian bridge draws the terminal shock first and then fills the dates recursively in order of available conditional variance. A deterministic covariance check verifies the bridge against `Cov(W_s, W_t) = min(s, t)`. The alternative uses chronological increments.

The table compares 32 independent runs using seeds 100–131. Each Sobol run uses 16 scrambles with 4,096 points each. Each antithetic run uses the same 65,536 payoff evaluations without a control variate. The European call has $100 spot and strike, rate 5%, yield 1%, volatility 20% and maturity one year. The Asian call uses those same inputs and averages fixings at 0.27 and 1 year. The basket is the correlation 0.55 call from the preceding study.

| Contract | Reference (USD) | Sobol RMSE (USD) | Antithetic RMSE (USD) | Mean Sobol standard error (USD) | Nominal 95% interval coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| European call | 9.826298 | 0.000581 | 0.041335 | 0.000663 | 31/32 |
| Basket call | 13.422881 | 0.001918 | 0.060035 | 0.001655 | 31/32 |
| Two-fixing Asian call | 6.505951 | 0.000387 | 0.030382 | 0.000371 | 29/32 |

European pricing uses a closed-form reference. The basket and Asian references use separate adaptive conditional quadrature. At 1,024 points per scramble, coverage was 30/32 for each case and Sobol RMSE was $0.002889, $0.007764 and $0.001703 respectively. These coverage counts describe the tested contracts and seeds. The interval is an approximation, especially for rare payoffs or skewed scramble-level estimates.

For the same one-year strike and market inputs with 16 evenly spaced Asian fixings, the 32-seed experiment at 1,024 points per scramble gave an across-run standard deviation of $0.008915 with chronological increments and $0.003225 with the bridge. The corresponding mean reported standard errors were $0.007899 and $0.002576. Run `python -m pytest tests/test_rqmc.py` to repeat the pricing, interval and covariance checks.

## Barrier monitoring

The barrier library prices zero-rebate European knock-ins and knock-outs with an upper or lower barrier under flat GBM. Touching the barrier counts as a hit. Both monitoring conventions check at inception and include maturity. Discrete monitoring checks only on the supplied future dates and uses exact GBM transitions. The continuous Monte Carlo estimator draws a terminal spot and weights its payoff by the conditional crossing or survival probability. For two endpoints on the safe side with log-distances `d₀` and `dₜ`, the hit probability is `exp(−2d₀dₜ/(σ²T))`. A terminal spot outside the safe region has certainly hit. This conditional expectation avoids time-grid monitoring error and uses the same sample for the knock-in and knock-out legs.

The continuous reference uses the reflected Gaussian density. It integrates the original and reflected laws over the terminal payoff region. It prices the smaller leg directly to preserve precision and uses in–out parity for the larger leg. Near barrier contact, where the reflected terms nearly cancel, it integrates the positive killed density instead. [Broadie, Glasserman and Kou on monitoring conventions](https://www.columbia.edu/~mnb2/broadie/Assets/bgk_mf.pdf)

The following down-and-out call uses the inputs from Table 2.1 of that paper. The spot and strike are $100, with a $97 barrier, 0.2 years to expiry, a 10% rate, zero dividend yield and 30% volatility. The formula gives $3.059563, versus the published $3.060. Continuous bridge Monte Carlo gives $3.061630 with a standard error of $0.006154. Each discrete run below uses 600,000 paths in antithetic pairs and seed 42. The differences are measured relative to the continuous formula.

| Future monitoring dates | Knock-out estimate (USD) | Standard error (USD) | Difference from continuous (USD) |
| ---: | ---: | ---: | ---: |
| 1 | 6.345213 | 0.008504 | 3.285649 |
| 5 | 5.173657 | 0.009545 | 2.114094 |
| 25 | 4.095001 | 0.009640 | 1.035437 |
| 50 | 3.818052 | 0.009572 | 0.758489 |
| 100 | 3.615135 | 0.009511 | 0.555571 |
| 250 | 3.426162 | 0.009422 | 0.366599 |

The published 50-date value is $3.834. Its difference from the 600,000-path estimate is about 1.67 standard errors. The 50-date monitoring gap exceeds the Monte Carlo error by a wide margin. It measures the change in contract value when crossings between dates are allowed to pass undetected.

Independent two-dimensional Gaussian quadrature checked irregular monitoring at 0.32 and 1 year for up and down contracts and both payoff types. The largest discrepancy was $0.01752 with a standard error of $0.03151 for that case. Run `python -m pytest tests/test_barrier.py` to reproduce the pricing, monitoring and edge-case checks.

## Lookback extrema and monitoring

The lookback library supports European fixed and floating strikes with or without a prior relevant extremum. Fixed calls use the running maximum and fixed puts use the running minimum. Floating calls pay terminal spot less the running minimum. Floating puts pay the running maximum less terminal spot. All contracts include inception and maturity in their monitored period.

The continuous simulation conditions on the terminal log price and draws the required maximum or minimum from its exact Brownian bridge distribution. The independent price calculation integrates the reflected diffusion's extremum tail. For floating strikes it reverses returns under the stock numeraire so the nonnegative payoff ratio can be integrated directly. This also avoids subtracting two large prices when the floating payoff is small. The tests check the inverse bridge law, a half-normal maximum when log drift is zero, and the near-deterministic limit under nonzero carry. [Glasserman on exact conditional extrema](https://ai.stanford.edu/~bangpeng/download/book/Monte_Carlo_Methods_in_Financial_Engineering__--_by_Paul_Glasserman.pdf#page=383)

The floating call with spot $120, prior minimum $100, 0.5 years to maturity, 10% rate, 6% dividend yield and 30% volatility prices at $25.353355 against the published $25.3533. The fixed call and put fixtures also agree within $0.0001 of their published prices. [QuantLib lookback fixtures from Haug and Broadie, Glasserman and Kou](https://github.com/lballabio/QuantLib/blob/master/test-suite/lookbackoptions.cpp#L100)

For the published floating put with spot $100, prior maximum $110, 0.5 years to maturity, 10% rate, zero dividend yield and 30% volatility, continuous tail integration yields $16.846773. Continuous bridge simulation with 600,000 antithetic paths and seed 42 gives $16.842273 with a standard error of $0.008024. The discrete runs use the same path count and seed at equally spaced future dates. [Broadie, Glasserman and Kou, Table 4](https://www.columbia.edu/~sk75/f%26sBGK.pdf)

| Future monitoring dates | Published discrete price (USD) | Discrete estimate (USD) | Standard error (USD) | Continuous minus discrete estimate (USD) |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 13.29955 | 13.301544 | 0.008424 | 3.545229 |
| 10 | 14.12285 | 14.119812 | 0.008553 | 2.726961 |
| 20 | 14.80601 | 14.797486 | 0.008606 | 2.049287 |
| 40 | 15.34459 | 15.323841 | 0.008680 | 1.522932 |
| 80 | 15.75452 | 15.726759 | 0.008689 | 1.120014 |
| 160 | 16.05908 | 16.041759 | 0.008724 | 0.805014 |

The 40-date estimate missed the lattice reference by $0.020749, about 2.4 standard errors. The largest discrepancy in the irregular two-date comparisons was $0.009034, with a standard error of $0.014453 in that case. Those comparisons use independent nested Gaussian quadrature over the two terminal increments. Run `python -m pytest tests/test_lookback.py` to reproduce the main checks.

## SABR lognormal smile and calibration

The Python engine implements the Hagan lognormal approximation for positive forwards and strikes. It evaluates the at-the-money limit and uses cancellation-resistant expressions for the (z/x(z)) ratio. A zero-expiry call returns the formula's limiting implied volatility. Evaluation raises an error if the approximation produces a nonpositive or nonfinite volatility. [Hagan et al., Managing Smile Risk, equation 2.17a](https://derivativesacademy.com/storage/uploads/files/modules/resources/1702213496_hagan_kumar_lesniewski_woodward_managing_smile_risk.pdf#page=9)

On seven strikes from the QuantLib 1.38 SABR interpolation fixture, the largest absolute difference was `1.31e-13` in decimal volatility. The fit to those reference quotes recovered alpha `0.3`, nu `0.02` and rho `0.01` with beta fixed at `0.6`. The fit RMSE was `4.32e-14`. Tests also compare both wings with a 60-digit evaluation near unit correlation and check the exact lognormal constant-volatility limit. These comparisons validate the implementation of the same approximation. [QuantLib reference fixture](https://codebrowser.dev/quantlib/quantlib/test-suite/interpolations.cpp.html#1225)

The fit minimizes squared implied-volatility errors for one expiry and accepts strictly positive relative weights. Three deterministic starts use bounded trust-region least squares in forward-normalized alpha, nu and rho. The bounds are `[1e-6, 5]` for alpha divided by forward to the power `1 - beta`, `[0, 5]` for nu and `[-0.999, 0.999]` for rho. A separate fit at zero nu detects the boundary where rho is unidentified. The returned diagnostics include unweighted and weighted RMSE, signed residuals, the largest absolute residual, active bounds, numerical Jacobian rank and condition. The rank threshold is `1e-7` relative to the largest singular value. The success flag requires numerical convergence, full rank and finite positive fitted volatilities at the supplied strikes.

A synthetic self-recovery sweep across two forward scales, three fixed betas, two maturities and two correlation signs gave a maximum absolute quote error of `1.67e-16`. The Hagan formula remains an asymptotic approximation. This fit covers a single smile, so calendar-spread checks require comparing multiple expiries. Wing extrapolation and static arbitrage require separate checks.

## SSVI surface construction and static arbitrage

The Python surface takes log-forward moneyness `k = log(K/F)` and maturities in years. It uses Gatheral–Jacquier SSVI with constant rho and the modified power law `phi(theta) = eta / sqrt(theta * (1 + theta))`. Each supplied ATM volatility anchors `theta = maturity * ATM volatility^2`. Piecewise-linear interpolation from the zero-maturity origin keeps theta nondecreasing. The API accepts expiries through the last anchor and rejects requests beyond that horizon. [Gatheral and Jacquier, Corollary 4.1 and equation (4.5)](https://arxiv.org/pdf/1204.0646#page=17)

The constructor and calibration enforce `|rho| < 1` and `0 <= eta <= 2 / sqrt(1 + |rho|)`. For positive theta, the ratio of the derivative of `theta * phi(theta)` to `phi(theta)` is `1 / (2 * (1 + theta))`, so a nondecreasing theta gives the calendar condition. The first butterfly expression is bounded above by `eta * (1 + |rho|) < 4`. The second is `eta^2 * (1 + |rho|) / (1 + theta) <= 4`. These sufficient conditions cover all strikes between the supported expiries, including interpolated maturities. Zero eta reduces to Black slices with nondecreasing total variance.

Calibration fits eta and rho to decimal Black implied-volatility errors at fixed ATM anchors. The initial bounded solve permits both signs of rho and has a smooth objective at zero. If the solve fails or its result exceeds the butterfly bound, the fitted candidates come from bounded solves on both sides of zero that enforce the constraint. Calibration bounds `|rho|` at 0.9999 for numerical conditioning. Decreasing ATM total variance raises an error because the fixed anchors themselves would violate the calendar condition. The residual matrix shows the quote-level cost of enforcing the shape constraint.

The separate grid checker compares maturity rows at equal log-forward moneyness and measures strike slopes on normalized Black calls. It reports calendar crossings, increasing calls, negative discrete butterflies, vertical spread slopes below −1 and call price bound violations. Zero observed violations certifies only the points checked. The continuous guarantee for a constructed SSVI surface comes from its parameter and interpolation constraints.

Validation compared the formula with raw SVI at quoted and interpolated expiries and with a 60-digit evaluation in the thin wing near unit correlation. It recovered synthetic smiles at negative, zero and positive rho. Black-price grids of 1,001 strikes by 71 expiries showed zero sampled violations at the enforced eta boundary for rho −0.95, 0 and 0.95. On an intentionally distorted quote grid with butterfly violations, the fitted surface reached the eta bound, left nonzero pricing residuals in implied-volatility units, and passed the grid checks.

## Paired delta hedging under jump diffusion

The research engine sells one European option at its Merton premium. It compares holding cash, rebalancing the stock against Merton delta and rebalancing against Black–Scholes delta with constant volatility. The Black–Scholes volatility matches the initial premium for the same contract. The two hedge strategies and every frequency use observations from a single grid of exact risk-neutral Merton paths. Frequencies divide the finest grid, so comparisons share the same realized shocks and option payoff. [Merton, Option Pricing When Underlying Stock Returns Are Discontinuous](https://doi.org/10.1016/0304-405X(76)90022-2)

The Merton spot delta differentiates the conditioned European payoff and uses the existing stock-measure Poisson window. The omitted probability times the dividend discount factor bounds its absolute truncation error. The account compounds cash at the funding rate, reinvests continuous dividends between hedge dates and charges proportional costs on active stock trades, including inception and expiry liquidation. It settles the European liability at expiry and reports empirical loss VaR and ES, residual P&L, funded fees and before-fee RMS error. The first path includes synchronized holdings, cash, fees, market liability and residual P&L. Paired means and approximate 95% Monte Carlo intervals use the pathwise differences in net P&L and squared net P&L, with orientation Black–Scholes minus Merton.

Validation compared call and put deltas against fourth-order finite differences of the option price and verified the no-jump limit. An exact deterministic example with nonzero funding and dividend rates checked self-financing, expiry settlement, and funded fees. A separate stochastic zero-jump check reproduced both hedges path by path and verified that refining the rebalancing grid reduced RMS error.

The seeded jump case uses a one-year call with spot and strike $100, rate 3.5%, yield 1.2%, diffusion volatility 20%, jump intensity 0.8 per year, log jump mean −0.22, log jump volatility 0.28, 16,384 paths, seed 42 and costs of 5 bp. The common premium is $14.1083, equivalent to 33.3967% Black–Scholes volatility. At 12, 48 and 192 rebalances, matched-model RMS errors were $9.1686, $8.9975 and $8.9382. The corresponding Black–Scholes RMS errors were $8.3979, $8.2216 and $8.1663. The paired squared-error difference at 192 rebalances was −13.2022 USD², with a 95% interval from −13.9330 to −12.4713 USD². The unhedged RMS error was $21.6899. Model-consistent price delta can leave substantial residual jump risk and need not minimize stock-only hedging error. The ranking is specific to the simulated contract, path distribution and hedging rules. [Merton on discontinuous hedging risk](https://pages.stern.nyu.edu/~dbackus/Disasters/Merton%20jumps%20JFE%2076.pdf#page=8)

## Option hedges with moving quote volatility

The experiment simulates common spot and variance paths using Heston QE-M. At each hedge date, synthetic option quotes are Black–Scholes prices using the current simulated volatility, floored at 0.01% to keep Greek calculations defined. These marks define the experiment's common quote convention. They are distinct from valuations obtained by conditioning the Heston pricing formula on the simulated variance. The study sells one European liability and compares holding cash, a stock delta hedge, and three stock-and-option strategies.

Delta–gamma neutralizes gamma with the nearer hedge option. Delta–vega uses the same option to neutralize quote vega. The combined hedge uses two later-dated options with distinct expiries. The Black–Scholes relation `vega = spot^2 * volatility * remaining_maturity * gamma` reduces the joint solve to two equations in the option gamma exposures. The remaining delta is offset with stock. The option unit cap applies independently to each instrument. The result counts path-rebalances where a cap or a vanishing hedge Greek prevented the full allocation and reports residual sensitivities after the actual trades. [Black–Scholes Greeks derivation](https://metaphor.ethz.ch/x/2021/hs/401-3913-01L/auth/lethz/notes/mff_script/lecture_notes.pdf#page=139)

The cash account finances stock and option trades, reinvests continuous dividends in stock holdings, and charges stock and option half-spreads plus slippage on absolute traded notional. At liability expiry all hedging positions are liquidated at their synthetic mid less execution costs, and the liability payoff is settled. The study separates nominal spread and slippage charges, their funded total, and gross and net hedging errors.

An independent calculation solved the starting hedge ratios using a matrix of scalar Black–Scholes Greeks. A separate reconciliation rebuilt cash, fees, mark-to-market P&L and final settlement from trace values. In a seeded one-year at-the-money call study with 48 hedge intervals, 8,192 paths, a 1 bp stock half-spread, a 15 bp option half-spread and 2 bp slippage, net RMS error was $2.3989 for stock delta, $2.1430 for delta–gamma, $0.9533 for delta–vega and $1.0195 for the combined hedge. The combined hedge reported $0.5140 of 97.5% expected shortfall and encountered the option limits on 32 path-rebalances. Results describe the specified quote convention and simulation.

## Walk-forward portfolio VaR backtesting

At each forecast date the experiment establishes the same single-underlying option book and maturity profile at the observed spot. Options age by one business day over the holding period. Loss is the starting mark minus the one-day-ahead mark. The quote volatility, rate and dividend yield are fixed over each horizon. This convention creates a comparable rolling study rather than carrying option ages down to expiry across the entire test period.

The historical forecast fully revalues the portfolio on the preceding window of log returns. The parametric forecasts use zero-mean daily log returns and EWMA variance. The first EWMA variance is the mean squared return during the training window. Every subsequent update incorporates the realized return only after its forecast has been scored. The delta-normal method uses the aged option delta on a linear spot-return approximation and incorporates the deterministic effect of one day of aging. Delta–gamma includes the aged Greeks and the exact spot displacement on the same Gaussian draws used by full Monte Carlo revaluation. [RiskMetrics Technical Document, EWMA](https://www.msci.com/documents/10199/5915b101-4206-4ba0-aee2-3449d5c7e95a#page=106)

The backtest applies the existing empirical quantile and integrated-quantile ES convention. A loss strictly above the forecast VaR is an exception. Kupiec unconditional coverage, Christoffersen independence and conditional coverage use the exception sequence. When transition counts do not identify the independence test, its statistic and the conditional statistic are unavailable.

Tests compared the first forecast with independent scalar revaluations, checked the Taylor approximations with bumped prices, and altered future returns to prove they cannot change earlier forecasts. A zero-return series reproduced option time decay without creating numerical exceptions. The fixed synthetic lab tape `SYN-EQ-BT-01` has one labeled high-volatility block. With the default portfolio, 126 training returns, 252 test dates and 97.5% confidence, historical simulation recorded 9 exceptions and the other three methods each recorded 8, against an expectation of 6.3. Counts describe this synthetic tape.

## Combined market stress matrix

The single-underlying, USD option portfolio is held at its current maturities while spot changes by the specified relative percentage, volatility changes by absolute volatility points and the flat rate changes by basis points. Each scenario revalues the entire book and reports before and after NPV, full P&L and a local delta–gamma–vega–rho estimate.

The factor contribution calculation evaluates the eight subsets of the three shocks. It averages each factor's incremental revaluation over the six orders in which shocks can be applied. This allocates interactions without selecting a preferred bump order and reconciles to full P&L for each instrument and the book. A zero-sized bump contributes zero. Tests independently reconstructed the six paths through the shock combinations, checked reconciliation and verified the single-factor and zero-volatility limits.

In the browser acceptance portfolio, the hypothetical Equity selloff moved spot −12%, quote volatility +8 points and the flat rate −75 bp. Full revaluation gave −$79.2337 compared with −$74.7493 from the sensitivity estimate. The screenshots and presets use synthetic inputs.

## Correlated multi-asset portfolio risk

The multi-asset book uses three synthetic USD underlyings in the workstation. The Python API accepts asset and quote inputs, an ordered return matrix and positions identified by underlying. It estimates daily sample covariance or finite-window zero-mean EWMA covariance. Optional diagonal shrinkage preserves each marginal variance and scales cross-covariances toward zero. Gaussian physical log returns use that covariance scaled to the selected business-day horizon. Options are repriced at horizon spot and remaining maturity using separate fixed quote volatilities. The current engine reports a common USD book without currency conversion.

Portfolio ES uses the empirical tail mass, including fractional weight on the VaR boundary. If multiple paths tie at VaR, the residual tail weight is shared equally among them. Component ES by option and underlying therefore adds to total ES. Incremental ES is the difference between total ES and the ES obtained after removing the position or underlying on the same shocks. Gross NPV concentration uses absolute position values, so offsetting marks do not cancel the denominator. The result also shows the covariance rank, correlation estimates and delta-normal VaR. Correlations involving a zero-variance asset are unavailable. [Acerbi and Tasche on expected shortfall](https://faculty.washington.edu/ezivot/econ589/acertasc.pdf)

Tests independently verified sample and EWMA covariance, symmetric treatment of tied losses, allocation reconciliation, leave-one-underlying-out revaluation and singular-correlation limits. The Edge browser scenario with 8,192 paths, 504 synthetic daily observations and 25% diagonal shrinkage returned $20.95 VaR and $25.06 ES at the 97.5% one-day horizon.

## Advanced extensions: rates, FX and credit

These modules follow primary acceptance and are research implementations. The original `rates`, `fx` and `credit` modules work in year fractions. The dated conventions, multi-curve, smile and exposure modules described after them remove most of those simplifications. IMM dates, CDS standard schedules, settlement lags and collateral are still not modelled. The library is not a trade-booking system.

**Rates.** `deriv_workstation.rates` bootstraps a single curve from deposits and par swaps. It interpolates log discount factors linearly and extrapolates the last forward flat. Every quote reprices within 1e-12. Bond yields round-trip to 1e-12, including negative yields. Modified duration and convexity agree with central differences. Key-rate DV01 rebootstraps after each one-basis-point quote bump. A par swap carries risk only in its own maturity bucket. Caps and floors are strips of caplets on simply compounded forwards. The model is Black-76, or Bachelier for negative rates, and cap minus floor equals the swaplet strip to 1e-14. Black and Bachelier prices agree with QuantLib's `blackFormula` and `bachelierBlackFormula` to 1e-14. There is no convexity adjustment or volatility cube in this module. Multi-curve construction is in `deriv_workstation.multicurve` below.

**FX.** `deriv_workstation.fx` prices Garman–Kohlhagen options in domestic currency per unit of foreign notional. It provides spot, forward and both premium-adjusted deltas, strike from delta, and the forward or delta-neutral ATM strike. Premium-adjusted call deltas are not monotone in strike. The strike above the delta maximum is returned, and unattainable deltas raise an error. All four conventions agree with QuantLib's `BlackDeltaCalculator` to 1e-12 in delta and 1e-9 relative in strike. Smile construction is in `deriv_workstation.fx_smile` below.

**Credit.** `deriv_workstation.credit` uses piecewise-constant hazards, fixed recovery and default independent of rates. Under these assumptions the protection leg and the premium accrued on default are integrated exactly on each segment. They agree with adaptive quadrature to 1e-11. With zero rates the par spread equals λ(1 − R) to 1e-12. With rate r and accrual period τ it equals λ(1 − R)/(1 − rτ/2) to 2e-5, which is the effect of paying premium at period end. Spread quotes bootstrap and reprice to 1e-13. Unilateral CVA integrates a supplied expected-exposure profile, assumes no wrong-way risk, and matches the constant-exposure closed form to 1e-12. Simulated exposure and wrong-way risk are in `deriv_workstation.exposure` below. Collateral and netting sets are not included.

**Calendars and day counts.** `deriv_workstation.conventions` provides US settlement, TARGET, weekend-only and joint calendars for 1990 to 2099. It supports following, modified following, preceding and modified preceding adjustment; ACT/360, ACT/365F, 30/360 bond basis, 30E/360 and ACT/ACT ISDA; and backward schedules with month-end rolling. The checks against QuantLib 1.44:
- Every day from 1990 to 2099 has the same business-day status for each calendar.
- Day counts and adjustment agree on 5,000 random date pairs per check.
- 60,000 random schedules agree, across five conventions and three calendars, with and without month-end rolling.

Matching QuantLib exposed two schedule rules. The month-end rule uses the calendar's last business day for modified conventions. An effective date that adjusts onto the first generated date is replaced by that date.

**Multi-curve.** `deriv_workstation.multicurve` bootstraps a dated OIS discount curve from annual ACT/360 overnight-indexed swaps, with month-end rolling for month-end starts. A separate 3-month projection curve comes from a fixing deposit, FRAs and semiannual 30/360 swaps. The swaps' floating coupons are forecast on the projection curve and discounted on OIS. Settlement lag is zero and coupons accrue over their own periods. On 30 random reference dates across two calendars, both curves match QuantLib's `PiecewiseLogLinearDiscount` built from the same helpers within 2e-12 in discount factor. Building them first exposed a bug of ours, which is now fixed: schedules had been generated from the already-adjusted maturity, creating one-day front stubs.

**FX smile.** `deriv_workstation.fx_smile` builds a smile from the ATM delta-neutral straddle, the 25-delta risk reversal and the butterfly, under any of the four delta conventions. It accepts smile or broker strangles; a broker strangle is converted by requiring the smile to reprice it. Between and beyond the pillars it uses the Castagna–Mercurio vanna–volga price. The smile reproduces the three pillar volatilities within 1e-12, is flat for zero risk reversal and butterfly, and preserves put–call parity. It stays within 1.5e-3 in volatility of the closed-form first-order approximation between the pillars. With a negative butterfly, far-wing vanna–volga prices can fall below zero; those strikes raise an error instead of returning a volatility.

**Exposure and wrong-way risk.** `deriv_workstation.exposure` simulates Hull–White one-factor short rates fitted to the initial curve, drawing the state and its time integral exactly as a joint Gaussian. Bank-account discounting therefore has no grid bias. It also simulates FX forwards under GBM. Profiles report EE with standard errors, discounted EE, ENE, PFE, EPE and one-year effective EPE. The checks:
- Hull–White bond prices are martingales.
- The discounted EE of a payer swap at each reset equals the Jamshidian swaption price within 4.5 standard errors, and Jamshidian agrees with T-forward-measure quadrature to 1e-8.
- The FX forward's discounted EE matches its closed form.

Wrong-way CVA links default to the exposure driver's terminal value through a one-factor Gaussian copula. At zero correlation it equals the independent CVA with no bias across seeds, and it rises with correlation. The copula is a modelling choice, not a calibrated dependence. Collateral, netting and the margin period of risk are excluded.

**Native kernels.** The C++ engine adds Heston QE-M Monte Carlo and a discretely monitored arithmetic Asian with an exact geometric-Asian control variate. Both use independently seeded blocks, so results are bitwise identical for any worker count. CTest and the Python tests compare Heston with its Fourier price and the zero-vol-of-vol limit with Black–Scholes. They also check that a one-fixing geometric Asian equals the European price, and compare the Asian kernel with randomized Sobol. Windows Application Control blocks the native extension on the development host, so CI on Linux runs these tests.

**Real Treasury data.** `research/treasury_study.py` uses real, public 2025 data stored with provenance and checksums in `research/data`. The data is 249 daily US Treasury par yield curves, together with the Federal Reserve's Gürkaynak–Sack–Wright fitted curves for the same days; the Fed's file is a staff research product, not an official release.

| Check | Result |
| --- | --- |
| Svensson formula from the Fed's parameters against its published zero yields | Agree to their rounding, at most 0.00005 percentage points |
| Our semiannual par formula from those zeros against the Fed's published par yields | Agree to the same rounding on every day and maturity from 1 to 30 years |
| Treasury bootstrap repricing | Every curve reprices its quotes within 1.2e-16 |
| Our bootstrapped zeros against the Fed's fitted zeros | Median absolute difference 0.6–9.4 bp by maturity, maximum 20 bp at 30 years |

The two sources differ by design. Treasury interpolates on-the-run securities with a monotone convex spline; the Fed fits a smooth Svensson curve to off-the-run coupon securities. Their own par yields already differ by 1.1–5.1 bp in median, and our zero differences track that gap. These checks cover the rates code only. The option models have not been validated against market quotes.

**API.** `POST /api/rates/curve` bootstraps a curve from deposit and swap quotes. It returns nodes, zero and forward grids and repricing errors, and can also value a bond, a swap and a cap with key-rate DV01. `POST /api/fx/options` returns the Garman–Kohlhagen price, all four deltas, 25- and 10-delta strikes for each convention and the ATM strikes. A premium-adjusted delta that cannot be reached is reported as unavailable with a reason. `POST /api/credit/cds` bootstraps hazards from spread quotes and returns survival and CDS legs. Given an expected-exposure profile, it also returns unilateral CVA. Invalid inputs return 422. Every response states its limitations, and `/api/models` lists the three endpoints under `extensions`.

`POST /api/rates/schedule`, `/api/rates/multicurve`, `/api/fx/smile` and `/api/credit/exposure` expose the dated modules with bounded inputs, and every response states its limitations.

Run `python -m pytest tests/test_rates.py tests/test_fx.py tests/test_credit.py tests/test_conventions.py tests/test_multicurve.py tests/test_fx_smile.py tests/test_exposure.py tests/test_native_kernels.py tests/test_extensions_api.py tests/test_extensions_api_v2.py tests/test_treasury_real_data.py`. The QuantLib comparisons run in CI, where QuantLib is required. They have also passed on the Windows development host since QuantLib's DLL began to load there.


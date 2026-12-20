# Engineering log
## Audit
Fresh working tree, unborn master branch, no remotes. Windows x64, Intel i7-10750H, 12 logical processors, 17,010,061,312 bytes RAM. Visual Studio 2022 and Python 3.13 available. Authenticated GitHub connector account Ricoo05. GitHub CLI lacks a session.
## Execution plan and gates
1. Native analytical pricing, simulation and independent numerical checks. Compare to independent QuantLib values, parity, boundary and moment tests.
2. Native Monte Carlo and PDE, measure errors and sampling uncertainty.
3. Heston inversion and bounded calibration, compare characteristic-function prices to an independent engine.
4. Portfolio full revaluation, tail risk, stress and a self-financing hedge. Check cash flows and loss conventions.
5. Bind native models to Python, expose validated local APIs and persist experiment inputs, results and provenance.
6. Implement a dense React workstation with a model inspector, linked numerical views, saved layouts and explicit synthetic snapshots.
7. Exercise real browser workflows, benchmark local workloads, generate research documentation, and audit release readiness.
8. Publish to the verified account once acceptance gates pass and inspect actual CI.
## Scope tracking
The mandatory core in section 53 takes priority. Secondary models, advanced institutional extensions and unverified deliverables remain open until evidence is recorded.

## 2026-12-05 local checkpoint

- The workspace is a React and Plotly application backed by real FastAPI computations. Pricing, stochastic paths, a three-dimensional volatility surface, calibration, portfolio risk, stress, hedging, saved experiments, benchmarks and model documentation are available from the navigation rail.
- Edge passed the 14 primary workflow checks and the five viewport checks. Screenshots are in `docs/screenshots`.
- The native library and binding compiled. Windows Application Control blocked native execution and live QuantLib imports. The portable backend passed 34 tests with 21 skipped and 93% Python statement coverage. See [validation](validation.md).
- Publication will use a distinct destination once the acceptance gates pass. The existing `Ricoo05/finos-core` repository is a separate settlement platform. No remote was configured for this workspace.
- Remaining work includes native Linux validation, security checks, sanitizer results, expanded stochastic and numerical methods, model and risk coverage beyond the single-underlying research book, advanced workstation interactions, notebooks, the full research report, and GitHub publication with verified CI.

## Numerical review, version 0.1.1

- Corrected false convergence in safeguarded Newton inversion for very small option premiums. Corrected loss of at-the-money time value at tiny volatility and a native scale check that rejected representable prices.
- Added an independent Heston reference using a numerical Riccati ODE and Fourier cosine payoff expansion. Twelve comparison prices and a three-quote calibration holdout passed. The application starts calibration from a displaced initial guess and reports Jacobian rank and integration refinement error. Synthetic holdout recovery tests implementation consistency under the same model assumptions. Fit quality on observed option chains remains unmeasured.
- Surface diagnostics now require sorted quote axes and mark the calendar check unavailable when the slices lack common forward moneyness. The portfolio engine still assumes one reporting currency, one equity factor and a fixed implied volatility for horizon revaluation.
- The portable suite passed 46 cases, skipped 21 QuantLib cases, and measured 93% core Python statement coverage. The native artifacts rebuilt. Windows Application Control again blocked the locally compiled executable and extension. This machine has no installed WSL distribution or available Docker runtime. A compatible runner must still execute CTest, the native Python suite with QuantLib required, sanitizer jobs and native performance benchmarks.

## Research delivery

- Added and executed ten notebooks using the portable engine and fresh kernels. The native comparison notebook measured its NumPy baseline and reports native timings as pending when the C++ module is unavailable.
- Generated convergence plots and a rolling synthetic VaR backtest. The backtest recorded 21 exceptions across 750 forecasts at 97.5% confidence. All forecasts use only prior shocks.
- Compiled and inspected the four-page report. The Markdown source, compiled PDF and figures are under `research/reports`.

## Linux native checkpoint

Validated commit `c13e339` with 67 passing Python tests, including live QuantLib, and one passing CTest in both Release and ASan/UBSan builds. The Linux evidence and timings are in [validation](validation.md#linux-native-validation). Next release tasks include the dependency and license review, publication hygiene, and GitHub CI. Broader model and portfolio coverage remains open.

## Release audit and risk backtesting

- Added unconditional coverage, first-order independence and joint coverage to the rolling VaR notebook. The clustered-exception fixture rejects independence despite achieving the nominal exception rate.
- Passed 48 portable Python tests with 21 QuantLib skips and 93% core Python statement coverage. All ten notebooks ran in fresh kernels. The Windows portable build passed the 14 browser workflows and five viewport checks.
- Updated Vite from 7.3.6 to 7.3.8 after npm reported five advisories under the Vite dependency. The second npm scan and the audit of pinned installed Python distributions reported zero known vulnerabilities. Added the npm check to the existing CI workflow and documented dependency licenses.
- Scanned tracked history for common credential signatures and sensitive filenames. GitHub CLI still lacks an authenticated session for pushing the reviewed commits. A public repository and its CI remain pending.

## Workbench reference layout

The default workspace follows the supplied Derivatives Research Workstation concept with normalized stochastic paths, the volatility surface and Monte Carlo convergence next to the model inspector. The primary spot index starts at 100. Secondary valuation and distribution panels open on demand. The inspector displays the actual discretization used by the selected simulation.

## Python release artifacts

The source archive now carries the public C++ headers needed when a consumer compiles the extension. An isolated Python 3.13 build produced a source archive and compiled its Windows wheel from that archive. Testing the installed wheel with the portable engine passed 48 cases with 21 QuantLib skips. Windows Application Control blocked the native DLL at import time. The Linux CPython 3.13 dependency resolver accepted the workstation constraints. The changed GitHub workflow builds a wheel from the archive and installs it before the native suite. That workflow awaits a GitHub run.

## Container deployment

Added a multi-stage image that compiles the native wheel and frontend, includes frontend license notices, and runs the workstation with an unprivileged user. Compose publishes the workstation on loopback and preserves the experiment database in a named volume. The HTTP smoke test passed against the portable Windows server before and after a restart using the same database. The Compose and workflow YAML parsed successfully. The native image build and volume recreation check await GitHub Actions because Docker is unavailable on the workstation.

## Same-host benchmark harness

The native benchmark now schedules C++ with one and four workers alongside NumPy on the same host. Outputs identify the numerical engine per workload and preserve all five timed samples, Monte Carlo errors and calibration diagnostics. The portable run completed all 11 workloads, repeated invocations kept independent result lists, and the benchmark view rendered the archived data on a narrow screen. The updated three-way comparison still needs a native Linux execution.

## American option PDE

The Python pricing library now supports continuous American exercise under flat Black–Scholes–Merton inputs. Ten new tests cover grid refinement against a binomial tree, an external fixed-point exercise premium, an analytical European limit, immediate exercise, deterministic exercise, policy coupling and mesh rejection. The full portable suite passed 58 tests with 21 live QuantLib skips and 94% Python core statement coverage. [Convergence table and reference inputs](validation.md#american-exercise)

The pricing laboratory now runs American puts and calls through FastAPI and shows the 400- and 800-interval PDE prices alongside the analytical European reference and immediate exercise value. Experiments saved before the exercise-style field replay as European. The Windows portable suite passed 60 tests with 21 live QuantLib skips. Edge verified American pricing, save, reload, JSON export, and layout at five viewport sizes. [American pricing screenshot](screenshots/pricing-american.png)

## Longstaff–Schwartz Monte Carlo

The Python library now trains an exercise policy and values it on independent GBM paths. Regression uses the European continuation value as a baseline, with a European payoff control variate on holdout paths. The estimate for the published one-year put was $4.475893 against $4.478. A one-million-path holdout for the $100 put quantified the remaining gap versus a tree on the same exercise dates. [Method and measured results](validation.md#longstaffschwartz-exercise-policy)

The pricing API and workstation now offer this comparison as an opt-in. A live Edge run checked the 40-interval estimate of $6.0785 beside the continuous PDE estimate of $6.0881, including replay and JSON export. The American pricing layout passed at five viewport sizes. Older PDE-only and European experiments retained their results on replay. The portable suite passed 78 tests with 21 live QuantLib skips. [Browser screenshot](screenshots/pricing-american.png)

## Heston quadratic-exponential discretization

Added QE-M to the Python path API and a terminal-only entry point for large comparisons. Tests check both variance branches, CIR moments, the stock martingale, independent option prices and invalid martingale corrections. In the high-vol-of-vol one-year stress case, the 16-step QE-M call was $5.880101 versus the $5.883300 transform reference. A seeded comparison with the preceding commit reproduced the legacy GBM and full-truncation path arrays bit for bit. [Stress grid and numerical validation](validation.md#heston-quadratic-exponential-simulation)

The workbench now lets users select QE-M or full-truncation Euler. The chart and exported result identify the scheme that produced the paths. The API test confirmed that legacy Heston experiments replay with full-truncation Euler. Edge verified scheme selection, switching between spot and variance, experiment replay and JSON export. The complete browser acceptance run covered five viewport sizes. The portable Python suite passed 94 tests with 21 live QuantLib skips. [QE-M workbench screenshot](screenshots/workbench-qem.png)

## Carr–Madan FFT pricing

Added Python strike-grid pricing under Black–Scholes–Merton and Heston, with separate call and put contours, a Heston moment-horizon check and an alias bound for the in-the-money tail. Validated against closed form and independent Riccati–cosine prices. For 4,096 Heston strikes, the FFT differed from direct quadrature by at most $0.00000066. [Grid refinement and cross-method results](validation.md#carrmadan-fft)

The European pricing laboratory now compares a 41-strike FFT strip against the selected model's reference and shows differences across three grids. The live Heston example differed from refined Gauss–Legendre quadrature by at most $0.00000004 per option. Edge verified setting changes, saving, replay and JSON export. The portable suite passed 110 tests with 21 live QuantLib skips. [FFT pricing lab screenshot](screenshots/pricing-fft.png)

## Recovery checkout release validation

Validated commit `a9dcb85` from the local recovery checkout. The original OneDrive checkout matched the FFT source files and still failed to create Git object files during a local fetch. The recovery branch passed Git object integrity checks and contains the browser screenshot.

- Built a Windows CPython 3.13 wheel from the isolated source archive. The installed wheel passed 110 portable tests with 21 live QuantLib skips and 94% Python statement coverage.
- Built the C++ library and test executable in Release with MSVC 19.51. CTest could not launch the executable. Windows Application Control also blocked import of the compiled Python extension.
- Executed all ten research notebooks in fresh kernels. The HTTP smoke test served the built workstation and reproduced a saved price after restarting the server with the same temporary database.
- Docker and WSL were unavailable for the container check. GitHub CLI reported no authenticated session. The current release checkpoint has no verified GitHub CI result.

Local artifacts in the recovery checkout's `.local/release-artifacts` directory:

| File | SHA-256 |
| --- | --- |
| `derivatives_research_workstation-0.1.1-cp313-cp313-win_amd64.whl` | `06d1f9908a1635d175cc53183fe64faa6a07679273714e5f86d951cd64040b53` |
| `derivatives_research_workstation-0.1.1.tar.gz` | `b27e2ba5bf916167553c79cf404b2935bf7de5a66eef304f51428abbd34afb7a` |

## Merton jump-diffusion valuation

The Python core now has a Poisson series with payoff-specific truncation bounds, a Carr–Madan transform comparison and exact risk-neutral simulation on a time grid. It matched three published cases to their reported cent precision. Across the three one-year test scenarios and both option types, the largest FFT–series difference was $0.00000001. The portable suite passed 128 tests with 21 live QuantLib skips and 94% Python core statement coverage. [Method, benchmarks and bounds](validation.md#merton-jump-diffusion)

The workbench now simulates Merton paths using the inspector's jump parameters. The European pricing laboratory reuses those parameters to compare its Merton FFT strip with the Poisson series and display the maximum truncation bound. The API checks preserved Merton paths and prices on replay. Edge verified both views and the Merton pricing experiment's save, replay and JSON export. The portable suite passed 130 tests with 21 live QuantLib skips. [Merton workbench](screenshots/workbench-merton.png) · [Merton pricing laboratory](screenshots/pricing-merton.png)

## Correlated multi-asset simulation and basket options

The Python core now supports exact correlated GBM transitions, including singular positive-semidefinite correlations, and arithmetic basket calls and puts with an independently fitted geometric control. A conditional-quadrature reference checked both payoff types at three correlations. The portable suite passed 149 tests with 21 live QuantLib skips and 94% Python core statement coverage. The next integration can expose the asset inputs, correlation matrix and comparison diagnostics in the workstation. [Basket validation and measured sampling error](validation.md#correlated-gbm-and-basket-valuation)

The basket laboratory now prices two to six assets with editable spots, yields, volatilities, quantities and pair correlations. It shows a joint spot path, the arithmetic estimate, geometric control price and adjusted and unadjusted sampling errors. Edge verified repricing, invalid-matrix recovery, five viewport sizes, and save, replay and JSON export. The portable suite passed 151 tests with 21 live QuantLib skips. [Basket laboratory screenshot](screenshots/basket.png)

## Randomized Sobol Monte Carlo

Added scrambled Sobol pricing for European calls and puts, arithmetic baskets and discretely monitored arithmetic Asians. Independent scrambles support uncertainty estimates, and the optional Brownian bridge changes the dimension ordering for Asian payoffs. At equal path counts, Sobol reduced empirical RMSE on all three benchmark contracts. The portable suite passed 176 tests with 21 live QuantLib skips and 94% Python core statement coverage. [Sampling study and independent references](validation.md#randomized-sobol-pricing)

The Asian laboratory exposes scheduled arithmetic averaging, Brownian bridge or chronological increments, and independent scramble estimates. The European and basket laboratories offer optional randomized Sobol comparisons. Edge verified settings, save, replay, export, and Asian layout at the five standard viewport sizes. The portable suite passed 180 tests with 21 live QuantLib skips. [Asian laboratory screenshot](screenshots/asian-sobol.png)

## Barrier pricing

The Python engine now prices zero-rebate European knock-ins and knock-outs with explicit monitoring conventions. The continuous solver uses reflected Gaussian pricing and an independent conditional Monte Carlo estimate. The discrete solver uses exact GBM transitions, checked against two-date quadrature and the published 50-date case. The portable suite passed 202 tests with 21 live QuantLib skips and 94% Python core statement coverage. [Published comparison and monitoring refinement](validation.md#barrier-monitoring)

The Barrier laboratory now compares the continuous reference with a simulation under the monitoring convention selected in the inspector. The live 50-date example displayed $3.8493 for the discrete knock-out and $3.0596 for the continuous reference. Edge verified both monitoring selections, the sampling diagnostics, five viewport sizes, and experiment save, replay and JSON export. The portable suite passed 205 tests with 21 live QuantLib skips. [Barrier laboratory screenshot](screenshots/barrier.png)

## Lookback pricing

Added fixed- and floating-strike lookbacks with a prior extremum, exact bridge sampling for continuous monitoring and exact GBM transitions for discrete dates. Validated against published continuous and discrete fixtures and against independent irregular-date quadrature. The portable suite passed 220 tests with 21 live QuantLib skips and 94% Python core statement coverage. [Lookback benchmarks and monitoring gap](validation.md#lookback-extrema-and-monitoring)

The Lookback laboratory compares the continuous reference with a simulation under the selected monitoring convention. The live 40-date floating put displayed $15.3139 for the discrete estimate, $16.8468 for the continuous reference and a 95% Monte Carlo interval of $15.262085 to $15.365731. Edge verified both strike conventions, both monitoring modes, five viewport sizes, and experiment save, replay and JSON export. The portable suite passed 223 tests with 21 live QuantLib skips. [Lookback laboratory screenshot](screenshots/lookback.png)

## SABR approximation and calibration

Added a Python SABR smile evaluator and fixed-beta, weighted calibration for one expiry. Seven values from the QuantLib fixture matched within `1.31e-13` in decimal volatility. The calibration recovered the reference smile and identified the flat-volatility boundary where rho is unconstrained. The portable suite passed 235 tests with 21 live QuantLib skips. Calibration Studio integration and versioned workstation experiments remain open for SABR. [Formula and calibration validation](validation.md#sabr-lognormal-smile-and-calibration)

Calibration Studio now switches between Heston and SABR. The fixed synthetic snapshot `SYN-SABR-01` comprises thirteen strikes on a one-year smile with deterministic quote adjustments. The browser example at fixed beta 0.65 reported 1.5418 volatility bp RMSE and a largest absolute residual of 2.8468 bp. Edge verified both model selections, five viewport sizes, and SABR experiment save, replay and JSON export. The portable suite passed 236 tests with 21 live QuantLib skips. [SABR Calibration Studio screenshot](screenshots/calibration-sabr.png)

## SSVI surface and static-arbitrage validation

Implemented modified-power-law SSVI with a nondecreasing ATM total-variance curve and a continuous calendar and butterfly guarantee through the last expiry anchor. The fit retains quote residuals when a distorted smile cannot be matched within the constraints. The separate grid checker detected butterfly violations in the deliberately distorted inputs and reported zero violations on the fitted surface. The Windows portable suite passed 249 tests with 21 live QuantLib skips. The Hypothesis pytest reporting plug-in was disabled for this run because Windows Application Control blocked its DLL during test teardown. No project tests depend on that plug-in. [SSVI method and validation](validation.md#ssvi-surface-construction-and-static-arbitrage)

The Volatility Lab now switches between Heston and SSVI. The SSVI workspace compares the input and fitted surfaces on the same quote grid, displays the interpolated smiles, and records the snapshot and residuals for replay. The distorted snapshot `SYN-SSVI-02` has one calendar crossing and three negative butterflies. The fitted surface shows zero sampled violations and a quote RMSE of 88.13 volatility basis points. Edge verified reference and distorted inputs, maturity selection, five viewport sizes, and save, replay and JSON export. The Windows portable suite passed 251 tests with 21 live QuantLib skips using the same reporting plug-in workaround. [SSVI Volatility Lab screenshot](screenshots/volatility-ssvi.png)

## Paired delta-hedging model comparison

The Python engine compares unhedged, matched Merton delta and premium-matched Black–Scholes delta on shared exact jump paths. It tracks self-financing cash, reinvested dividends, liquidation, transaction costs and frequency sensitivity. In the seeded jump case the Black–Scholes delta had lower RMS hedging error than the Merton price delta. The paired squared-error interval quantified the gap. The portable suite passed 258 tests with 21 live QuantLib skips, using the same Windows reporting plug-in workaround. The comparison is available through the Python API. [Scenario and numerical validation](validation.md#paired-delta-hedging-under-jump-diffusion)

The Hedging Lab now compares the three accounts across three nested rebalancing schedules. The replay advances all accounts together and exposes shares, cash, fees, option liability and marked P&L, including final settlement. Edge verified timeline playback, keyboard scrubbing, five viewport sizes, and exact reproduction through experiment replay and JSON export. The portable suite passed 259 tests with 21 live QuantLib skips. [Paired hedging lab screenshot](screenshots/hedging-comparison.png)

## Option hedging with gamma and vega

Implemented delta–gamma, delta–vega and combined option hedges alongside stock-only delta and unhedged baselines. The QE-M experiment uses a common synthetic volatility surface convention. It tracks independent stock and option half-spreads, slippage, financing, dividend reinvestment, option limits and final liquidation. Independent Greek and cash-ledger tests validated the implementation. The Hedging Lab supports synchronized option and stock holdings replay and exact saved-experiment reproduction. The browser passed at five viewport sizes. The portable suite passed 264 tests with 21 live QuantLib skips. [Validation](validation.md#option-hedges-with-moving-quote-volatility) · [Option Hedging Lab](screenshots/hedging-options.png)

## Walk-forward VaR backtesting

Added historical and Gaussian full revaluation, delta-normal and delta–gamma VaR and ES, daily EWMA, and out-of-sample coverage and exception tracking. Tests checked the first forecast against independent option prices and changed future returns to verify the forecast chronology. Portfolio Risk renders the forecast, realized losses, exceptions and coverage tests from a labeled synthetic tape. Edge verified the layout at five viewport sizes and exact reproduction through saved experiments and JSON export. The portable suite passed 269 tests with 21 live QuantLib skips. [Validation](validation.md#walk-forward-portfolio-var-backtesting) · [Portfolio risk screenshot](screenshots/risk-backtest.png)

## Combined market stress scenarios

Scenario Analysis now saves and replays a matrix of relative spot, absolute implied-volatility and flat-rate shocks. It compares full revaluation with the Greek estimate and reconciles factor contributions and instrument effects to portfolio P&L. Edge verified the editable scenario matrix, five viewport sizes and experiment replay and export. The portable suite passed 273 tests with 21 live QuantLib skips. [Reconciliation](validation.md#combined-market-stress-matrix) · [Scenario matrix screenshot](screenshots/stress-matrix.png)

## Multi-asset portfolio risk

Portfolio Risk now supports correlated full revaluation on three synthetic USD underlyings with sample covariance, EWMA and diagonal shrinkage. The result reconciles component expected shortfall by underlying and position and measures leave-one-out incremental expected shortfall. Edge verified holdings and estimator changes, five viewport sizes, and save, replay and export. The portable suite passed 279 tests with 21 live QuantLib skips. [Validation](validation.md#correlated-multi-asset-portfolio-risk) · [Multi-asset portfolio screenshot](screenshots/risk-multiasset.png)

## Reproducible research update

Added executable studies for path-dependent monitoring, SABR and SSVI, model-sensitive hedging, multi-asset risk, and combined market stresses. All fifteen notebooks executed in fresh portable kernels. The five-page research report now covers those methods and identifies the revisions used for Linux native and Windows portable validation.

## Release review checkpoint

Built the source distribution and Windows CPython 3.13 wheel from clean commit `c684f47`. The installed wheel passed the complete portable suite with 279 passes and 21 live QuantLib skips. Windows Application Control blocked loading the compiled extension. The C++ sources and CMake configuration match the previously verified Linux commit `c13e339`, but the current Python package still needs a native Linux run with QuantLib, sanitizer validation and CI. The release files are in `.local/release-artifacts/c684f47`.

The authenticated GitHub account is `Ricoo05`. Its public `finos-core` repository is a separate Java settlement and ledger application. The two repositories have no common commit history. Keep that repository separate and use a distinct destination for the derivatives work after its acceptance checks. No derivatives revision was pushed during this checkpoint.

## 0.1.2 release review

Resumed from `76b3786`. Linux verified the archived `c684f47` build with 300 pytest passes. Two issues emerged in additional cases beyond that suite. A minimum spatial width biased thin-diffusion finite differences, and a zero Monte Carlo sample variance produced a misleading confidence band. The second check is important for positive options with rare payoffs.

- `92e9a69` corrected the grids, withheld unreliable intervals and added result comparison on experiment replay. The source distribution and CPython 3.13 Windows wheel built from the Git archive. The Linux native run passed 316 tests and both CTest configurations.
- `ac43697` added the workload-dependent mesh, recorded grid dimensions in the API, and added the [240-contract study](validation.md#pricing-release-review). The package sources, CMake and C++ are identical to `92e9a69`. Linux passed all 317 tests with QuantLib required and 92% Python core statement coverage. On Windows the installed portable wheel passed 296 tests with 21 QuantLib skips and 94% Python core statement coverage. All 15 notebooks executed. Edge passed the five viewport checks, rare-event warning, matching experiment replay and JSON export.
- Registry review found no advisory matches for the 75 npm lockfile packages or the 19 exact Python pins in build settings, constraints, development and research requirements. Python transitive dependency versions outside these pins were outside this check. The Git review checked common secret patterns, local user paths and sensitive filenames. Such scans cannot prove the absence of secrets.

### Remaining work by scope

1. Confirm the Linux browser run, container launch and GitHub CI. Keep the unrelated settlement repository separate.
2. Complete core workflow gaps including broader calibration controls, sensitivity methods, cancellable background jobs, versioned data import, workstation layouts and portfolio grid functions.
3. Expand numerical validation and benchmarks to cover additional parameter regimes, peak memory, scaling and deployment constraints.
4. After primary acceptance, address curve and rate products, currency conversion, credit exposure and other explicitly deferred extensions. Keep optional acceleration separate from the required core.

### Paused checkpoint, 13 December 2026

Application revision `ac43697` and CI configuration `a616ffd` are saved. The reviewed 0.1.2 report and validation notes include the independent 512-contract sample. The Linux validation chat was stopped on request after reporting 317 native passes. Final Linux browser acceptance and the Linux mesh-study log remain unconfirmed. On resume, inspect existing logs under `work/ac43697/logs` in that validation workspace before repeating checks. No GitHub repository was created or pushed. Keep the unrelated settlement project separate.


## Collaborative backend milestone

Codex, Claude and Antigravity each confirmed the `1df3d1a` baseline through the Nexus mailbox. Claude reproduced a short-maturity Fourier pricing defect and has a numerical patch in review. Antigravity matched the existing workbench styling to the two references and is implementing portfolio grid controls in its own branch.

The integration branch now includes bounded, persistent background calculations, lifecycle events over SSE and process cancellation. The existing synchronous run and saved-experiment workflows passed browser acceptance at five Edge viewport sizes. The new market catalog validates and versions imported USD European call grids, then uses the stored settings for Heston calibration. The tests exercised both the synchronous and background applications of an imported snapshot. Parquet, further market data types and workstation controls for these APIs remain open.

The backend integration branch passed 311 portable tests with 21 live QuantLib skips. A separate run on Claude’s branch at `2254009` passed 40 selected Heston, FFT, QE-M and API checks. Full integration depends on the final numerical review and Antigravity’s verified frontend commit. Combined Linux, container and published CI results remain pending.


## Lead milestone, 20 December 2026

Claude took over integration from `03de1fc`, which combines the Heston and FFT corrections with Antigravity's portfolio grid. On Windows that commit passed 337 portable tests with 21 live QuantLib skips. Work continues on `claude/finos-lead`; Antigravity owns the frontend in a separate branch.

- `c0a1666` stops implied volatility returning 0.0 for quotes that identify no volatility. A quote at intrinsic value or zero now raises `UnidentifiableVolatility` and reports the largest volatility consistent with it. A time value within rounding of the quote raises when rounding moves the volatility by more than 1e-6 relative. `intrinsic="zero"` keeps the previous result.
- `1b55aa6` fixes browser acceptance startup on Windows. A thread that blocked on the server process's stdin stalled its socket handling.
- `652193b` adds calibration objectives in price, vega-weighted and implied-volatility space. It adds four optimizers, Sobol multi-start, bid-ask weights and holdout quotes. It also adds asymptotic standard errors, parameter correlations, weak-identification and active-bound flags, and a Feller check. The default call reproduces the earlier fit.
- `24a0143` adds charm, color and zomma. It also adds pathwise, likelihood-ratio and common-random-number finite-difference Monte Carlo Greeks with standard errors.
- `baf071d` adds Parquet export of imported chains through the optional `pyarrow` extra. Reading a file back revalidates every quote and checks the content ID.

At `baf071d`, the OneDrive venv without `pyarrow` passed 381 portable tests with 22 skips. A fresh Python 3.13 venv with `pyarrow` passed 384 tests with 21 skips. Edge acceptance passed at all five viewport sizes at `652193b`. The private repository `Ricoo05/derivatives-research-workstation` was created for CI. It is separate from the unrelated settlement project.

GitHub Actions run 50616156947 on `baf071d` passed every job on Ubuntu:
- **Native build:** the Release build with `-Werror` and its CTest suite.
- **Python and QuantLib:** 403 pytest passes with the native engine and live QuantLib required, and 92.81% Python core statement coverage against a 90% gate. The 2 skips are the Parquet round-trip tests, because CI does not install `pyarrow`.
- **Research and frontend:** the PDE review, notebook execution, `npm audit` with 0 vulnerabilities, and Chromium browser acceptance at five viewport sizes.
- **Sanitizers:** the ASan/UBSan Debug CTest.
- **Container:** the container persistence check.

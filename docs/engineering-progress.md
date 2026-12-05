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

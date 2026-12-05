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

# Derivatives Research Workstation completion plan

## Verified baseline

Coordination resumed on 20 December 2026 from commit `1df3d1afe8c9b346742b9007f80e70dca853da3a`, version 0.1.2. Preserve the separate original checkout and its unfinished work. The saved checkpoint records 317 native Linux tests, 296 portable tests with 21 QuantLib skips, 15 executable notebooks and browser acceptance at five viewport sizes. These are prior results. A fresh portable baseline run in the integration worktree passed 296 tests with 21 live QuantLib skips and two dependency warnings in 30.85 seconds. Command settings were DERIVWS_ENGINE=numpy, PYTHONPATH pointing to the checkout Python package, and pytest -p no:hypothesispytest -q --disable-warnings.

The full master scope is estimated at 65–70% complete. This estimate is provisional until the requirements audit. Tests passed do not establish feature completion. Optional institutional extensions must follow validated primary engines.

## Responsibilities

| Participant | Initial responsibility | Write scope | Acceptance |
| --- | --- | --- | --- |
| Codex | Backend and release integration, requirements tracking, combined verification | Backend, Python, tests, CI and shared documentation | Independent references, regression and API tests, deployment and actual CI evidence |
| Claude | Independent numerical and requirements audit | Numerical audit report, Heston and FFT modules, and targeted tests | Reproductions, severity, source locations, mandatory versus advanced gaps |
| Antigravity | Portfolio grid and workstation interaction | `frontend/**`, `scripts/browser_acceptance.py` in its assigned branch | TypeScript, frontend build, keyboard and browser interaction with actual backend, five viewports |

Claude and Antigravity each acknowledged the same baseline and accepted their separate roles in the Nexus mailbox. Claude completed the independent audit and identified inaccurate short-maturity Heston prices and missing FFT cutoff diagnostics. Claude is correcting both in its numerical worktree. Antigravity is implementing the portfolio grid in its frontend worktree.

## Communication and integration

The operator's local Nexus mailbox carries project-prefixed ACK, PROGRESS, BLOCKED and REVIEW messages. Each implementation task starts at the same baseline in an isolated worktree. Shared schemas and lockfiles have one owner. Request contract changes before editing another lane. Return a commit, changed paths, tests and limitations. Codex reviews changes, checks scope, integrates deliberately and runs combined acceptance. Never claim a collaborator has joined or completed work without its reply.

## Remaining acceptance work

1. Reconcile the master requirements against current implementation and the independent audit.
2. Complete portfolio grid and workspace interactions without changing the specified visual direction.
3. Close identified numerical and API issues, add missing sensitivity methods and calibration controls.
4. Add bounded computational jobs and versioned market-data import with reproducibility and cancellation semantics.
5. Verify the current Linux browser result, container deployment and persistence, package installation and CI.
6. Extend performance evidence with memory and scaling measurements and update reproducible research.
7. Publish reviewed work to a distinct derivatives repository in the verified account and inspect actual CI. Preserve the unrelated repository with the preferred name.
8. Evaluate advanced rates, currencies and exposure modules after primary acceptance, documenting experimental and deferred work.

## Completion standard

All mandatory workflows must run against actual backend outputs. Record numerical limitations and skipped checks. No job outcome or model accuracy claim follows from a completion percentage. A completion report requires the published revision, observed CI, tests, measured benchmarks, screenshots and outstanding extensions.

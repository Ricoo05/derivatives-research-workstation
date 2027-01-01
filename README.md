# Derivatives Research Workstation

Derivatives Research Workstation is a local quantitative research tool for stochastic derivatives valuation, calibration, portfolio risk, rates, FX and counterparty credit. The reference snapshot contains synthetic equity options with flat rates and continuous dividend yield. This is an independent project with no institutional affiliation.

![Local research workbench running Heston QE-M in Edge](docs/screenshots/workbench-qem.png)

## Review the evidence

For a short technical walkthrough, start with the [research report](research/reports/derivatives-workstation.pdf) and [reproducible notebooks](research/notebooks). The [interview guide](docs/portfolio.md) follows an option from valuation through calibration, portfolio risk and hedging.

| Question | Measured result | Reproduce |
| --- | --- | --- |
| Does the grid resolve short-dated options? | On 240 synthetic calls the largest absolute error fell from USD 0.1243 to USD 0.00481 after scaling the grid with total volatility. | [Grid study](docs/validation.md#pricing-release-review) |
| Does Heston pricing agree with an independent implementation? | Twelve reference prices agreed within USD 1.87e−11. | [Riccati ODE and COS tests](tests/test_model_risk.py) |
| How does Monte Carlo scale? | At the Linux baseline `c13e339`, one million antithetic terminal paths took a median 25.479 ms with one worker and 12.065 ms with four. Four workers were slower at 10,000 paths. | [Hardware and raw samples](docs/validation.md#linux-native-validation) |
| Can a hedge be replayed? | Saved experiments can rerun the simulation and compare the new numerical output with the stored result. | [Hedge ledger](docs/screenshots/hedging-options.png) · [Browser tests](scripts/browser_acceptance.py) |

**Release checks.** At `310050a`, 533 native Linux tests passed with QuantLib required and 94% Python core statement coverage. For version 0.1.2 on Windows, 296 portable tests passed with 21 live QuantLib skips. The five-size Edge suite exercised the local backend, experiment replay and export. [Test evidence and limitations](docs/validation.md#current-main)

**Scope.** This version uses synthetic market snapshots, flat rates, continuous dividends and USD reporting. The 240-contract grid informed the resolution choice. On a separate [512-contract sample](docs/validation.md#unseen-parameter-combinations), maximum absolute error was USD 0.00402 at spot 100. The API supports imported USD call chains and persistent background jobs. Parquet and other market data types and multi-currency risk remain open. The rates and credit modules leave out IMM dates, CDS standard schedules, settlement lags and collateral. The local service assumes a trusted operator. See [security assumptions](SECURITY.md) and [validation limitations](docs/validation.md).

## Run locally

Install Python 3.13, Node.js 24, npm and a C++20 compiler. From the repository root:

```text
python -m pip install -c constraints-workstation.txt -e . -r requirements-dev.txt
npm ci --prefix frontend
npm run build --prefix frontend
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open [the workstation](http://127.0.0.1:8000) or [the API schema](http://127.0.0.1:8000/docs). The workspace stores experiments in SQLite under `.local`. On Windows machines with application restrictions on native tooling, use `npm run build:portable --prefix frontend`. To explicitly select the NumPy pricing backend, set `DERIVWS_ENGINE=numpy`. Set `DERIVWS_ENGINE=native` to require the compiled backend.

With Docker running Linux containers, run `docker compose up --build --wait` and open the same workstation URL. Compose binds the app to loopback and stores experiments in a named volume that survives `docker compose down`. The image requires the C++ engine, runs as an unprivileged user, and serves the compiled frontend through FastAPI.

## What it covers

| Area | Methods | Examples |
| --- | --- | --- |
| Pricing | Black–Scholes–Merton, Crank–Nicolson and American PDE, antithetic Monte Carlo, Longstaff–Schwartz, Carr–Madan FFT, randomized Sobol | [European](docs/usage.md#examine-a-european-option) · [Sobol](docs/usage.md#compare-randomized-sobol-pricing) |
| Stochastic models | Heston (full-truncation Euler and QE-M), Merton jump-diffusion, correlated multi-asset GBM | [Jumps](docs/usage.md#price-jump-diffusion-options) · [Basket](docs/usage.md#price-a-multi-asset-basket) |
| Path-dependent options | Barrier, lookback and Asian options, with continuous and discrete barrier and lookback monitoring compared | [Barrier](docs/usage.md#compare-barrier-monitoring) · [Lookback](docs/usage.md#price-a-lookback-put) |
| Volatility | Heston calibration, SABR smiles, SSVI surfaces with static-arbitrage checks | [SABR](docs/usage.md#fit-a-sabr-volatility-smile) · [SSVI](docs/usage.md#fit-an-ssvi-volatility-surface) |
| Risk and hedging | Walk-forward VaR backtests, combined market stresses, delta, gamma and vega hedges | [Hedging](docs/usage.md#compare-hedges-with-and-without-a-jump-model) · [VaR](docs/usage.md#backtest-one-day-portfolio-var) |
| Rates, FX and credit | Business-day schedules, OIS multi-curve, vanna–volga FX smile, Monte Carlo exposure and wrong-way CVA | [Validation](docs/validation.md#advanced-extensions-rates-fx-and-credit) |
| Service and native engine | Background jobs, imported option chains, C++20 kernels via pybind11 | [Jobs](docs/usage.md#run-a-background-calculation) · [Imports](docs/usage.md#calibrate-from-an-imported-option-chain) · [C++](docs/usage.md#c-example) |

The browser workstation has a lab for each modelling area, and the Python package exposes the same methods. The [usage guide](docs/usage.md) has the code examples and API walkthroughs.

## Architecture

```mermaid
flowchart LR
  UI[React and Plotly] --> API[FastAPI]
  API --> Workflows[Pricing, simulation and risk]
  API --> Store[SQLite experiments]
  Workflows --> Py[NumPy and SciPy]
  Workflows --> CPP[C++20 via pybind11]
```

## Verification

```text
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
python -m pytest --cov=deriv_workstation
python -m playwright install chromium
python -m scripts.browser_acceptance
python -m scripts.benchmark --output .local/benchmark.json
```

The browser acceptance script starts a separate loopback server and temporary database. It saves genuine application screenshots under `docs/screenshots`. Set `DERIVWS_BROWSER_CHANNEL=msedge` to use installed Edge. [Validation results and test logs](docs/validation.md) · [Windows samples](benchmarks/results.json) · [Linux native samples](benchmarks/linux-native-c13e339.json) · [Engineering progress](docs/engineering-progress.md)

With `DERIVWS_ENGINE=native`, the benchmark runs C++ and NumPy antithetic Monte Carlo on the same host, with fixed inputs and five timings per configuration. The estimates use different pseudorandom streams and are compared with the same analytical price. Omitting `--output` updates the workstation's benchmark data.

To verify the Python release artifacts, install `build==1.6.1` and run `python -m build`. The builder creates a source archive, then compiles the native wheel from that archive. CI installs that wheel before running the tests. The wheel contains the numerical library. The workstation also uses the backend and UI in the Git checkout.

## Reproduce the research

The report covers convergence, variance reduction, independent Heston verification, calibration holdout, portfolio risk and benchmark results. It includes two generated figures and documents the synthetic design and the native validation status. [Research report PDF](research/reports/derivatives-workstation.pdf) · [Report source](research/reports/derivatives-workstation.md) · [Notebook sources](research/notebooks)

```text
python -m pip install -r research/requirements.txt
python -m research.build_notebooks --execute
python -m research.studies
python -m research.render_report
```

Run those commands from the repository root. Select `DERIVWS_ENGINE=numpy` to reproduce the portable checkpoint. Use `DERIVWS_ENGINE=native` on a compatible runner to require C++ and execute the native performance comparison. Notebook sources have clean output cells. The execution command evaluates each one in a fresh local kernel. For interactive use, start Jupyter from the repository root with a kernel from the same environment.

The project source is available under the [MIT License](LICENSE). Dependencies retain their respective licenses. [Dependency notices](docs/dependencies.md)

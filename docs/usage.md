# Usage guide

Code examples and API walkthroughs for each part of the workstation. Start with the [README](../README.md) for setup and the headline results, and see [validation](validation.md) for what each method was checked against.

## Run a background calculation

Use `GET /api/models` to discover workflow names, model selectors, exercise styles and supported calibration data sources.

Submit the same JSON body accepted by `POST /api/run` to `POST /api/jobs`. The service returns HTTP 202 with a job ID. Read the job with `GET /api/jobs/{id}` or subscribe to `GET /api/jobs/{id}/events` for status changes. A successful job includes the same payload as `/api/run`. Use `DELETE /api/jobs/{id}` to cancel pending or active work. Cancellation of active work may briefly report `cancelling` while the service stops the calculation process. A connected event stream ends on success, failure or cancellation.

The service runs one background calculation at a time. `DERIVWS_JOB_LIMIT` caps active and pending jobs combined (default 8). A full queue returns HTTP 429. `DERIVWS_JOB_TIMEOUT` sets the execution limit in seconds (default 180). These limits apply to background jobs. The existing synchronous API and experiment history continue to work. The SQLite database stores queued jobs and completed outputs. Pending work resumes after restart. An interrupted calculation is recorded as failed because the original process cannot be resumed. Run one service process per database. The event stream reports lifecycle states. Individual numerical algorithms do not emit percentage estimates.

## Calibrate from an imported option chain

Call `POST /api/market-snapshots/import` with JSON containing `symbol` (uppercase), `source`, `as_of` (ISO 8601 with timezone), `spot`, `rate`, `dividend` and a `csv` string. Currency defaults to USD. The CSV header is `years,strike,call_price`. Supply one call price per strike and maturity, on a complete grid with at least two maturities and three strikes. All rates and yields are annual decimals. Missing values, duplicates and quotes outside individual European call bounds are rejected. Passing these bounds does not establish absence of arbitrage across quotes.

The service labels the snapshot as imported user data and stores a version keyed by its normalized inputs. Reordering rows or specifying the same instant with a different UTC offset returns the same version. Changing quotes or provenance produces a new version. Use `GET /api/market-snapshots` to see the latest 100 versions by insertion order and `GET /api/market-snapshots/{id}` for the input chain. Submit `{"module":"calibration","market_snapshot_id":"csv-..."}` to the synchronous, background or experiment endpoint to fit Heston against the stored inputs. Use the existing synthetic snapshot by omitting the ID. Import and selection currently use the API.

## Examine a European option

```python
from deriv_workstation import Contract, ENGINE, monte_carlo, price

contract = Contract(100, 100, 1, 0.05, 0, 0.2, True)
estimate, standard_error = monte_carlo(contract, 100_000, 42, True, 4)
print(ENGINE, price(contract), estimate, standard_error)
```

The pricing laboratory compares Black–Scholes–Merton, Crank–Nicolson and antithetic Monte Carlo. The research workbench generates exact GBM paths or Heston paths using full-truncation Euler or martingale-corrected quadratic exponential (QE-M). The inspector selects the Heston scheme and each result records the scheme used. The volatility laboratory inspects a computed Heston surface and discrete arbitrage diagnostics. Calibration fits a bounded Heston model to a labelled synthetic chain. Risk supports single-underlying studies and a correlated three-underlying USD portfolio. Stress and hedging use a single underlying. The pricing table reports the finite-difference mesh. [Grid accuracy and uncertainty limits](validation.md#pricing-release-review)

Select American exercise in the pricing laboratory to compare the fine-grid valuation with the European reference and immediate exercise value. The lab reports results for 400 and 800 intervals in both dimensions. The Python example below uses the default 400-interval grid and returns about $6.08505 for the one-year put. Both entry points use flat rates, constant volatility and a continuous dividend yield. [Grid refinement and independent references](validation.md#american-exercise)

```python
from deriv_workstation.pde import american_pde

put = american_pde(s=100, k=100, t=1, r=0.05, q=0, v=0.20, call=False)
```

Turn on Longstaff–Schwartz in the pricing laboratory to compare the PDE with a simulated policy on equally spaced exercise dates. The lab saves the schedule, path counts, and seed with the experiment. Python users can call `deriv_workstation.lsm.longstaff_schwartz` with the same market inputs. [Longstaff–Schwartz validation](validation.md#longstaffschwartz-exercise-policy)

Python users can also select `scheme="qe_m"` on `deriv_workstation.processes.paths` or `terminal_paths` for martingale-corrected Heston quadratic-exponential simulation. [Variance moments and option price comparisons](validation.md#heston-quadratic-exponential-simulation)

Enable the optional FFT strike comparison in the European pricing lab to compare Carr–Madan with the reference for the selected BSM or Heston model. The lab reports the effect of extending the frequency cutoff and widening the log-strike period. The Python entry points are `deriv_workstation.fft.bsm_fft` and `heston_fft`. [Carr–Madan grid study and benchmarks](validation.md#carrmadan-fft)

## Price jump-diffusion options

```python
from deriv_workstation.merton import MertonJumps, merton_series

jumps = MertonJumps(intensity=0.6, mean_log_jump=-0.12, jump_vol=0.25)
result = merton_series(100, [90, 100, 110], 1, 0.035, 0.012, 0.20, jumps)
print(result.prices, result.truncation_bound)
```

Select Merton in the workbench for jump-diffusion paths or in the European pricing lab to compare the FFT strip with the Poisson series. Both views share the jump inputs. The Python library also supports `merton_fft` and exact grid simulation via `paths(..., model="Merton", params=jumps)`. [Merton model and validation](validation.md#merton-jump-diffusion)

## Price a multi-asset basket

```python
from deriv_workstation.basket import arithmetic_basket_mc
from deriv_workstation.multiasset import CorrelatedGBM

market = CorrelatedGBM([95, 110], 0.04, [0.01, 0.025], [0.22, 0.34], [[1, 0.55], [0.55, 1]])
estimate = arithmetic_basket_mc(market, [0.45, 0.55], strike=102, t=1.25)
print(estimate.value, estimate.standard_error)
```

The basket laboratory edits two to six underlyings and their pair correlations, then shows the valuation, sampling diagnostics and a joint path realization. Quantities are fixed shares per basket unit. The estimate includes the sampling error and an analytical geometric-basket control price. [Independent quadrature and control variate results](validation.md#correlated-gbm-and-basket-valuation)

## Compare randomized Sobol pricing

```python
from deriv_workstation.rqmc import SobolSettings, asian_rqmc

estimate = asian_rqmc(100, 100, [0.25, 0.5, 0.75, 1], 0.05, 0.01, 0.2,
                      settings=SobolSettings(points_per_scramble=4096, scrambles=16))
print(estimate.value, estimate.confidence_interval)
```

The Asian laboratory exposes equally spaced fixings and Brownian bridge or chronological path generation. The European and basket laboratories offer Sobol comparisons. The same settings apply to `european_rqmc` and `basket_rqmc`. Interval estimates use independent scramble means. [Validation and path-count comparison](validation.md#randomized-sobol-pricing)

## Compare barrier monitoring

```python
from deriv_workstation.barrier import barrier_mc, continuous_barrier_price

contract = (100, 100, 1, 0.05, 0.01, 0.20, 90)
continuous = continuous_barrier_price(*contract, direction="down")
quarterly = barrier_mc(*contract, direction="down", monitoring_times=[0.25, 0.5, 0.75, 1])
print(continuous.knock_out, quarterly.knock_out.value)
```

The Barrier laboratory compares the continuous reference with the selected monitoring convention and displays survival probability and the Monte Carlo intervals for both legs. [Independent benchmarks and monitoring gap](validation.md#barrier-monitoring)

## Price a lookback put

```python
from deriv_workstation.lookback import continuous_lookback_price, lookback_mc

market = (100, 0.5, 0.10, 0, 0.30)
continuous = continuous_lookback_price(*market, call=False, prior_extremum=110)
discrete = lookback_mc(*market, call=False, prior_extremum=110, monitoring_times=[0.25, 0.5])
print(continuous, discrete.value, discrete.standard_error)
```

Omit the strike for a floating lookback or supply `strike` for a fixed-strike payoff. The Lookback laboratory exposes both strike conventions, an optional prior extremum and either continuous monitoring or equally spaced future observations. It displays the continuous reference, Monte Carlo estimate and sampling interval. [Published comparisons and monitoring conventions](validation.md#lookback-extrema-and-monitoring)

## Fit a SABR volatility smile

```python
from deriv_workstation.sabr import SABRParameters, calibrate_sabr, sabr_implied_volatility

strikes = [80, 90, 100, 110, 120]
synthetic = sabr_implied_volatility(100, strikes, 1, SABRParameters(2.0, 0.5, 0.45, -0.4))
fit = calibrate_sabr(100, strikes, 1, synthetic, beta=0.5)
print(fit.parameters, fit.rmse, fit.rank)
```

The Python API fits one expiry at a time with fixed beta and optional quote weights. Volatilities are decimal Black implied volatilities. Calibration Studio offers a fixed synthetic SABR smile with editable starting parameters and beta, quote residuals, and experiment replay. [Reference comparison, solver bounds and diagnostics](validation.md#sabr-lognormal-smile-and-calibration)

## Fit an SSVI volatility surface

```python
import numpy as np
from deriv_workstation.ssvi import SSVISurface, calibrate_ssvi, check_static_arbitrage

k = np.array([-0.30, -0.15, 0.0, 0.15, 0.30])  # log(strike / forward)
t = np.array([0.25, 0.5, 1.0, 2.0])
sample = SSVISurface(t, [0.012, 0.022, 0.042, 0.081], eta=0.75, rho=-0.55)
fit = calibrate_ssvi(k, t, sample.implied_volatility(k, t[:, None]))
print(fit.surface.implied_volatility(k, 0.75))
print(check_static_arbitrage(k, t, fit.surface.total_variance(k, t[:, None])))
```

The fit anchors each maturity to its supplied ATM quote and interpolates in ATM total variance. Use `check_static_arbitrage` to audit a grid of observed or fitted values. The Volatility Lab compares observed and fitted checks on reference and distorted synthetic quote sets. It also displays the residuals and interpolated smiles. [Continuous constraints and grid validation](validation.md#ssvi-surface-construction-and-static-arbitrage)

## Compare hedges with and without a jump model

```python
from deriv_workstation.hedging import hedge_model_comparison
from deriv_workstation.merton import MertonJumps

study = hedge_model_comparison(
    100, 100, 1, .035, .012, .20, MertonJumps(.8, -.22, .28),
    frequencies=(12, 48, 192), count=16384, cost_bps=5,
)
for run in study["runs"]:
    print(run["steps"], run["matched"]["rms"], run["proxy"]["rms"])
```

The two stock hedges use the same opening option premium, transaction-cost rate and simulated paths. An unhedged position provides a baseline. In the Hedging Lab, select Paired delta to compare rebalancing frequencies and replay the accounts together. Select Options to compare delta, delta–gamma, delta–vega and the combined hedge with separate half-spreads and slippage. [Paired P&L, financing and numerical validation](validation.md#paired-delta-hedging-under-jump-diffusion)

## Backtest one-day portfolio VaR

In Portfolio Risk, select Backtest to compare historical simulation, delta-normal, delta–gamma and Monte Carlo. The lab uses a seeded synthetic return tape. The Python API `deriv_workstation.backtesting.portfolio_backtest` accepts a chronological log-return series for the same walk-forward checks. The Assets study in Portfolio Risk compares full-revaluation risk across three correlated synthetic underlyings and attributes expected shortfall by underlying and position. [Loss conventions and validation](validation.md#walk-forward-portfolio-var-backtesting)

## Compare combined market stresses

In Scenario Analysis, select Matrix to edit hypothetical changes to spot, implied volatility and the flat risk-free rate. The report shows before and after values by instrument, full-revaluation P&L, a sensitivity estimate and factor contributions. [Shock units and reconciliation](validation.md#combined-market-stress-matrix)

## C++ example

Link against the CMake target `derivws`. Worker threads simulate deterministic blocks and the caller merges the results in block order.

```cpp
#include "derivws/pricing.hpp"
#include <iostream>

int main() {
    const derivws::Contract call{100, 100, 1, 0.05, 0, 0.2, true};
    const auto mc = derivws::monte_carlo(call, 100000, 42, true, 4);
    std::cout << derivws::price(call) << " " << mc.value << " " << mc.standard_error << '\n';
}
```

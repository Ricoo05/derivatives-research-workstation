# Local validation

The Windows checkpoint used Python 3.13.2, NumPy 2.5.5, and Microsoft Edge 158.0.4370.61. The native C++20 library, CTest executable and Python extension built with MSVC 19.44. Windows Application Control blocked the test executable, the Python extension and QuantLib. The backend used its explicitly selected NumPy implementation for the measurements below.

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

The C++ binding parity and independent live QuantLib comparisons remain open. The [QuantLib cached Heston fixture](https://github.com/lballabio/QuantLib/blob/master/test-suite/hestonmodel.cpp#L404) provides the independent Heston target used on Windows.

## Browser acceptance

The local Edge run verified the synthetic snapshot, creation of a European option, comparison across three numerical methods, recalculation after editing the strike, Heston fitting, the interactive WebGL surface and maturity selector, editing a multi-instrument portfolio, portfolio risk, scenario analysis, hedging, saving an experiment, reproducible reload, JSON export and layout restore. It exercised the keyboard command palette and checked horizontal overflow at 1920×1080, 1440×900, 1366×768, 820×1180 and 390×844.

## Benchmark checkpoint

Five measured repetitions after one warm-up on an Intel Core i7-10750H. The one-million-path result uses exact GBM terminal draws in antithetic pairs. It measured a 13.074 ms median runtime and USD 0.01042 standard error. Marking 10,000 options and computing Greeks measured a 78.293 ms median. The 78-quote Heston calibration measured an 86.363 ms median. These are local NumPy and SciPy measurements. Native scaling, memory profiling and sanitizer execution await a compatible environment. See the [raw samples](../benchmarks/results.json).

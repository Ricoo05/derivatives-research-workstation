# Derivatives Research Workstation interview guide

Derivatives Research Workstation is a quantitative research workstation for European derivatives pricing, stochastic volatility calibration and portfolio risk. It connects a C++20 and Python numerical engine to a React interface and records reproducible experiment inputs and outputs.

## Résumé bullets

- Built a C++20 and Python derivatives engine with analytical pricing, antithetic Monte Carlo, finite differences and Heston calibration. Validated 12 Heston call prices against independent Riccati-ODE and Fourier-cosine calculations to within USD 1.87e-11 on the synthetic fixture.
- Built a React and FastAPI workstation for pricing, calibration, 3D volatility, portfolio risk and hedging. Verified 14 end-to-end workflows against the local backend and checked five viewport sizes.
- Developed a reproducible research suite with fifteen executed notebooks. Reduced the largest absolute pricing error across 240 synthetic European calls from USD 0.1243 to USD 0.00481 by scaling the finite-difference grid and measured a 13.074 ms median for one million antithetic terminal paths on the portable NumPy backend.

## Technical walkthrough

1. Open the pricing laboratory. Compare closed-form, Monte Carlo and PDE prices and change the strike. Explain why paired antithetic payoffs are the independent observations used for standard errors.
2. Fit Heston in the calibration studio from the displaced initial guess. Explain the difference between local Jacobian rank and robustness on noisy observed quotes. Show the separate holdout pricing check.
3. Open the risk panel and change a position. Explain the loss sign, the fixed-volatility horizon marking convention and the difference between VaR and expected shortfall.
4. Run the VaR notebook and explain how a forecast can hit the nominal exception rate while still producing clusters of misses. Compare the seeded study with the regression fixture that concentrates five exceptions on successive days.
5. Open the research report and show the convergence figure. Explain why the four-worker Monte Carlo run is slower at 10,000 paths and faster at one million on the tested VM. Use the raw timings and distinguish sampling error from runtime variability.

The walkthrough demonstrates stochastic modelling, numerical integration, finite differences, variance reduction, calibration, model validation, risk measurement, deterministic experimentation and C++/Python integration.

[Research report](../research/reports/derivatives-workstation.pdf) · [Local validation](validation.md)

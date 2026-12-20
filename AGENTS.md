# Working on this repository

Derivatives Research Workstation: a research tool for derivatives valuation, calibration, rates, FX, credit and
risk. Read `docs/validation.md` for what is verified and `README.md` for the layout. Keep context small:

- Find before you read: use search, and read line ranges, not whole files. `python/deriv_workstation` is the maths,
  `backend` the API, `frontend/src` the UI, `cpp` the native kernels, `research` the notebooks and report.
- Test what you changed. Example: `DERIVWS_ENGINE=numpy PYTHONPATH="python;." python -m pytest -q tests/test_rates.py`.
  Run the whole suite once before you finish. CI runs everything on Linux, including QuantLib and the native engine.
- The native C++ extension and QuantLib may not load on Windows hosts with Application Control. Their tests skip
  locally and run in CI.
- Do not wait or poll for CI. Push, do other work, and check the run once.
- Never fabricate data or results. Real data lives in `research/data` with its provenance. Synthetic data must be
  labelled as such.

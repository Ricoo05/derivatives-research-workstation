# Contributing

Run the native build, Python suite and real-backend browser acceptance steps in the [README](README.md). Changes to prices, risk measures or calibration need a numerical reference and an explanation of the tolerance. Preserve the seed, input fixture and engine identity for reproducible experiments. Update the validation report when a measurable result changes.

Use a separate branch for each change and keep commits reviewable. Include the exact checks executed and identify any skipped comparisons. Drive performance claims from measured workloads with the engine, host and configuration recorded.

Keep notebook outputs clear in commits. Run the notebook suite before changing the published research figures or report.

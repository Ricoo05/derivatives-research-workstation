# Dependency notices

The application installs dependencies from PyPI and npm. The repository contains project sources and generated research evidence. Browser builds bundle third-party libraries and font files. Preserve their notices when distributing a build.

| Dependency | License information |
| --- | --- |
| NumPy | BSD-3-Clause and additional licenses identified in the distribution metadata |
| SciPy, pybind11, Uvicorn, QuantLib | BSD-3-Clause project license. Consult the distribution notices for bundled components |
| React, React DOM, Plotly.js, FastAPI, pytest, markdown-it-py, Vite, esbuild | MIT project license |
| IBM Plex Mono and Inter | SIL Open Font License 1.1 |
| Playwright and TypeScript | Apache-2.0 |
| Matplotlib | Matplotlib license and notices included in its distribution |

Use the installed wheels and the frontend package lock to inventory transitive dependencies for a particular build. QuantLib serves as an independent test reference.

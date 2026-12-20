FROM node:24-bookworm-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build \
    && mkdir dist/licenses \
    && cp node_modules/@fontsource/inter/LICENSE dist/licenses/Inter.txt \
    && cp node_modules/@fontsource/ibm-plex-mono/LICENSE dist/licenses/IBM-Plex-Mono.txt \
    && cp node_modules/plotly.js-dist-min/LICENSE dist/licenses/Plotly.txt \
    && cp node_modules/react/LICENSE dist/licenses/React.txt \
    && cp node_modules/react-dom/LICENSE dist/licenses/React-DOM.txt \
    && cp node_modules/scheduler/LICENSE dist/licenses/Scheduler.txt

FROM python:3.13-slim-trixie AS python-build
WORKDIR /build
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*
COPY MANIFEST.in LICENSE README.md pyproject.toml setup.py constraints-workstation.txt ./
COPY cpp/ cpp/
COPY python/ python/
RUN python -m pip install --no-cache-dir build==1.6.1 \
    && python -m build \
    && python -m venv /opt/derivws \
    && /opt/derivws/bin/python -m pip install --no-cache-dir -c constraints-workstation.txt dist/*.whl

FROM python:3.13-slim-trixie
ENV PATH=/opt/derivws/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DERIVWS_ENGINE=native \
    DERIVWS_DB=/var/lib/derivws/experiments.db
WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && install -d -o 10001 -g 10001 /var/lib/derivws
COPY --from=python-build /opt/derivws /opt/derivws
COPY --from=frontend /build/dist frontend/dist
COPY backend/ backend/
COPY benchmarks/results.json benchmarks/results.json
COPY LICENSE LICENSE
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=3s --start-period=10s --retries=6 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/api/health', timeout=2).close()"]
CMD ["python", "-m", "uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]

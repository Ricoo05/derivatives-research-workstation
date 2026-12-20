import asyncio
from contextlib import asynccontextmanager, closing
from datetime import datetime,timezone
import json,os,sqlite3,uuid
from pathlib import Path
from time import perf_counter
from typing import get_args
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from deriv_workstation import ENGINE
from .extensions import (CreditRequest, CurveRequest, ExposureRequest, FXRequest, MultiCurveRequest, ScheduleRequest,
                         SmileRequest, credit_analytics, curve_analytics, exposure_analytics, fx_analytics,
                         multicurve_analytics, schedule_analytics, smile_analytics)
from .jobs import JobQueue, JobView, QueueFull, TERMINAL
from .market_data import (ChainImport, MAX_REQUEST_BYTES, build_snapshot, list_snapshots, load_snapshot,
                          parquet_available, snapshot_to_parquet, store_snapshot)
from .schemas import FFTSettings, HestonCalibrationSettings, Module, Run, Settings
from .workflows import snapshot,execute

ROOT=Path(__file__).resolve().parents[1]
def database_path():
    return Path(os.environ.get("DERIVWS_DB", ROOT / ".local" / "experiments.db"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    queue = JobQueue(database_path(), max_pending=int(os.getenv("DERIVWS_JOB_LIMIT", "8")),
                     timeout=int(os.getenv("DERIVWS_JOB_TIMEOUT", "180")))
    with queue.serve():
        app.state.jobs = queue
        try:
            yield
        finally:
            del app.state.jobs


app = FastAPI(title="Derivatives Research Workstation research workstation", version="0.1.2", lifespan=lifespan)


def db():
    path = database_path()
    path.parent.mkdir(exist_ok=True,parents=True)
    con=sqlite3.connect(path,timeout=5)
    con.execute("CREATE TABLE IF NOT EXISTS experiments(id TEXT PRIMARY KEY,created TEXT NOT NULL,payload TEXT NOT NULL)")
    return con

@app.get("/api/snapshot")
def get_snapshot(): return snapshot()

@app.get("/api/health")
def health(): return dict(engine=ENGINE,version=app.version)

@app.get("/api/models")
def model_catalog():
    """Describe the supported workflows and their model selectors."""
    return {
        "modules": get_args(Module),
        "simulation": get_args(Settings.model_fields["model"].annotation),
        "european_fft": get_args(FFTSettings.model_fields["model"].annotation),
        "exercise_styles": get_args(Settings.model_fields["exercise_style"].annotation),
        "calibration": [
            {"model": "Heston", "snapshots": ["Synthetic simulation data", "Imported user data"],
             "objectives": get_args(HestonCalibrationSettings.model_fields["objective"].annotation),
             "optimizers": get_args(HestonCalibrationSettings.model_fields["method"].annotation)},
            {"model": "SABR", "snapshots": ["Synthetic simulation data"]},
        ],
        "european_engine": ENGINE,
        "extensions": [
            {"name": "rates", "endpoint": "/api/rates/curve", "instruments": ["deposit", "swap"],
             "analytics": ["bond", "swap", "cap"], "cap_models": ["black", "normal"]},
            {"name": "fx", "endpoint": "/api/fx/options",
             "conventions": ["spot", "forward", "premium_adjusted_spot", "premium_adjusted_forward"]},
            {"name": "credit", "endpoint": "/api/credit/cds", "analytics": ["hazard_bootstrap", "cds", "cva"]},
            {"name": "schedule", "endpoint": "/api/rates/schedule",
             "calendars": ["weekends", "us_settlement", "target"],
             "conventions": ["following", "modified_following", "preceding", "modified_preceding", "unadjusted"],
             "day_counts": ["act360", "act365f", "thirty360", "thirty_e_360", "act_act_isda"]},
            {"name": "multicurve", "endpoint": "/api/rates/multicurve",
             "instruments": ["ois", "deposit", "fra", "swap"]},
            {"name": "fx_smile", "endpoint": "/api/fx/smile", "strangles": ["smile", "market"]},
            {"name": "exposure", "endpoint": "/api/credit/exposure", "products": ["fx_forward", "payer_swap"],
             "analytics": ["ee", "pfe", "epe", "effective_epe", "wrong_way_cva"]},
        ],
    }


def analytics_or_422(handler, spec):
    try:
        result = handler(spec)
        json.dumps(result, allow_nan=False)
    except (ValueError, OverflowError, ArithmeticError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return result


@app.post("/api/rates/curve")
def rates_curve(spec: CurveRequest):
    """Bootstrap a single curve and optionally value a bond, swap and cap on it."""
    return analytics_or_422(curve_analytics, spec)


@app.post("/api/fx/options")
def fx_options(spec: FXRequest):
    """Garman-Kohlhagen price, delta conventions, strikes from delta and ATM strikes."""
    return analytics_or_422(fx_analytics, spec)


@app.post("/api/rates/schedule")
def rates_schedule(spec: ScheduleRequest):
    """Dated schedule with business-day adjustment and accrual fractions."""
    return analytics_or_422(schedule_analytics, spec)


@app.post("/api/rates/multicurve")
def rates_multicurve(spec: MultiCurveRequest):
    """OIS discount curve and 3M projection curve with dual-curve swap valuation."""
    return analytics_or_422(multicurve_analytics, spec)


@app.post("/api/fx/smile")
def fx_smile(spec: SmileRequest):
    """Vanna-volga smile from ATM, 25-delta risk reversal and butterfly."""
    return analytics_or_422(smile_analytics, spec)


@app.post("/api/credit/exposure")
def credit_exposure(spec: ExposureRequest):
    """Monte Carlo exposure profile with independent and wrong-way CVA."""
    return analytics_or_422(exposure_analytics, spec)


@app.post("/api/credit/cds")
def credit_cds(spec: CreditRequest):
    """Bootstrap hazards from CDS spreads and optionally compute unilateral CVA."""
    return analytics_or_422(credit_analytics, spec)


@app.post("/api/run")
def run(spec:Run):
    start=perf_counter()
    market = load_market_or_404(spec.market_snapshot_id) if spec.market_snapshot_id is not None else None
    try:
        result=execute(spec.module,spec.settings,market)
        json.dumps(result,allow_nan=False)
    except (ValueError,OverflowError,ArithmeticError) as e:
        raise HTTPException(422,str(e)) from e
    engine = 'NumPy basket simulation' if spec.module == 'basket' else ENGINE
    if spec.module == "asian":
        engine = "SciPy scrambled Sobol"
    if spec.module == "calibration" and spec.settings.sabr_calibration is not None:
        engine = "Hagan lognormal SABR · SciPy least squares"
    if spec.module == "surface" and spec.settings.ssvi_quotes is not None:
        engine = "Gatheral–Jacquier SSVI · SciPy least squares"
    if spec.module == "hedging" and spec.settings.greek_hedge is not None:
        engine = "Heston QE-M paths · Black–Scholes quote Greeks"
    if spec.module == "hedging" and spec.settings.hedge_comparison is not None:
        engine = "Exact Merton paths · Paired hedge accounts"
    if spec.module == "risk" and spec.settings.multiasset_risk is not None:
        engine = "Correlated Gaussian shocks · Full portfolio revaluation"
    if spec.module == "risk" and spec.settings.risk_backtest is not None:
        engine = "Walk-forward full revaluation · EWMA"
    if spec.module == "scenario" and spec.settings.stress_matrix is not None:
        engine = "Black–Scholes revaluation · Bump-order attribution"
    if spec.module == "lookback":
        engine = "Extremum integration · NumPy simulation"
    if spec.module == "barrier":
        engine = "Gaussian reflection · NumPy simulation"
    if spec.module == "pricing" and spec.settings.exercise_style == "american":
        engine = "SciPy finite differences"
        if spec.settings.american_mc is not None:
            engine = "SciPy PDE · NumPy Monte Carlo"
    recorded_spec = spec.model_dump(exclude={"market_snapshot_id"} if market is None else None)
    return dict(spec=recorded_spec,result=result,engine=engine,version=app.version,seconds=perf_counter()-start)

def load_market_or_404(uid: str):
    result = load_snapshot(database_path(), uid)
    if result is None:
        raise HTTPException(404, "Unknown imported market snapshot")
    return result


def import_market_snapshot(body):
    try:
        snapshot = build_snapshot(ChainImport.model_validate_json(body))
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_input=False, include_context=False, include_url=False)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    store_snapshot(database_path(), snapshot)
    return snapshot


@app.post("/api/market-snapshots/import", status_code=201, openapi_extra={
    "requestBody": {"required": True, "content": {"application/json": {"schema": ChainImport.model_json_schema()}}}
})
async def import_market(request: Request):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_REQUEST_BYTES:
            raise HTTPException(413, "Market snapshot request exceeds 64 KiB")
        body.extend(chunk)
    return await run_in_threadpool(import_market_snapshot, body)


@app.get("/api/market-snapshots")
def market_catalog():
    return list_snapshots(database_path())


@app.get("/api/market-snapshots/{uid}")
def market_snapshot(uid: str):
    return load_market_or_404(uid)


@app.get("/api/market-snapshots/{uid}/parquet", response_class=Response, responses={
    200: {"content": {"application/vnd.apache.parquet": {}}},
    501: {"description": "The optional pyarrow dependency is not installed"}})
def market_snapshot_parquet(uid: str):
    """Export a stored chain as long-format Parquet with provenance in the schema metadata."""
    snapshot = load_market_or_404(uid)
    if not parquet_available():
        raise HTTPException(501, "Parquet export needs the optional pyarrow dependency: pip install .[parquet]")
    return Response(snapshot_to_parquet(snapshot), media_type="application/vnd.apache.parquet",
                    headers={"Content-Disposition": f'attachment; filename="{uid}.parquet"'})


def job_or_404(job: JobView | None):
    if job is None:
        raise HTTPException(404, "Unknown calculation job")
    return job


@app.post("/api/jobs", response_model=JobView, status_code=202)
def submit_job(spec: Run, request: Request):
    try:
        return request.app.state.jobs.submit(spec)
    except QueueFull as exc:
        raise HTTPException(429, "Calculation queue is full") from exc


@app.get("/api/jobs/{uid}", response_model=JobView)
def job_status(uid: str, request: Request):
    return job_or_404(request.app.state.jobs.get(uid))


@app.delete("/api/jobs/{uid}", response_model=JobView)
def cancel_job(uid: str, request: Request):
    return job_or_404(request.app.state.jobs.cancel(uid))


@app.get("/api/jobs/{uid}/events", response_class=StreamingResponse)
async def job_events(uid: str, request: Request):
    queue = request.app.state.jobs
    initial = job_or_404(await run_in_threadpool(queue.get, uid))

    async def events():
        job = initial
        last_status = None
        while not await request.is_disconnected():
            if job.status != last_status:
                yield f"event: job\ndata: {job.model_dump_json()}\n\n"
                last_status = job.status
            if job.status in TERMINAL:
                return
            await asyncio.sleep(0.25)
            job = await run_in_threadpool(queue.get, uid)

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.post("/api/experiments",status_code=201)
def save(spec:Run):
    payload=run(spec)
    uid=uuid.uuid4().hex
    now=datetime.now(timezone.utc).isoformat()
    with closing(db()) as con,con:
        con.execute("INSERT INTO experiments VALUES(?,?,?)",(uid,now,json.dumps(payload,allow_nan=False)))
    return dict(id=uid,created=now)

@app.get("/api/experiments")
def list_experiments():
    with closing(db()) as con:
        rows=con.execute("SELECT id,created,json_extract(payload,'$.spec.module') FROM experiments ORDER BY created DESC LIMIT 100")
        return [dict(id=i,created=d,module=m) for i,d,m in rows]

@app.get("/api/experiments/{uid}")
def restore(uid:str):
    with closing(db()) as con:
        row=con.execute("SELECT payload FROM experiments WHERE id=?",(uid,)).fetchone()
    if not row: raise HTTPException(404,"Unknown experiment")
    return json.loads(row[0])

@app.get("/api/benchmarks")
def benchmarks():
    path=ROOT/"benchmarks"/"results.json"
    if not path.exists(): raise HTTPException(404,"No measured benchmark artifact available")
    return json.loads(path.read_text())

if (ROOT/"frontend"/"dist").is_dir():
    app.mount("/",StaticFiles(directory=ROOT/"frontend"/"dist",html=True),name="workstation")

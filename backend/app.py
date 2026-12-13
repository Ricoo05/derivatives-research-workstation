from contextlib import closing
from datetime import datetime,timezone
import json,os,sqlite3,uuid
from pathlib import Path
from time import perf_counter
from fastapi import FastAPI,HTTPException
from fastapi.staticfiles import StaticFiles
from finos_core import ENGINE
from .schemas import Run
from .workflows import snapshot,execute

ROOT=Path(__file__).resolve().parents[1]
app=FastAPI(title="FINOS Core research workstation",version="0.1.2")
def db():
    path=Path(os.environ.get("FINOS_DB",ROOT/".local"/"experiments.db"))
    path.parent.mkdir(exist_ok=True,parents=True)
    con=sqlite3.connect(path,timeout=5)
    con.execute("CREATE TABLE IF NOT EXISTS experiments(id TEXT PRIMARY KEY,created TEXT NOT NULL,payload TEXT NOT NULL)")
    return con

@app.get("/api/snapshot")
def get_snapshot(): return snapshot()

@app.get("/api/health")
def health(): return dict(engine=ENGINE,version=app.version)

@app.post("/api/run")
def run(spec:Run):
    start=perf_counter()
    try:
        result=execute(spec.module,spec.settings)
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
    return dict(spec=spec.model_dump(),result=result,engine=engine,version=app.version,seconds=perf_counter()-start)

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

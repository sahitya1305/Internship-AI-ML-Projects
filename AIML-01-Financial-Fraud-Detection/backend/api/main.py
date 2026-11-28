"""FRAUDWATCH AI - FastAPI service.   Run: uvicorn backend.api.main:app --port 8000"""
from __future__ import annotations

import json
import logging
import secrets
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.database.db import CASE_STATUSES, Database
from backend.schemas.models import (BatchIn, CaseCreate, CasePatch, FeedbackIn, RetrainIn, StreamStart,
                                    TransactionIn)
from backend.services.retrain import RetrainManager
from backend.services.scoring import ModelNotReady, ScoringService
from backend.services.streaming import StreamSimulator
from src.config import API_KEY, DATASET_LABEL, DB_PATH, MODELS_DIR
from src.monitoring.drift import analyze_drift, evidently_report, load_reference, simulate_shift
from src.streaming.scenarios import DESCRIPTIONS, SCENARIOS, build_scenario

log = logging.getLogger("fraudwatch")
MAX_BODY = 2 * 1024 * 1024


class Ctx:
    svc: ScoringService | None = None
    sim: StreamSimulator | None = None
    retrain: RetrainManager | None = None


ctx = Ctx()


def init_context(db_path=None, models_dir=None):
    db = Database(db_path or DB_PATH)
    ctx.svc = ScoringService(db, models_dir)
    ctx.sim = StreamSimulator(ctx.svc)
    ctx.retrain = RetrainManager(ctx.svc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if ctx.svc is None:
        try:
            init_context()
        except ModelNotReady as exc:
            log.error("%s", exc)
    yield
    if ctx.sim:
        ctx.sim.stop()


app = FastAPI(title="FRAUDWATCH AI API", version="1.0.0", lifespan=lifespan,
              description="Real-time financial fraud detection (internship prototype - NOT a production banking system). "
                          f"Dataset: {DATASET_LABEL}.")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
                   allow_methods=["GET", "POST", "PATCH"], allow_headers=["*"])


@app.middleware("http")
async def limit_body(request: Request, call_next):
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > MAX_BODY:
        return JSONResponse({"detail": "Request body too large"}, status_code=413)
    return await call_next(request)


def auth(x_api_key: str | None = Header(None)):
    if API_KEY and not (x_api_key and secrets.compare_digest(x_api_key, API_KEY)):
        raise HTTPException(401, "Invalid or missing X-API-Key")


def svc() -> ScoringService:
    if ctx.svc is None:
        raise HTTPException(503, "Model not ready. Run `python run.py setup` (trains the model) and restart the API.")
    return ctx.svc


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("Unhandled error on %s", request.url.path)  # no payload logging
    return JSONResponse({"detail": "Internal server error"}, status_code=500)


# ----------------------------------------------------------------- basics
@app.get("/health", tags=["system"])
def health():
    ready = ctx.svc is not None
    out = {"status": "ok" if ready else "degraded", "model_loaded": ready, "database": str(DB_PATH.name), "dataset": DATASET_LABEL}
    if ready:
        out.update(model_version=ctx.svc.version, stream_running=ctx.sim.running)
    return out


@app.get("/api/overview", tags=["dashboard"], dependencies=[Depends(auth)])
def overview():
    o = svc().db.overview()
    o["stream"] = ctx.sim.status()
    o["model_version"] = ctx.svc.version
    return o


# ---------------------------------------------------------------- scoring
@app.post("/api/score", tags=["scoring"], dependencies=[Depends(auth)])
def score(tx: TransactionIn, persist: bool = Query(True, description="Store the transaction and update state")):
    t0 = time.perf_counter()
    res = svc().score(tx.to_dict(), persist=persist)
    res["api_latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    return res


@app.post("/api/score/batch", tags=["scoring"], dependencies=[Depends(auth)])
def score_batch(batch: BatchIn, persist: bool = True):
    t0 = time.perf_counter()
    rows = svc().score_batch([t.to_dict() for t in batch.transactions], persist=persist)
    return {"count": len(rows), "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2), "results": rows}


@app.get("/api/transactions", tags=["transactions"], dependencies=[Depends(auth)])
def transactions(limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0), risk_level: str | None = None,
                 customer_id: str | None = None, account_id: str | None = None, min_score: float | None = None,
                 order: str = Query("recent", pattern="^(recent|score|amount)$")):
    rows, total = svc().db.list_transactions(limit, offset, risk_level, customer_id, account_id, min_score, order)
    return {"total": total, "count": len(rows), "items": rows}


@app.get("/api/transactions/{transaction_id}", tags=["transactions"], dependencies=[Depends(auth)])
def transaction(transaction_id: str):
    t = svc().db.get_transaction(transaction_id)
    if not t:
        raise HTTPException(404, f"Transaction {transaction_id} not found")
    t["customer_history"] = ctx.svc.db.customer_history(t["customer_id"], 30)
    t["graph_neighbourhood"] = ctx.svc.graph.subgraph(account=t["account_id"], max_nodes=40)
    return t


@app.get("/api/alerts", tags=["alerts"], dependencies=[Depends(auth)])
def alerts(risk_level: str | None = Query(None, pattern="^(Medium|High|Critical)$"), status: str | None = None,
           limit: int = Query(100, ge=1, le=1000), order: str = Query("score", pattern="^(score|recent)$")):
    items = svc().db.list_alerts(risk_level, status, limit, order)
    return {"count": len(items), "items": items}


# ------------------------------------------------------------------ cases
@app.get("/api/cases", tags=["cases"], dependencies=[Depends(auth)])
def cases(status: str | None = Query(None)):
    if status and status not in CASE_STATUSES:
        raise HTTPException(422, f"status must be one of {CASE_STATUSES}")
    return {"items": svc().db.list_cases(status)}


@app.post("/api/cases", tags=["cases"], status_code=201, dependencies=[Depends(auth)])
def create_case(c: CaseCreate):
    if c.transaction_id and not svc().db.transaction_exists(c.transaction_id):
        raise HTTPException(404, f"Transaction {c.transaction_id} not found")
    return svc().db.create_case(c.title, c.transaction_id, c.priority, c.assignee, c.description)


@app.get("/api/cases/{case_id}", tags=["cases"], dependencies=[Depends(auth)])
def get_case(case_id: int):
    c = svc().db.get_case(case_id)
    if not c:
        raise HTTPException(404, "Case not found")
    return c


@app.patch("/api/cases/{case_id}", tags=["cases"], dependencies=[Depends(auth)])
def patch_case(case_id: int, p: CasePatch):
    c = svc().db.update_case(case_id, p.status, p.priority, p.assignee, p.description, p.note, p.author)
    if not c:
        raise HTTPException(404, "Case not found")
    return c


@app.post("/api/feedback", tags=["cases"], status_code=201, dependencies=[Depends(auth)])
def feedback(f: FeedbackIn):
    try:
        fid = svc().feedback(f.transaction_id, f.label, f.analyst, f.comment, f.case_id)
    except KeyError:
        raise HTTPException(404, f"Transaction {f.transaction_id} not found")
    return {"feedback_id": fid, "transaction_id": f.transaction_id, "label": f.label}


# ------------------------------------------------------------------ model
@app.get("/api/model/metrics", tags=["model"], dependencies=[Depends(auth)])
def model_metrics():
    p = MODELS_DIR / "metrics.json"
    if not p.exists():
        raise HTTPException(404, "metrics.json not found - train the model")
    return json.loads(p.read_text())


@app.get("/api/model/info", tags=["model"], dependencies=[Depends(auth)])
def model_info():
    return svc().model_info()


@app.post("/api/model/retrain", tags=["model"], dependencies=[Depends(auth)])
def retrain(r: RetrainIn):
    svc()
    if not r.confirm:
        raise HTTPException(400, "Retraining is a controlled action: send {\"confirm\": true}")
    return ctx.retrain.start()


@app.get("/api/model/retrain", tags=["model"], dependencies=[Depends(auth)])
def retrain_status():
    svc()
    return ctx.retrain.status()


# ------------------------------------------------------------- monitoring
def _current_frame(window: int) -> pd.DataFrame:
    return pd.DataFrame(svc().db.recent_features(window))


@app.get("/api/monitoring/drift", tags=["monitoring"], dependencies=[Depends(auth)])
def drift(window: int = Query(2000, ge=100, le=20000), save: bool = False, evidently: bool = False):
    cur = _current_frame(window)
    res = analyze_drift(load_reference(), cur)
    if res["status"] == "ok":
        if evidently:
            res["evidently"] = evidently_report(load_reference(), cur)
        if save:
            res["report_id"] = ctx.svc.db.save_monitoring(res["method"], res["drift_share"], res["severity"], res["recommendation"],
                                                          {k: v for k, v in res.items() if k != "features"})
    res["history"] = ctx.svc.db.monitoring_history(10)
    return res


@app.post("/api/monitoring/drift/simulate", tags=["monitoring"], dependencies=[Depends(auth)])
def drift_stress_test(window: int = 2000):
    """Drift stress test on an in-memory SHIFTED copy of recent data (not stored)."""
    cur = _current_frame(window)
    if len(cur) < 200:
        raise HTTPException(409, "Need at least 200 scored transactions")
    res = analyze_drift(load_reference(), simulate_shift(cur))
    res["note"] = "SIMULATED shift (amounts x3, more new devices, higher scores) - nothing was written to the database."
    return res


# ---------------------------------------------------------- feature store
@app.get("/api/features/customer/{customer_id}", tags=["features"], dependencies=[Depends(auth)])
def online_features(customer_id: str):
    from src.feature_store.store import LocalFeatureStore
    f = LocalFeatureStore(ctx.svc.db.path, ctx.svc.state).get_online_features(customer_id)
    if not f:
        raise HTTPException(404, "Customer has no history")
    return f


# ------------------------------------------------------------------ graph
@app.get("/api/graph", tags=["graph"], dependencies=[Depends(auth)])
def graph(account: str | None = None, ring_id: int | None = None, max_nodes: int = Query(70, ge=5, le=200)):
    g = svc().graph
    return {"method": "NetworkX heuristic (no trained GNN)", "summary": g.summary(), "rings": g.rings[:50],
            "mule_candidates": g.mule_candidates()[:20], "high_degree_devices": g.high_degree("device", 10),
            "subgraph": g.subgraph(account=account, ring_id=ring_id, max_nodes=max_nodes)}


# ----------------------------------------------------------------- stream
@app.get("/api/stream/status", tags=["stream"], dependencies=[Depends(auth)])
def stream_status():
    svc()
    return ctx.sim.status()


@app.post("/api/stream/start", tags=["stream"], dependencies=[Depends(auth)])
def stream_start(s: StreamStart | None = None):
    svc()
    s = s or StreamStart()
    return ctx.sim.start(s.speed, s.source)


@app.post("/api/stream/stop", tags=["stream"], dependencies=[Depends(auth)])
def stream_stop():
    svc()
    return ctx.sim.stop()


# ------------------------------------------------------------------- demo
@app.get("/api/demo/scenarios", tags=["demo"])
def demo_list():
    return {"scenarios": [{"name": n, "description": DESCRIPTIONS[n]} for n in SCENARIOS]}


@app.post("/api/demo/scenario/{name}", tags=["demo"], dependencies=[Depends(auth)])
def demo_run(name: str):
    if name not in SCENARIOS:
        raise HTTPException(404, f"Unknown scenario. Choose from {SCENARIOS}")
    s = svc()
    run_id = s.db.one("SELECT COUNT(*) AS n FROM transactions WHERE transaction_id LIKE ?", (f"DEMO-{name.upper()}-%-1",))["n"] + 1
    txs = build_scenario(name, s.state, run_id, s.graph)
    return {"scenario": name, "description": DESCRIPTIONS[name], "results": [s.score(t, source="demo") for t in txs]}

"""ScoringService: the single scoring path used by the API, the stream
simulator, the Kafka consumer, the demo scenarios and the tests."""
from __future__ import annotations

import json
import pickle
import threading
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

from backend.database.db import Database
from src.config import DB_PATH, MODELS_DIR, load_settings
from src.explainability.explain import build_reasons, contributions
from src.features.engineering import FEATURE_COLUMNS, FeatureState, to_epoch
from src.graph.store import GraphStore
from src.inference.risk import decision_for, hybrid_score, risk_level
from src.inference.rules import RuleEngine


class ModelNotReady(RuntimeError):
    pass


class ScoringService:
    def __init__(self, db: Database | None = None, models_dir: Path | None = None):
        self.db = db or Database(DB_PATH)
        self.models_dir = Path(models_dir or MODELS_DIR)
        self.lock = threading.RLock()
        self.bundle = None
        self.load_model()
        self.load_state()

    # --------------------------------------------------------------- loading
    def load_model(self):
        path = self.models_dir / "model.joblib"
        if not path.exists():
            raise ModelNotReady(f"No trained model at {path}. Run: python -m src.training.train")
        self.bundle = joblib.load(path)
        self.settings = load_settings()
        self.engine = RuleEngine(self.settings["rules"])
        self.version = self.bundle["version"]
        metrics_p = self.models_dir / "metrics.json"
        metrics = json.loads(metrics_p.read_text()) if metrics_p.exists() else {}
        self.db.register_model(self.version, self.bundle["model_name"],
                               metrics.get("models", {}).get(self.bundle["model_name"], {}).get("test", {}))

    def load_state(self):
        """Warm state (history to the end of validation) + replay of everything persisted in SQLite."""
        snap = self.models_dir / "warm_state.pkl"
        if not snap.exists():
            raise ModelNotReady("warm_state.pkl missing - run training first")
        with open(snap, "rb") as fh:
            s = pickle.load(fh)
        self.state, self.graph = s["state"], s["graph"]
        self.warm_rows, self.warm_last_ts = s["n_rows"], s["last_timestamp"]
        replayed = 0
        for r in self.db.q("SELECT * FROM transactions ORDER BY timestamp, ingested_at, transaction_id"):
            tx = {**r, "timestamp": to_epoch(r["timestamp"])}
            self.state.update(tx)
            self.graph.add_transaction(tx)
            replayed += 1
        for tid, lab in self.db.feedback_labels().items():
            if lab == 1:
                tx = self.db.get_transaction(tid)
                if tx:
                    self.graph.mark_fraud({tx["account_id"]} | ({tx["dest_account_id"]} if tx.get("dest_account_id") and tx["type"] == "TRANSFER" else set()))
        self.graph.refresh_rings()
        self.replayed = replayed

    def reload_model(self):
        with self.lock:
            self.load_model()

    # ----------------------------------------------------------------- score
    @staticmethod
    def normalise(tx: dict) -> dict:
        t = dict(tx)
        t["type"] = str(t["type"]).upper()
        t["channel"] = str(t.get("channel") or "MOBILE").upper()
        t["timestamp"] = to_epoch(t["timestamp"]) if t.get("timestamp") is not None else time.time()
        for k in ("card_id", "merchant_id", "dest_account_id", "device_id", "location"):
            t[k] = t.get(k) or ("UNKNOWN" if k in ("device_id", "location") else "")
        t["old_balance"] = float(t.get("old_balance") or 0.0)
        t["new_balance"] = float(t.get("new_balance") or 0.0)
        t["amount"] = float(t["amount"])
        return t

    def _predict(self, f: dict) -> float:
        x = np.array([[f[c] for c in self.bundle["feature_columns"]]], dtype=float)
        return float(self.bundle["model"].predict_proba(x)[0, 1])

    def score(self, tx: dict, persist: bool = True, source: str = "api") -> dict:
        tx = self.normalise(tx)
        with self.lock:
            if persist and self.db.transaction_exists(tx["transaction_id"]):
                existing = self.db.get_transaction(tx["transaction_id"])
                return {**self._public(existing), "duplicate": True}
            t0 = time.perf_counter()
            f = self.state.compute(tx)
            ml = self._predict(f)
            gr = self.graph.risk(tx)
            hits = self.engine.evaluate(f, tx, gr)
            rule_score = self.engine.score(hits)
            w, thr = self.settings["hybrid_weights"], self.settings["risk_thresholds"]
            final = hybrid_score(ml, gr["graph_risk"], rule_score, w)
            level = risk_level(final, thr)
            top, method = contributions(self.bundle, f)
            expl = {"reasons": build_reasons(top, f, hits, gr), "top_features": top, "method": method,
                    "weights": w, "thresholds": thr}
            latency = (time.perf_counter() - t0) * 1000
            pred = {"ml_probability": ml, "graph_risk": gr["graph_risk"], "rule_score": rule_score, "final_score": final,
                    "risk_level": level, "decision": decision_for(level), "rule_hits": hits, "graph": gr,
                    "features": f, "explanation": expl, "latency_ms": latency, "model_version": self.version}
            if persist:
                self.db.save_scored(tx, pred, source=source)
                self.state.update(tx)
                self.graph.add_transaction(tx)
                self.graph.maybe_refresh(500)
            return {**self._public({"transaction_id": tx["transaction_id"], **self._flatten(pred)}), "duplicate": False}

    @staticmethod
    def _flatten(p: dict) -> dict:
        return {"ml_prob": p["ml_probability"], "graph_risk": p["graph_risk"], "rule_score": p["rule_score"],
                "final_score": p["final_score"], "risk_level": p["risk_level"], "decision": p["decision"],
                "rules": p["rule_hits"], "graph": p["graph"], "features": p["features"], "explanation": p["explanation"],
                "latency_ms": p["latency_ms"], "model_version": p["model_version"]}

    @staticmethod
    def _public(row: dict) -> dict:
        return {"transaction_id": row["transaction_id"], "ml_probability": row["ml_prob"], "graph_risk": row["graph_risk"],
                "rule_score": row["rule_score"], "final_score": row["final_score"], "risk_level": row["risk_level"],
                "decision": row["decision"], "rule_hits": row.get("rules") or [], "graph": row.get("graph") or {},
                "features": row.get("features") or {}, "explanation": row.get("explanation") or {},
                "latency_ms": row["latency_ms"], "model_version": row["model_version"]}

    def score_batch(self, txs: list[dict], persist: bool = True, source: str = "api") -> list[dict]:
        return [self.score(t, persist=persist, source=source) for t in txs]

    # ------------------------------------------------------------------ info
    def feedback(self, transaction_id: str, label: str, analyst=None, comment=None, case_id=None) -> int:
        tx = self.db.get_transaction(transaction_id)
        if not tx:
            raise KeyError(transaction_id)
        fid = self.db.add_feedback(transaction_id, label, analyst, comment, case_id)
        if label == "fraud":
            with self.lock:
                self.graph.mark_fraud({tx["account_id"]} | ({tx["dest_account_id"]} if tx.get("dest_account_id") and tx["type"] == "TRANSFER" else set()))
        return fid

    def model_info(self) -> dict:
        meta = json.loads((self.models_dir / "model_metadata.json").read_text()) if (self.models_dir / "model_metadata.json").exists() else {}
        cfg = json.loads((self.models_dir / "model_config.json").read_text()) if (self.models_dir / "model_config.json").exists() else {}
        return {"active_version": self.version, "model_name": self.bundle["model_name"], "metadata": meta,
                "config": {k: v for k, v in cfg.items() if k != "feature_columns"}, "feature_columns": self.bundle["feature_columns"],
                "hybrid_weights": self.settings["hybrid_weights"], "risk_thresholds": self.settings["risk_thresholds"],
                "graph_method": "NetworkX heuristic (NO trained GNN)", "feature_store": "SQLite/Pandas local store (Feast NOT used at runtime)",
                "state": {"warm_rows": self.warm_rows, "replayed_from_db": self.replayed}}

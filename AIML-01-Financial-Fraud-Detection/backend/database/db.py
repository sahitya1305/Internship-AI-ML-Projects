"""SQLite persistence (WAL mode, parameterised queries only)."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
  transaction_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, customer_id TEXT NOT NULL, account_id TEXT NOT NULL,
  card_id TEXT, merchant_id TEXT, dest_account_id TEXT, type TEXT NOT NULL, amount REAL NOT NULL, channel TEXT,
  device_id TEXT, location TEXT, old_balance REAL, new_balance REAL, label INTEGER, fraud_scenario TEXT,
  source TEXT DEFAULT 'api', ingested_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS ix_tx_ts ON transactions(timestamp);
CREATE INDEX IF NOT EXISTS ix_tx_cust ON transactions(customer_id);
CREATE INDEX IF NOT EXISTS ix_tx_acct ON transactions(account_id);
CREATE TABLE IF NOT EXISTS predictions (
  transaction_id TEXT PRIMARY KEY REFERENCES transactions(transaction_id), ml_prob REAL, graph_risk REAL,
  rule_score REAL, final_score REAL, risk_level TEXT, decision TEXT, rules_json TEXT, graph_json TEXT,
  features_json TEXT, explanation_json TEXT, latency_ms REAL, model_version TEXT, scored_at TEXT,
  seq INTEGER);
CREATE INDEX IF NOT EXISTS ix_pred_level ON predictions(risk_level);
CREATE INDEX IF NOT EXISTS ix_pred_seq ON predictions(seq);
CREATE TABLE IF NOT EXISTS alerts (
  alert_id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id TEXT UNIQUE REFERENCES transactions(transaction_id),
  risk_level TEXT, final_score REAL, status TEXT DEFAULT 'open', summary TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS cases (
  case_id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id TEXT, title TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'New',
  priority TEXT NOT NULL DEFAULT 'Medium', assignee TEXT, description TEXT, created_at TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS case_notes (
  note_id INTEGER PRIMARY KEY AUTOINCREMENT, case_id INTEGER NOT NULL REFERENCES cases(case_id), author TEXT,
  note TEXT NOT NULL, created_at TEXT);
CREATE TABLE IF NOT EXISTS feedback (
  feedback_id INTEGER PRIMARY KEY AUTOINCREMENT, transaction_id TEXT NOT NULL, label TEXT NOT NULL, analyst TEXT,
  comment TEXT, case_id INTEGER, created_at TEXT);
CREATE TABLE IF NOT EXISTS model_info (
  id INTEGER PRIMARY KEY AUTOINCREMENT, version TEXT, model_name TEXT, metrics_json TEXT, registered_at TEXT, active INTEGER);
CREATE TABLE IF NOT EXISTS monitoring_reports (
  id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, method TEXT, drift_share REAL, severity TEXT,
  recommendation TEXT, report_json TEXT);
CREATE TABLE IF NOT EXISTS stream_state (key TEXT PRIMARY KEY, value TEXT);
"""
CASE_STATUSES = ["New", "Investigating", "Confirmed Fraud", "False Positive", "Closed"]
PRIORITIES = ["Low", "Medium", "High", "Critical"]
RISK_ORDER = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._wlock = threading.RLock()
        self.init()

    @contextmanager
    def conn(self):
        c = sqlite3.connect(str(self.path), timeout=30, check_same_thread=False)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        c.execute("PRAGMA foreign_keys=ON")
        try:
            yield c
            c.commit()
        except Exception:
            c.rollback()
            raise
        finally:
            c.close()

    def init(self):
        with self._wlock, self.conn() as c:
            c.executescript(SCHEMA)

    def q(self, sql: str, params: tuple = ()) -> list[dict]:
        with self.conn() as c:
            return [dict(r) for r in c.execute(sql, params).fetchall()]

    def one(self, sql: str, params: tuple = ()) -> dict | None:
        rows = self.q(sql, params)
        return rows[0] if rows else None

    def exec(self, sql: str, params: tuple = ()) -> int:
        with self._wlock, self.conn() as c:
            return c.execute(sql, params).lastrowid

    # ------------------------------------------------------------ transactions
    def transaction_exists(self, tid: str) -> bool:
        return self.one("SELECT 1 AS x FROM transactions WHERE transaction_id=?", (tid,)) is not None

    def save_scored(self, tx: dict, pred: dict, source: str = "api") -> bool:
        """Insert transaction + prediction (+ alert) atomically. Duplicate IDs are ignored (returns False)."""
        ts = tx["timestamp"]
        if not isinstance(ts, str):
            ts = datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M:%S")
        with self._wlock, self.conn() as c:
            cur = c.execute(
                "INSERT OR IGNORE INTO transactions(transaction_id,timestamp,customer_id,account_id,card_id,merchant_id,"
                "dest_account_id,type,amount,channel,device_id,location,old_balance,new_balance,label,fraud_scenario,source,ingested_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (tx["transaction_id"], ts, tx["customer_id"], tx["account_id"], tx.get("card_id", ""), tx.get("merchant_id", ""),
                 tx.get("dest_account_id", ""), tx["type"], float(tx["amount"]), tx.get("channel"), tx.get("device_id"),
                 tx.get("location"), tx.get("old_balance"), tx.get("new_balance"), tx.get("is_fraud"),
                 tx.get("fraud_scenario"), source, now()))
            if cur.rowcount == 0:
                return False
            seq = (c.execute("SELECT COALESCE(MAX(seq),0)+1 FROM predictions").fetchone()[0])
            c.execute(
                "INSERT INTO predictions(transaction_id,ml_prob,graph_risk,rule_score,final_score,risk_level,decision,rules_json,"
                "graph_json,features_json,explanation_json,latency_ms,model_version,scored_at,seq) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (tx["transaction_id"], pred["ml_probability"], pred["graph_risk"], pred["rule_score"], pred["final_score"],
                 pred["risk_level"], pred["decision"], json.dumps(pred["rule_hits"]), json.dumps(pred["graph"]),
                 json.dumps(pred["features"]), json.dumps(pred["explanation"]), pred["latency_ms"], pred["model_version"], now(), seq))
            if RISK_ORDER[pred["risk_level"]] >= 2:
                c.execute("INSERT OR IGNORE INTO alerts(transaction_id,risk_level,final_score,status,summary,created_at) VALUES (?,?,?,?,?,?)",
                          (tx["transaction_id"], pred["risk_level"], pred["final_score"], "open",
                           "; ".join(pred["explanation"].get("reasons", [])[:3]), now()))
        return True

    @staticmethod
    def _decode(row: dict) -> dict:
        for k in ("rules_json", "graph_json", "features_json", "explanation_json"):
            if k in row and row[k]:
                row[k[:-5]] = json.loads(row.pop(k))
            elif k in row:
                row[k[:-5]] = None
                row.pop(k)
        return row

    def get_transaction(self, tid: str) -> dict | None:
        row = self.one("SELECT t.*, p.ml_prob, p.graph_risk, p.rule_score, p.final_score, p.risk_level, p.decision, p.rules_json,"
                       " p.graph_json, p.features_json, p.explanation_json, p.latency_ms, p.model_version, p.scored_at"
                       " FROM transactions t LEFT JOIN predictions p USING(transaction_id) WHERE t.transaction_id=?", (tid,))
        return self._decode(row) if row else None

    def list_transactions(self, limit=100, offset=0, risk_level=None, customer_id=None, account_id=None,
                          min_score=None, order="recent") -> tuple[list[dict], int]:
        where, params = ["1=1"], []
        for col, val in (("p.risk_level", risk_level), ("t.customer_id", customer_id), ("t.account_id", account_id)):
            if val:
                where.append(f"{col}=?")
                params.append(val)
        if min_score is not None:
            where.append("p.final_score>=?")
            params.append(min_score)
        w = " AND ".join(where)
        orders = {"recent": "p.seq DESC", "score": "p.final_score DESC", "amount": "t.amount DESC"}
        total = self.one(f"SELECT COUNT(*) AS n FROM transactions t LEFT JOIN predictions p USING(transaction_id) WHERE {w}", tuple(params))["n"]
        rows = self.q("SELECT t.transaction_id,t.timestamp,t.customer_id,t.account_id,t.merchant_id,t.dest_account_id,t.type,t.amount,"
                      "t.channel,t.device_id,t.location,t.label,t.fraud_scenario,t.source,p.ml_prob,p.graph_risk,p.rule_score,p.final_score,"
                      "p.risk_level,p.decision,p.latency_ms,p.seq FROM transactions t LEFT JOIN predictions p USING(transaction_id)"
                      f" WHERE {w} ORDER BY {orders.get(order, orders['recent'])} LIMIT ? OFFSET ?", tuple(params) + (limit, offset))
        return rows, total

    def customer_history(self, customer_id: str, limit=50) -> list[dict]:
        return self.q("SELECT t.transaction_id,t.timestamp,t.type,t.amount,t.device_id,t.location,t.dest_account_id,p.final_score,p.risk_level"
                      " FROM transactions t LEFT JOIN predictions p USING(transaction_id) WHERE t.customer_id=? ORDER BY t.timestamp DESC LIMIT ?",
                      (customer_id, limit))

    # ------------------------------------------------------------------ alerts
    def list_alerts(self, risk_level=None, status=None, limit=100, order="score") -> list[dict]:
        where, params = ["1=1"], []
        if risk_level:
            where.append("a.risk_level=?"); params.append(risk_level)
        if status:
            where.append("a.status=?"); params.append(status)
        ob = {"score": "a.final_score DESC", "recent": "a.alert_id DESC"}.get(order, "a.final_score DESC")
        rows = self.q("SELECT a.alert_id,a.transaction_id,a.risk_level,a.final_score,a.status,a.summary,a.created_at,t.timestamp,t.customer_id,"
                      "t.account_id,t.type,t.amount,t.label,p.ml_prob,p.graph_risk,p.rule_score,p.decision,p.rules_json,p.explanation_json"
                      " FROM alerts a JOIN transactions t USING(transaction_id) JOIN predictions p USING(transaction_id)"
                      f" WHERE {' AND '.join(where)} ORDER BY {ob} LIMIT ?", tuple(params) + (limit,))
        return [self._decode(r) for r in rows]

    def set_alert_status(self, tid: str, status: str):
        self.exec("UPDATE alerts SET status=? WHERE transaction_id=?", (status, tid))

    # ------------------------------------------------------------------- cases
    def create_case(self, title, transaction_id=None, priority="Medium", assignee=None, description=None) -> dict:
        ts = now()
        cid = self.exec("INSERT INTO cases(transaction_id,title,status,priority,assignee,description,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?)",
                        (transaction_id, title, "New", priority, assignee, description, ts, ts))
        if transaction_id:
            self.set_alert_status(transaction_id, "case_opened")
        return self.get_case(cid)

    def get_case(self, case_id: int) -> dict | None:
        c = self.one("SELECT * FROM cases WHERE case_id=?", (case_id,))
        if c:
            c["notes"] = self.q("SELECT note_id,author,note,created_at FROM case_notes WHERE case_id=? ORDER BY note_id", (case_id,))
            c["feedback"] = self.q("SELECT label,analyst,comment,created_at FROM feedback WHERE case_id=? ORDER BY feedback_id", (case_id,))
        return c

    def list_cases(self, status=None, limit=200) -> list[dict]:
        if status:
            return self.q("SELECT * FROM cases WHERE status=? ORDER BY updated_at DESC, case_id DESC LIMIT ?", (status, limit))
        return self.q("SELECT * FROM cases ORDER BY updated_at DESC, case_id DESC LIMIT ?", (limit,))

    def update_case(self, case_id: int, status=None, priority=None, assignee=None, description=None, note=None, author=None) -> dict | None:
        if not self.one("SELECT 1 AS x FROM cases WHERE case_id=?", (case_id,)):
            return None
        sets, params = ["updated_at=?"], [now()]
        for col, val in (("status", status), ("priority", priority), ("assignee", assignee), ("description", description)):
            if val is not None:
                sets.append(f"{col}=?"); params.append(val)
        with self._wlock, self.conn() as c:
            c.execute(f"UPDATE cases SET {', '.join(sets)} WHERE case_id=?", tuple(params) + (case_id,))
            if note:
                c.execute("INSERT INTO case_notes(case_id,author,note,created_at) VALUES (?,?,?,?)", (case_id, author or "analyst", note, now()))
        return self.get_case(case_id)

    # ---------------------------------------------------------------- feedback
    def add_feedback(self, transaction_id, label, analyst=None, comment=None, case_id=None) -> int:
        fid = self.exec("INSERT INTO feedback(transaction_id,label,analyst,comment,case_id,created_at) VALUES (?,?,?,?,?,?)",
                        (transaction_id, label, analyst, comment, case_id, now()))
        self.set_alert_status(transaction_id, "confirmed_fraud" if label == "fraud" else "false_positive")
        return fid

    def feedback_labels(self) -> dict[str, int]:
        rows = self.q("SELECT transaction_id,label FROM feedback ORDER BY feedback_id")
        return {r["transaction_id"]: int(r["label"] == "fraud") for r in rows}

    # ---------------------------------------------------------- state / models
    def set_state(self, key: str, value) -> None:
        self.exec("INSERT INTO stream_state(key,value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, json.dumps(value)))

    def get_state(self, key: str, default=None):
        r = self.one("SELECT value FROM stream_state WHERE key=?", (key,))
        return json.loads(r["value"]) if r else default

    def register_model(self, version, model_name, metrics: dict):
        if self.one("SELECT 1 AS x FROM model_info WHERE version=?", (version,)):
            return
        with self._wlock, self.conn() as c:
            c.execute("UPDATE model_info SET active=0")
            c.execute("INSERT INTO model_info(version,model_name,metrics_json,registered_at,active) VALUES (?,?,?,?,1)",
                      (version, model_name, json.dumps(metrics), now()))

    def save_monitoring(self, method, drift_share, severity, recommendation, report: dict) -> int:
        return self.exec("INSERT INTO monitoring_reports(created_at,method,drift_share,severity,recommendation,report_json) VALUES (?,?,?,?,?,?)",
                         (now(), method, drift_share, severity, recommendation, json.dumps(report, default=str)))

    def monitoring_history(self, limit=20) -> list[dict]:
        return self.q("SELECT id,created_at,method,drift_share,severity,recommendation FROM monitoring_reports ORDER BY id DESC LIMIT ?", (limit,))

    def recent_features(self, n=2000) -> list[dict]:
        rows = self.q("SELECT features_json, ml_prob, final_score, risk_level, t.label FROM predictions p JOIN transactions t USING(transaction_id)"
                      " ORDER BY p.seq DESC LIMIT ?", (n,))
        out = []
        for r in rows:
            d = json.loads(r["features_json"])
            d.update(ml_prob=r["ml_prob"], final_score=r["final_score"], risk_level=r["risk_level"], label=r["label"])
            out.append(d)
        return out

    # ---------------------------------------------------------------- overview
    def overview(self) -> dict:
        tot = self.one("SELECT COUNT(*) AS n, AVG(p.final_score) AS avg_score, AVG(p.latency_ms) AS avg_lat,"
                       " SUM(CASE WHEN p.risk_level IN ('High','Critical') THEN 1 ELSE 0 END) AS flagged,"
                       " SUM(CASE WHEN p.risk_level='Critical' THEN 1 ELSE 0 END) AS critical,"
                       " SUM(CASE WHEN t.label=1 THEN 1 ELSE 0 END) AS actual_fraud,"
                       " SUM(CASE WHEN t.label=1 THEN t.amount ELSE 0 END) AS fraud_amount,"
                       " SUM(CASE WHEN t.label=1 AND p.risk_level IN ('High','Critical') THEN t.amount ELSE 0 END) AS prevented,"
                       " SUM(CASE WHEN t.label=1 AND p.risk_level IN ('High','Critical') THEN 1 ELSE 0 END) AS caught,"
                       " SUM(CASE WHEN t.label=1 THEN 1 ELSE 0 END) AS labelled_fraud"
                       " FROM transactions t JOIN predictions p USING(transaction_id)")
        lat = [r["latency_ms"] for r in self.q("SELECT latency_ms FROM predictions WHERE latency_ms IS NOT NULL ORDER BY seq DESC LIMIT 2000")]
        lat.sort()
        n = tot["n"] or 0
        return {
            "total_transactions": n,
            "flagged_transactions": int(tot["flagged"] or 0),
            "critical_transactions": int(tot["critical"] or 0),
            "actual_fraud_transactions": int(tot["actual_fraud"] or 0),
            "fraud_rate": (tot["actual_fraud"] or 0) / n if n else 0.0,
            "fraud_amount": float(tot["fraud_amount"] or 0.0),
            "avg_risk_score": float(tot["avg_score"] or 0.0),
            "avg_latency_ms": float(tot["avg_lat"]) if tot["avg_lat"] is not None else None,
            "p95_latency_ms": lat[int(0.95 * (len(lat) - 1))] if lat else None,
            "frauds_caught": int(tot["caught"] or 0),
            "estimated_prevented_loss": float(tot["prevented"] or 0.0),
            "prevented_loss_assumption": "Sum of amounts of ground-truth-fraud transactions (synthetic labels) scored High/Critical, assuming "
                                         "every such transaction would have been blocked/held. An illustrative upper bound, not a financial forecast.",
            "open_alerts": self.one("SELECT COUNT(*) AS n FROM alerts WHERE status='open'")["n"],
            "open_cases": self.one("SELECT COUNT(*) AS n FROM cases WHERE status IN ('New','Investigating')")["n"],
            "risk_distribution": {r["risk_level"]: r["n"] for r in self.q("SELECT risk_level, COUNT(*) AS n FROM predictions GROUP BY risk_level")},
            "by_type": self.q("SELECT t.type, COUNT(*) AS transactions, SUM(CASE WHEN t.label=1 THEN 1 ELSE 0 END) AS fraud,"
                              " SUM(CASE WHEN p.risk_level IN ('High','Critical') THEN 1 ELSE 0 END) AS flagged FROM transactions t JOIN predictions p USING(transaction_id) GROUP BY t.type"),
            "timeseries": self.q("SELECT strftime('%Y-%m-%d %H:00', t.timestamp) AS bucket, COUNT(*) AS transactions, SUM(t.amount) AS volume,"
                                 " SUM(CASE WHEN t.label=1 THEN 1 ELSE 0 END) AS fraud, SUM(CASE WHEN p.risk_level IN ('High','Critical') THEN 1 ELSE 0 END) AS flagged"
                                 " FROM transactions t JOIN predictions p USING(transaction_id) GROUP BY bucket ORDER BY bucket"),
        }

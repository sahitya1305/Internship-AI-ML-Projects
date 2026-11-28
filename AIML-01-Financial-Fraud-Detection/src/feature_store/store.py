"""Local feature store (SQLite + Pandas) - the working fallback used instead of Feast.

* offline store : features of every scored transaction (`predictions.features_json`) plus optional bulk
                  materialisation into a dedicated SQLite table (`offline_features`)
* online store  : live per-customer / per-device behavioural state held by FeatureState
* the same entity/feature-view vocabulary as feast_repo/ (which is UNVERIFIED and not used at runtime)
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

from src.features.engineering import FEATURE_COLUMNS

ENTITIES = {"customer_id": "Customer", "account_id": "Account", "device_id": "Device", "merchant_id": "Merchant"}
FEATURE_VIEWS = {
    "transaction_features": [c for c in FEATURE_COLUMNS if c.startswith(("amount", "log_", "hour", "day_", "is_", "type", "channel", "balance"))],
    "customer_behaviour": ["cust_txn_count", "cust_avg_amount", "cust_std_amount", "txn_1m", "txn_5m", "txn_1h", "amount_sum_1h", "secs_since_prev"],
    "device_location": ["new_device", "device_change", "new_location", "location_change", "device_shared_accounts"],
    "destination_activity": ["is_new_dest", "dest_repeat_count", "dest_in_count", "dest_distinct_senders", "merchant_txn_count", "near_limit_1h"],
}


class LocalFeatureStore:
    def __init__(self, db_path: str | Path, state=None):
        self.path, self.state = Path(db_path), state
        with sqlite3.connect(self.path) as c:
            c.execute("CREATE TABLE IF NOT EXISTS offline_features (transaction_id TEXT PRIMARY KEY, customer_id TEXT, event_ts REAL, "
                      + ", ".join(f"{col} REAL" for col in FEATURE_COLUMNS) + ")")

    # ---- offline
    def materialize(self, frame: pd.DataFrame, ids: pd.Series, customers: pd.Series, ts: pd.Series) -> int:
        out = frame[FEATURE_COLUMNS].copy()
        out.insert(0, "event_ts", ts.values)
        out.insert(0, "customer_id", customers.values)
        out.insert(0, "transaction_id", ids.values)
        with sqlite3.connect(self.path) as c:
            c.execute("DELETE FROM offline_features WHERE transaction_id IN (%s)" % ",".join("?" * min(len(out), 900)), list(out.transaction_id[:900]))
            out.to_sql("offline_features", c, if_exists="append", index=False)
        return len(out)

    def get_historical_features(self, transaction_ids: list[str], views: list[str] | None = None) -> pd.DataFrame:
        cols = FEATURE_COLUMNS if not views else [c for v in views for c in FEATURE_VIEWS[v]]
        if not transaction_ids:
            return pd.DataFrame(columns=["transaction_id", *cols])
        q = f"SELECT transaction_id, {', '.join(cols)} FROM offline_features WHERE transaction_id IN ({','.join('?' * len(transaction_ids))})"
        with sqlite3.connect(self.path) as c:
            return pd.read_sql_query(q, c, params=list(transaction_ids))

    # ---- online
    def get_online_features(self, customer_id: str) -> dict:
        s = self.state
        if s is None or customer_id not in s.n:
            return {}
        n = s.n[customer_id]
        avg = s.sum[customer_id] / n
        return {"customer_id": customer_id, "cust_txn_count": n, "cust_avg_amount": avg,
                "cust_std_amount": max(s.sumsq[customer_id] / n - avg * avg, 0.0) ** 0.5,
                "known_devices": sorted(s.devices.get(customer_id, ())), "known_locations": sorted(s.locs.get(customer_id, ())),
                "last_device": s.last_device.get(customer_id), "last_location": s.last_loc.get(customer_id),
                "feature_views": list(FEATURE_VIEWS), "backend": "local SQLite/Pandas store (Feast not used)"}

    @staticmethod
    def from_prediction_rows(rows: list[dict]) -> pd.DataFrame:
        return pd.DataFrame([{"transaction_id": r["transaction_id"], **json.loads(r["features_json"])} for r in rows])

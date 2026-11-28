"""Central configuration: paths, environment variables and tunable settings."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:  # optional
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:  # pragma: no cover
    pass


def env(name: str, default: str) -> str:
    return os.environ.get(name, default)


DATA_DIR = ROOT / "datasets"
RAW_DIR = DATA_DIR / "raw"
SYN_DIR = DATA_DIR / "synthetic"
PROC_DIR = DATA_DIR / "processed"
MODELS_DIR = Path(env("FRAUDWATCH_MODELS_DIR", str(ROOT / "models")))
REPORTS_DIR = ROOT / "reports"
DB_PATH = Path(env("FRAUDWATCH_DB_PATH", str(ROOT / "data" / "fraudwatch.db")))
DATASET_PATH = Path(env("FRAUDWATCH_DATASET", str(SYN_DIR / "transactions.csv")))
SETTINGS_PATH = ROOT / "config" / "settings.json"
API_HOST = env("FRAUDWATCH_API_HOST", "127.0.0.1")
API_PORT = int(env("FRAUDWATCH_API_PORT", "8000"))
API_URL = env("FRAUDWATCH_API_URL", f"http://{API_HOST}:{API_PORT}")
API_KEY = env("FRAUDWATCH_API_KEY", "")  # empty => auth disabled (local dev)
MAX_UPLOAD_MB = int(env("FRAUDWATCH_MAX_UPLOAD_MB", "20"))
KAFKA_BOOTSTRAP = env("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
KAFKA_TX_TOPIC = env("KAFKA_TRANSACTIONS_TOPIC", "transactions")
KAFKA_ALERT_TOPIC = env("KAFKA_ALERTS_TOPIC", "fraud-alerts")

DATASET_LABEL = "SYNTHETIC (locally generated, not real banking data)"

DEFAULT_SETTINGS = {
    # hybrid score = w_ml*ML(0-100) + w_graph*graph(0-100) + w_rules*rules(0-100)
    "hybrid_weights": {"ml": 0.80, "graph": 0.05, "rules": 0.15},
    # risk-level cut-offs on the final 0-100 score (training writes data-driven
    # recommendations into models/model_config.json; settings.json overrides)
    "risk_thresholds": {"medium": 25.0, "high": 45.0, "critical": 70.0},
    "rules": {
        "large_amount": {"enabled": True, "threshold": 5000, "points": 25},
        "amount_vs_average": {"enabled": True, "ratio": 5.0, "min_history": 3, "points": 25},
        "rapid_transactions": {"enabled": True, "count_5m": 4, "count_1m": 3, "points": 28},
        "new_device": {"enabled": True, "min_history": 3, "points": 20},
        "new_location": {"enabled": True, "min_history": 3, "points": 20},
        "account_takeover_combo": {"enabled": True, "points": 20},
        "suspicious_time": {"enabled": True, "start_hour": 0, "end_hour": 5, "min_ratio": 2.0, "points": 15},
        "shared_device": {"enabled": True, "min_accounts": 3, "points": 25},
        "mule_destination": {"enabled": True, "min_senders": 8, "points": 25},
        "structuring": {"enabled": True, "count_1h": 3, "points": 30},
        "balance_drain": {"enabled": True, "ratio": 0.8, "points": 20},
        "repeated_transfers": {"enabled": True, "count": 3, "points": 10},
        "graph_fraud_link": {"enabled": True, "points": 30},
    },
}


def _merge(base: dict, over: dict) -> dict:
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_settings() -> dict:
    """defaults < models/model_config.json recommendations < config/settings.json."""
    s = copy.deepcopy(DEFAULT_SETTINGS)
    mc = MODELS_DIR / "model_config.json"
    if mc.exists():
        try:
            rec = json.loads(mc.read_text()).get("recommended_settings", {})
            _merge(s, rec)
        except Exception:
            pass
    if SETTINGS_PATH.exists():
        try:
            _merge(s, json.loads(SETTINGS_PATH.read_text()))
        except Exception:
            pass
    return s

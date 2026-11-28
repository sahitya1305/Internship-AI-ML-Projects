"""Dataset loading, validation and column mapping (supports user CSV uploads)."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from src.config import DATASET_PATH, MAX_UPLOAD_MB

REQUIRED = ["transaction_id", "timestamp", "customer_id", "account_id", "type", "amount"]
OPTIONAL_DEFAULTS = {
    "card_id": "", "merchant_id": "", "dest_account_id": "", "channel": "MOBILE", "device_id": "UNKNOWN",
    "location": "UNKNOWN", "old_balance": 0.0, "new_balance": 0.0, "is_fraud": 0, "fraud_scenario": "UNKNOWN",
}
VALID_TYPES = {"PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"}
MAX_UPLOAD_ROWS = 300_000


class DatasetError(ValueError):
    pass


def validate_frame(df: pd.DataFrame) -> dict:
    """Return a validation report; raise DatasetError for blocking problems."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise DatasetError(f"Missing required columns: {missing}")
    report = {"rows": len(df), "warnings": []}
    amt = pd.to_numeric(df["amount"], errors="coerce")
    if amt.isna().any():
        raise DatasetError("Column 'amount' contains non-numeric values")
    if (amt <= 0).any():
        report["warnings"].append(f"{int((amt <= 0).sum())} rows have non-positive amount")
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    if ts.isna().any():
        raise DatasetError("Column 'timestamp' contains unparseable values")
    bad_types = set(df["type"].astype(str).str.upper()) - VALID_TYPES
    if bad_types:
        report["warnings"].append(f"Unknown transaction types: {sorted(bad_types)[:5]}")
    dup = int(df["transaction_id"].duplicated().sum())
    if dup:
        report["warnings"].append(f"{dup} duplicate transaction_id values")
    return report


def normalise_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Fill optional columns, coerce dtypes and sort chronologically."""
    df = df.copy()
    for c, default in OPTIONAL_DEFAULTS.items():
        if c not in df.columns:
            df[c] = default
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["amount"] = pd.to_numeric(df["amount"])
    df["type"] = df["type"].astype(str).str.upper()
    for c in ("merchant_id", "dest_account_id", "card_id", "device_id", "location", "channel"):
        df[c] = df[c].fillna("").astype(str)
    df["is_fraud"] = pd.to_numeric(df["is_fraud"], errors="coerce").fillna(0).astype(int)
    return df.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)


def load_dataset(path: str | Path | None = None, validate: bool = True) -> pd.DataFrame:
    path = Path(path or DATASET_PATH)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Run: python -m src.data.generate")
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    if validate:
        validate_frame(df)
    return normalise_frame(df)


def read_uploaded_csv(raw: bytes) -> pd.DataFrame:
    """Safely parse an uploaded CSV (size/row limits, no code execution)."""
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise DatasetError(f"File exceeds the {MAX_UPLOAD_MB} MB upload limit")
    try:
        df = pd.read_csv(io.BytesIO(raw), nrows=MAX_UPLOAD_ROWS + 1, low_memory=False)
    except Exception as exc:
        raise DatasetError(f"Could not parse CSV: {exc}") from exc
    if len(df) > MAX_UPLOAD_ROWS:
        raise DatasetError(f"CSV has more than {MAX_UPLOAD_ROWS:,} rows")
    return df


def apply_column_mapping(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """mapping: {canonical_name: uploaded_column_name}."""
    rename = {src: dst for dst, src in mapping.items() if src and src in df.columns}
    return df.rename(columns=rename)


def guess_mapping(columns: list[str]) -> dict[str, str]:
    """Heuristic auto-mapping for common PaySim / generic column names."""
    aliases = {
        "transaction_id": ["transaction_id", "txn_id", "id", "transactionid"],
        "timestamp": ["timestamp", "time", "datetime", "date", "step", "transactiondt"],
        "customer_id": ["customer_id", "nameorig", "customer", "user_id"],
        "account_id": ["account_id", "nameorig", "account"],
        "dest_account_id": ["dest_account_id", "namedest", "destination"],
        "type": ["type", "transaction_type", "trans_type"],
        "amount": ["amount", "amt", "transactionamt", "value"],
        "old_balance": ["old_balance", "oldbalanceorg"],
        "new_balance": ["new_balance", "newbalanceorig"],
        "is_fraud": ["is_fraud", "isfraud", "class", "fraud", "label"],
    }
    low = {c.lower(): c for c in columns}
    return {k: next((low[a] for a in al if a in low), "") for k, al in aliases.items()}

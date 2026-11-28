"""Leakage-free, stateful feature engineering.

The SAME `FeatureState` class is used for training (sequential replay of the
history) and for real-time inference (one transaction at a time). Features for a
transaction are computed from state built ONLY from strictly earlier
transactions (`compute`), and the state is updated afterwards (`update`).
Fraud labels are never used as features.
"""
from __future__ import annotations

import math
from collections import deque
from datetime import datetime

import pandas as pd

TYPE_CODES = {"PAYMENT": 0, "TRANSFER": 1, "CASH_OUT": 2, "CASH_IN": 3, "DEBIT": 4}
CHANNEL_CODES = {"POS": 0, "WEB": 1, "MOBILE": 2, "ATM": 3}
NEAR_LIMIT_LOW, NEAR_LIMIT_HIGH = 9000.0, 10000.0  # just under a typical reporting limit

FEATURE_COLUMNS = [
    "amount", "log_amount", "hour", "day_of_week", "is_night", "is_weekend", "type_code", "channel_code",
    "cust_txn_count", "txn_1m", "txn_5m", "txn_1h", "amount_sum_1h", "cust_avg_amount", "cust_std_amount",
    "amount_ratio_to_avg", "amount_zscore", "amount_deviation", "secs_since_prev",
    "new_device", "device_change", "new_location", "location_change", "device_shared_accounts",
    "balance_ratio", "balance_drained", "is_new_dest", "dest_repeat_count", "dest_in_count",
    "dest_distinct_senders", "merchant_txn_count", "near_limit_1h",
]
MAX_GAP = 30 * 24 * 3600.0


def to_epoch(ts) -> float:
    if isinstance(ts, (int, float)):
        return float(ts)
    if isinstance(ts, str):
        ts = pd.Timestamp(ts).to_pydatetime()
    if isinstance(ts, pd.Timestamp):
        ts = ts.to_pydatetime()
    if isinstance(ts, datetime):
        return ts.replace(tzinfo=None).timestamp() if ts.tzinfo is None else ts.timestamp()
    raise TypeError(f"Unsupported timestamp: {ts!r}")


def _dt(ts_epoch: float) -> datetime:
    return datetime.fromtimestamp(ts_epoch)


class FeatureState:
    """Per-customer / per-device / per-destination behavioural state."""

    def __init__(self):
        self.hist: dict[str, deque] = {}          # customer -> deque[(ts, amount)]
        self.n: dict[str, int] = {}
        self.sum: dict[str, float] = {}
        self.sumsq: dict[str, float] = {}
        self.last_ts: dict[str, float] = {}
        self.last_device: dict[str, str] = {}
        self.last_loc: dict[str, str] = {}
        self.devices: dict[str, set] = {}
        self.locs: dict[str, set] = {}
        self.dests: dict[str, dict] = {}          # customer -> {dest: count}
        self.merchant_n: dict[str, int] = {}
        self.dest_in: dict[str, int] = {}
        self.dest_senders: dict[str, set] = {}
        self.device_accounts: dict[str, set] = {}
        self.last_time_seen = 0.0

    # ------------------------------------------------------------------ compute
    def compute(self, tx: dict) -> dict:
        """Feature vector for `tx` using only previously seen transactions."""
        cust, acct = tx["customer_id"], tx["account_id"]
        ts = to_epoch(tx["timestamp"])
        amount = float(tx["amount"])
        dt = _dt(ts)
        dev, loc = tx.get("device_id") or "UNKNOWN", tx.get("location") or "UNKNOWN"
        dest, merch = tx.get("dest_account_id") or "", tx.get("merchant_id") or ""
        typ = str(tx.get("type", "PAYMENT")).upper()

        h = self.hist.get(cust)
        n1 = n5 = n60 = 0
        s60 = 0.0
        near = 0
        if h:
            for t, a in reversed(h):
                gap = ts - t
                if gap > 3600:
                    break
                if gap < 0:
                    continue
                n60 += 1
                s60 += a
                near += NEAR_LIMIT_LOW <= a < NEAR_LIMIT_HIGH
                if gap <= 300:
                    n5 += 1
                if gap <= 60:
                    n1 += 1
        cnt = self.n.get(cust, 0)
        avg = self.sum[cust] / cnt if cnt else amount
        var = self.sumsq[cust] / cnt - avg * avg if cnt else 0.0
        std = math.sqrt(var) if var > 0 else 0.0
        prev_dev, prev_loc = self.last_device.get(cust), self.last_loc.get(cust)
        known_devs, known_locs = self.devices.get(cust, set()), self.locs.get(cust, set())
        dev_given, loc_given = dev != "UNKNOWN", loc != "UNKNOWN"  # missing values are not "new"
        gap_prev = min(max(ts - self.last_ts[cust], 0.0), MAX_GAP) if cust in self.last_ts else MAX_GAP
        old_bal = float(tx.get("old_balance") or 0.0)
        new_bal = float(tx.get("new_balance") or 0.0)
        accts_on_dev = set(self.device_accounts.get(dev, ())) | {acct}
        cust_dests = self.dests.get(cust, {})
        is_dest_txn = bool(dest) and typ == "TRANSFER"
        return {
            "amount": amount,
            "log_amount": math.log1p(amount),
            "hour": dt.hour,
            "day_of_week": dt.weekday(),
            "is_night": int(dt.hour < 6),
            "is_weekend": int(dt.weekday() >= 5),
            "type_code": TYPE_CODES.get(typ, 0),
            "channel_code": CHANNEL_CODES.get(str(tx.get("channel", "MOBILE")).upper(), 2),
            "cust_txn_count": cnt,
            "txn_1m": n1, "txn_5m": n5, "txn_1h": n60, "amount_sum_1h": s60,
            "cust_avg_amount": avg,
            "cust_std_amount": std,
            "amount_ratio_to_avg": amount / avg if avg > 0 else 1.0,
            "amount_zscore": (amount - avg) / std if std > 1e-9 else 0.0,
            "amount_deviation": amount - avg,
            "secs_since_prev": gap_prev,
            "new_device": int(dev_given and cnt > 0 and dev not in known_devs),
            "device_change": int(dev_given and prev_dev is not None and dev != prev_dev),
            "new_location": int(loc_given and cnt > 0 and loc not in known_locs),
            "location_change": int(loc_given and prev_loc is not None and loc != prev_loc),
            "device_shared_accounts": len(accts_on_dev),
            "balance_ratio": min(amount / old_bal, 5.0) if old_bal > 0 and typ != "CASH_IN" else 0.0,
            "balance_drained": int(typ != "CASH_IN" and old_bal > 0 and new_bal <= 0.05 * old_bal),
            "is_new_dest": int(is_dest_txn and dest not in cust_dests),
            "dest_repeat_count": cust_dests.get(dest, 0) if is_dest_txn else 0,
            "dest_in_count": self.dest_in.get(dest, 0) if is_dest_txn else 0,
            "dest_distinct_senders": (len(self.dest_senders.get(dest, ())) if is_dest_txn else 0),
            "merchant_txn_count": self.merchant_n.get(merch, 0) if merch else 0,
            "near_limit_1h": near,
        }

    # ------------------------------------------------------------------- update
    def update(self, tx: dict) -> None:
        cust, acct = tx["customer_id"], tx["account_id"]
        ts = to_epoch(tx["timestamp"])
        amount = float(tx["amount"])
        dev, loc = tx.get("device_id") or "UNKNOWN", tx.get("location") or "UNKNOWN"
        dest, merch = tx.get("dest_account_id") or "", tx.get("merchant_id") or ""
        self.hist.setdefault(cust, deque(maxlen=300)).append((ts, amount))
        self.n[cust] = self.n.get(cust, 0) + 1
        self.sum[cust] = self.sum.get(cust, 0.0) + amount
        self.sumsq[cust] = self.sumsq.get(cust, 0.0) + amount * amount
        self.last_ts[cust] = max(ts, self.last_ts.get(cust, 0.0))
        if dev != "UNKNOWN":
            self.last_device[cust] = dev
            self.devices.setdefault(cust, set()).add(dev)
            self.device_accounts.setdefault(dev, set()).add(acct)
        if loc != "UNKNOWN":
            self.last_loc[cust] = loc
            self.locs.setdefault(cust, set()).add(loc)
        if merch:
            self.merchant_n[merch] = self.merchant_n.get(merch, 0) + 1
        if dest and str(tx.get("type", "")).upper() == "TRANSFER":
            d = self.dests.setdefault(cust, {})
            d[dest] = d.get(dest, 0) + 1
            self.dest_in[dest] = self.dest_in.get(dest, 0) + 1
            self.dest_senders.setdefault(dest, set()).add(acct)
        self.last_time_seen = max(self.last_time_seen, ts)

    def process(self, tx: dict) -> dict:
        feats = self.compute(tx)
        self.update(tx)
        return feats


def row_to_tx(row) -> dict:
    """Convert a DataFrame row / dict to the canonical transaction dict."""
    d = row.to_dict() if hasattr(row, "to_dict") else dict(row)
    d["timestamp"] = to_epoch(d["timestamp"])
    return d


def build_feature_frame(df: pd.DataFrame, state: FeatureState | None = None) -> pd.DataFrame:
    """Sequentially replay `df` (must be time-ordered) and return the feature frame."""
    state = state or FeatureState()
    recs = df.to_dict("records")
    feats = []
    for r in recs:
        r["timestamp"] = to_epoch(r["timestamp"])
        feats.append(state.process(r))
    return pd.DataFrame(feats, index=df.index)[FEATURE_COLUMNS]

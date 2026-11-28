"""Per-transaction explanations built from REAL model contributions.

XGBoost: exact TreeSHAP values via `Booster.predict(pred_contribs=True)`.
Logistic regression: coefficient x standardised value.
Other models: no per-transaction attribution (stated explicitly, nothing invented).
"""
from __future__ import annotations

import numpy as np
import xgboost as xgb


def contributions(bundle: dict, f: dict) -> tuple[list[dict], str]:
    cols = bundle["feature_columns"]
    x = np.array([[f[c] for c in cols]], dtype=float)
    model = bundle["model"]
    try:
        if bundle["model_name"] == "XGBoost":
            booster = model.get_booster()
            contrib = booster.predict(xgb.DMatrix(x, feature_names=cols), pred_contribs=True)[0][:-1]
            method = "XGBoost TreeSHAP contributions (log-odds)"
        elif hasattr(model, "named_steps"):
            z = model.named_steps["scale"].transform(x)[0]
            contrib = z * model.named_steps["clf"].coef_[0]
            method = "Logistic regression coefficient x standardised value"
        else:
            return [], "No per-transaction attribution available for this model type"
    except Exception as exc:  # never break scoring because of explanations
        return [], f"Explanation unavailable ({type(exc).__name__})"
    order = np.argsort(-np.abs(contrib))[:8]
    return [{"feature": cols[i], "value": float(x[0][i]), "contribution": float(contrib[i])} for i in order], method


def _text(feature: str, f: dict) -> str | None:
    t = {
        "amount": f"Transaction amount ({f['amount']:,.2f}) is unusually high",
        "log_amount": f"Transaction amount ({f['amount']:,.2f}) is unusually high",
        "amount_ratio_to_avg": f"Amount is {f['amount_ratio_to_avg']:.1f}x the customer's average ({f['cust_avg_amount']:,.2f})",
        "amount_zscore": "Transaction amount differs significantly from this customer's behaviour",
        "amount_deviation": "Transaction amount differs significantly from this customer's behaviour",
        "txn_1m": f"{int(f['txn_1m'])} transaction(s) by this customer in the last minute",
        "txn_5m": f"{int(f['txn_5m'])} earlier transactions within 5 minutes (rapid activity)",
        "txn_1h": f"{int(f['txn_1h'])} earlier transactions within the last hour",
        "amount_sum_1h": f"High total value ({f['amount_sum_1h']:,.2f}) moved in the last hour",
        "new_device": "A new, previously unseen device was used",
        "device_change": "Device differs from the customer's previous transaction",
        "new_location": "Transaction originates from a new location",
        "location_change": "Location differs from the customer's previous transaction",
        "device_shared_accounts": f"Device is shared by {int(f['device_shared_accounts'])} accounts",
        "dest_distinct_senders": f"Destination account received money from {int(f['dest_distinct_senders'])} different senders",
        "dest_in_count": "Destination account receives frequent incoming transfers",
        "is_new_dest": "Transfer to a destination this customer has never paid before",
        "near_limit_1h": "Several amounts just below the 10,000 limit within an hour (possible structuring)",
        "balance_ratio": f"Transaction moves {f['balance_ratio']:.0%} of the account balance",
        "is_night": "Transaction at an unusual time of day",
        "hour": "Transaction at an unusual time of day",
        "type_code": "Transaction type carries elevated fraud risk",
        "channel_code": "Channel carries elevated fraud risk",
    }
    if feature == "secs_since_prev":
        gap = f["secs_since_prev"]
        return (f"Only {gap:.0f} seconds since the customer's previous transaction" if gap < 600
                else "Unusual timing relative to the customer's previous transaction")
    return t.get(feature)


def build_reasons(top: list[dict], f: dict, hits: list[dict], graph: dict) -> list[str]:
    reasons, seen = [], set()
    for h in sorted(hits, key=lambda h: -h["points"]):
        reasons.append(f"[Rule {h['rule']}] {h['explanation']}")
    for g in graph.get("reasons", []):
        reasons.append(f"[Graph] {g}")
    for c in top:
        if c["contribution"] > 0.15:
            txt = _text(c["feature"], f)
            if txt and txt not in seen:
                seen.add(txt)
                reasons.append(f"[Model] {txt} (+{c['contribution']:.2f} log-odds)")
    return reasons[:12]

"""Drift monitoring: Evidently AI report (when installed/compatible) plus a
statistical fallback (PSI + two-sample KS) that is always available and is what
the API/dashboard use for the numbers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.config import MODELS_DIR, REPORTS_DIR
from src.features.engineering import FEATURE_COLUMNS

# features whose drift matters for behaviour monitoring (skip near-constant calendar fields)
# day_of_week/is_weekend are calendar fields; cust_txn_count grows monotonically with history length
# (expected non-stationarity) so it would raise permanent false alarms.
MONITORED = [c for c in FEATURE_COLUMNS if c not in ("day_of_week", "is_weekend", "cust_txn_count")]
PSI_WARN, PSI_ALERT = 0.1, 0.25


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    qs = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(qs) < 3:  # near-binary / constant feature
        vals = np.unique(np.concatenate([ref, cur]))
        r = np.array([(ref == v).mean() for v in vals]) + 1e-4
        c = np.array([(cur == v).mean() for v in vals]) + 1e-4
    else:
        qs[0], qs[-1] = -np.inf, np.inf
        r = np.histogram(ref, qs)[0] / len(ref) + 1e-4
        c = np.histogram(cur, qs)[0] / len(cur) + 1e-4
    return float(np.sum((c - r) * np.log(c / r)))


def load_reference() -> pd.DataFrame:
    p = MODELS_DIR / "reference_features.csv.gz"
    if not p.exists():
        raise FileNotFoundError("Reference features missing; train the model first")
    return pd.read_csv(p)


def analyze_drift(reference: pd.DataFrame, current: pd.DataFrame, min_rows: int = 200) -> dict:
    if len(current) < min_rows:
        return {"status": "insufficient_data", "rows_current": len(current), "rows_reference": len(reference),
                "message": f"Need at least {min_rows} recent scored transactions (have {len(current)}).",
                "severity": "unknown", "recommendation": "Run the stream or score more transactions, then re-check."}
    rows = []
    for c in MONITORED + (["ml_prob"] if "ml_prob" in current else []):
        r, k = reference[c].astype(float).values, current[c].astype(float).values
        p = psi(r, k)
        ks = stats.ks_2samp(r, k)
        drifted = (p >= PSI_ALERT) or (ks.pvalue < 0.001 and ks.statistic > 0.2)
        rows.append({"feature": c, "psi": round(p, 4), "ks_stat": round(float(ks.statistic), 4),
                     "ks_pvalue": float(ks.pvalue), "ref_mean": round(float(r.mean()), 4),
                     "cur_mean": round(float(k.mean()), 4), "drifted": bool(drifted),
                     "level": "alert" if p >= PSI_ALERT else "warn" if p >= PSI_WARN else "ok"})
    feat_rows = [r for r in rows if r["feature"] != "ml_prob"]
    share = sum(r["drifted"] for r in feat_rows) / len(feat_rows)
    pred = next((r for r in rows if r["feature"] == "ml_prob"), None)
    thr = 0.5
    ref_rate = float((reference["ml_prob"] >= thr).mean()) if "ml_prob" in reference else None
    cur_rate = float((current["ml_prob"] >= thr).mean()) if "ml_prob" in current else None
    missing = {c: int(v) for c, v in current[MONITORED].isna().sum().items() if v}
    sev = "high" if share >= 0.3 or (pred and pred["psi"] >= PSI_ALERT) else "moderate" if share >= 0.1 or (pred and pred["psi"] >= PSI_WARN) else "low"
    rec = {"high": "RETRAIN RECOMMENDED: significant drift detected. Review the drifted features, then trigger a controlled retraining run.",
           "moderate": "Investigate: some features drift. Monitor for another window before retraining.",
           "low": "No action needed: distributions are consistent with the reference data."}[sev]
    dists = {}
    for r_ in sorted(feat_rows, key=lambda r: -r["psi"])[:6]:
        c = r_["feature"]
        lo, hi = np.quantile(reference[c], [0.01, 0.99])
        edges = np.linspace(lo, hi if hi > lo else lo + 1, 21)
        dists[c] = {"edges": [round(float(e), 4) for e in edges],
                    "reference": np.histogram(np.clip(reference[c], edges[0], edges[-1]), edges)[0].tolist(),
                    "current": np.histogram(np.clip(current[c].astype(float), edges[0], edges[-1]), edges)[0].tolist()}
    return {"status": "ok", "distributions": dists, "method": "PSI + Kolmogorov-Smirnov (statistical fallback)", "rows_reference": len(reference),
            "rows_current": len(current), "drift_share": round(share, 4), "severity": sev, "recommendation": rec,
            "drifted_features": [r["feature"] for r in feat_rows if r["drifted"]],
            "prediction_drift": pred, "predicted_fraud_rate_reference": ref_rate, "predicted_fraud_rate_current": cur_rate,
            "missing_values_current": missing, "features": sorted(rows, key=lambda r: -r["psi"]),
            "alerts": [f"{r['feature']}: PSI {r['psi']:.2f}" for r in feat_rows if r["level"] == "alert"][:8]}


def simulate_shift(current: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Deterministic synthetic distribution shift used ONLY for the drift stress-test demo."""
    d = current.copy()
    rng = np.random.default_rng(seed)
    d["amount"] = d["amount"] * 3.0
    d["log_amount"] = np.log1p(d["amount"])
    d["amount_ratio_to_avg"] = d["amount_ratio_to_avg"] * 2.5
    d["txn_5m"] = d["txn_5m"] + rng.poisson(1.5, len(d))
    d["new_device"] = (rng.random(len(d)) < 0.25).astype(int)
    if "ml_prob" in d:
        d["ml_prob"] = np.clip(d["ml_prob"] + rng.uniform(0.05, 0.35, len(d)), 0, 1)
    return d


def evidently_report(reference: pd.DataFrame, current: pd.DataFrame, out: Path | None = None) -> dict:
    """Generate an Evidently data-drift HTML report. Never raises."""
    out = Path(out or REPORTS_DIR / "monitoring" / "evidently_drift_report.html")
    try:
        import evidently
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset

        cols = MONITORED + (["ml_prob"] if "ml_prob" in current else [])
        dd = DataDefinition(numerical_columns=cols)
        ref_ds = Dataset.from_pandas(reference[cols].astype(float).sample(min(5000, len(reference)), random_state=1), data_definition=dd)
        cur_ds = Dataset.from_pandas(current[cols].astype(float), data_definition=dd)
        snap = Report([DataDriftPreset()]).run(cur_ds, ref_ds)
        out.parent.mkdir(parents=True, exist_ok=True)
        snap.save_html(str(out))
        return {"available": True, "version": evidently.__version__, "html": str(out)}
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}

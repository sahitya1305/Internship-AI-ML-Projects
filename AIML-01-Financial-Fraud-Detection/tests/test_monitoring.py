import numpy as np
import pandas as pd

from src.features.engineering import FEATURE_COLUMNS
from src.monitoring.drift import analyze_drift, psi, simulate_shift


def _frame(n, seed, shift=0.0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({c: rng.normal(0, 1, n) + shift for c in FEATURE_COLUMNS})
    d["ml_prob"] = rng.uniform(0, 0.2, n)
    return d


def test_psi_identical_vs_shifted():
    a = np.random.default_rng(1).normal(0, 1, 5000)
    b = np.random.default_rng(2).normal(0, 1, 5000)
    assert psi(a, b) < 0.05 and psi(a, b + 2) > 0.25


def test_no_drift_on_same_distribution():
    r = analyze_drift(_frame(4000, 1), _frame(1500, 2))
    assert r["severity"] == "low" and r["drift_share"] < 0.1


def test_drift_detected_and_retrain_recommended():
    r = analyze_drift(_frame(4000, 1), _frame(1500, 3, shift=1.5))
    assert r["severity"] == "high" and "RETRAIN" in r["recommendation"] and len(r["drifted_features"]) > 10


def test_insufficient_data_reported():
    assert analyze_drift(_frame(4000, 1), _frame(50, 2))["status"] == "insufficient_data"


def test_simulated_shift_triggers_drift():
    ref, cur = _frame(4000, 1), _frame(1500, 2)
    for c in ("amount", "amount_ratio_to_avg", "txn_5m"):
        ref[c] = np.abs(ref[c]) + 1
        cur[c] = np.abs(cur[c]) + 1
    cur["new_device"], ref["new_device"] = 0, 0
    assert analyze_drift(ref, simulate_shift(cur))["drift_share"] > analyze_drift(ref, cur)["drift_share"]

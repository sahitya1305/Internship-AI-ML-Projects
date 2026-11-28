"""Imbalance-aware evaluation helpers (accuracy is NOT a headline metric)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)


def evaluate(y, score, threshold: float) -> dict:
    y, score = np.asarray(y), np.asarray(score)
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan"),
        "pr_auc": float(average_precision_score(y, score)) if y.sum() else float("nan"),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "fraud_detection_rate": float(tp / (tp + fn)) if tp + fn else 0.0,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n": int(len(y)), "n_fraud": int(y.sum()),
    }


def threshold_table(y, score, grid=None) -> list[dict]:
    y, score = np.asarray(y), np.asarray(score)
    lo, hi = float(score.min()), float(score.max())
    grid = grid if grid is not None else np.linspace(lo, hi, 21)[1:-1]
    rows = []
    for t in grid:
        m = evaluate(y, score, t)
        rows.append({"threshold": round(float(t), 4), "precision": m["precision"], "recall": m["recall"],
                     "f1": m["f1"], "false_positive_rate": m["false_positive_rate"],
                     "flagged": m["confusion_matrix"]["tp"] + m["confusion_matrix"]["fp"]})
    return rows


def best_f1_threshold(y, score) -> float:
    y, score = np.asarray(y), np.asarray(score)
    cands = np.unique(np.quantile(score, np.linspace(0.5, 0.9995, 400)))
    best, bt = -1.0, float(np.median(score))
    for t in cands:
        pred = score >= t
        tp = float((pred & (y == 1)).sum())
        if tp == 0:
            continue
        p, r = tp / pred.sum(), tp / y.sum()
        f = 2 * p * r / (p + r)
        if f > best:
            best, bt = f, float(t)
    return bt

"""Train, compare, evaluate and save the fraud models.

    python -m src.training.train            # full training (~2 min on a laptop CPU)
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import DATASET_LABEL, MODELS_DIR, REPORTS_DIR, load_settings
from src.data.loader import load_dataset
from src.evaluation.metrics import best_f1_threshold, evaluate, threshold_table
from src.features.engineering import FEATURE_COLUMNS, FeatureState, to_epoch
from src.graph.store import GraphStore
from src.inference.risk import hybrid_score
from src.inference.rules import RuleEngine

SEED = 42


def known_fraud_accounts(df_train: pd.DataFrame) -> set[str]:
    """Confirmed-fraud accounts from TRAINING-period labels only."""
    fr = df_train[df_train.is_fraud == 1]
    dests = set(fr[(fr.type == "TRANSFER") & (fr.dest_account_id != "")].dest_account_id)
    repeat = set(fr.account_id.value_counts()[lambda s: s >= 3].index)
    return dests | repeat


def replay_history(df: pd.DataFrame, settings: dict, seeds: set[str], snapshot_at: int | None):
    """Sequential replay -> features, graph risk, rule score (+ warm snapshot).

    Every quantity for row i is computed from rows < i only.
    """
    state, graph, engine = FeatureState(), GraphStore(), RuleEngine(settings["rules"])
    graph.mark_fraud(seeds)
    feats, g_scores, r_scores, snap = [], [], [], None
    for i, tx in enumerate(df.to_dict("records")):
        tx["timestamp"] = to_epoch(tx["timestamp"])
        f = state.compute(tx)
        gr = graph.risk(tx)
        hits = engine.evaluate(f, tx, gr)
        feats.append(f)
        g_scores.append(gr["graph_risk"])
        r_scores.append(engine.score(hits))
        state.update(tx)
        graph.add_transaction(tx)
        graph.maybe_refresh(2000)
        if snapshot_at is not None and i + 1 == snapshot_at:
            graph.refresh_rings()
            snap = pickle.dumps({"state": state, "graph": graph, "n_rows": i + 1,
                                 "last_timestamp": tx["timestamp"]}, protocol=pickle.HIGHEST_PROTOCOL)
    X = pd.DataFrame(feats, index=df.index)[FEATURE_COLUMNS]
    return X, np.array(g_scores), np.array(r_scores), snap


def build_models(pos_weight: float) -> dict:
    return {
        "Logistic Regression": Pipeline([("scale", StandardScaler()),
                                         ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))]),
        "Random Forest": RandomForestClassifier(n_estimators=120, max_depth=14, min_samples_leaf=3, n_jobs=-1,
                                                class_weight="balanced_subsample", random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=5, subsample=0.85,
                                 colsample_bytree=0.85, min_child_weight=2, tree_method="hist", n_jobs=-1,
                                 scale_pos_weight=float(np.sqrt(pos_weight)), eval_metric="aucpr",
                                 early_stopping_rounds=40, random_state=SEED),
    }


def importance_of(name: str, model) -> dict:
    if name == "XGBoost":
        imp = model.get_booster().get_score(importance_type="gain")
        vals = np.array([imp.get(c, 0.0) for c in FEATURE_COLUMNS])
    elif name == "Random Forest":
        vals = model.feature_importances_
    else:
        vals = np.abs(model.named_steps["clf"].coef_[0])
    vals = vals / (vals.sum() or 1)
    return {c: float(v) for c, v in sorted(zip(FEATURE_COLUMNS, vals), key=lambda x: -x[1])}


def log_experiment(name, params, metrics, extra, out_dir: Path):
    """MLflow (local file store) + always a JSON-lines fallback log."""
    rec = {"time": datetime.now(timezone.utc).isoformat(), "model": name, "params": params, "metrics": metrics, **extra}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "experiments.jsonl", "a") as fh:
        fh.write(json.dumps(rec, default=str) + "\n")
    try:
        import mlflow

        (REPORTS_DIR.parent / "mlruns").mkdir(exist_ok=True)
        mlflow.set_tracking_uri("sqlite:///" + (REPORTS_DIR.parent / "mlruns" / "mlflow.db").as_posix())
        mlflow.set_experiment("fraudwatch-ai")
        with mlflow.start_run(run_name=name):
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
            mlflow.log_params({"dataset": extra.get("dataset"), "dataset_rows": extra.get("rows"),
                               "fraud_rate": round(extra.get("fraud_rate", 0), 5)})
            mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float)) and v == v})
            mlflow.log_dict(extra.get("feature_importance", {}), "feature_importance.json")
            if extra.get("artifact"):
                mlflow.log_artifact(str(extra["artifact"]))
        return "mlflow"
    except Exception as exc:  # fallback only
        return f"json-only ({type(exc).__name__})"


def make_plots(out: Path, results: dict, y_test, scores: dict, imp: dict, hybrid_cm: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for n, s in scores.items():
        p, r, _ = precision_recall_curve(y_test, s)
        ax.plot(r, p, label=f"{n} (AP={results[n]['test']['pr_auc']:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall (test, SYNTHETIC data)")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "pr_curves.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    top = list(imp.items())[:15][::-1]
    ax.barh([k for k, _ in top], [v for _, v in top], color="#2dd4bf")
    ax.set_title("XGBoost feature importance (gain)"); fig.tight_layout()
    fig.savefig(out / "feature_importance.png", dpi=130); plt.close(fig)
    cm = np.array([[hybrid_cm["tn"], hybrid_cm["fp"]], [hybrid_cm["fn"], hybrid_cm["tp"]]])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v < cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], ["Legit", "Fraud"]); ax.set_yticks([0, 1], ["Legit", "Fraud"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Hybrid score confusion matrix (test)")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix_hybrid.png", dpi=130); plt.close(fig)


def train_all(dataset=None, train_frac=0.70, val_frac=0.15, label_overrides: dict | None = None,
              save_snapshot: bool = True, tag: str = "initial", quiet: bool = False) -> dict:
    log = (lambda *a: None) if quiet else print
    t_all = time.perf_counter()
    df = load_dataset(dataset)
    if label_overrides:
        m = df.transaction_id.isin(label_overrides)
        df.loc[m, "is_fraud"] = df.loc[m, "transaction_id"].map(label_overrides).astype(int)
    n = len(df)
    i_tr, i_va = int(n * train_frac), int(n * (train_frac + val_frac))
    settings = load_settings()
    seeds = known_fraud_accounts(df.iloc[:i_tr])
    log(f"[train] {n:,} rows | split {i_tr:,}/{i_va - i_tr:,}/{n - i_va:,} (time-ordered) | {DATASET_LABEL}")
    t0 = time.perf_counter()
    X, g, r, snap = replay_history(df, settings, seeds, i_va if save_snapshot else None)
    t_feat = time.perf_counter() - t0
    y = df.is_fraud.values
    Xtr, Xva, Xte = X.iloc[:i_tr], X.iloc[i_tr:i_va], X.iloc[i_va:]
    ytr, yva, yte = y[:i_tr], y[i_tr:i_va], y[i_va:]
    pos_w = (ytr == 0).sum() / max(1, (ytr == 1).sum())
    log(f"[train] features built in {t_feat:.1f}s; train fraud {ytr.sum()} ({ytr.mean():.2%}), test fraud {yte.sum()}")
    results, scores_te, models, times = {}, {}, {}, {}
    for name, model in build_models(pos_w).items():
        t0 = time.perf_counter()
        if name == "XGBoost":
            model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        else:
            model.fit(Xtr, ytr)
        times[name] = time.perf_counter() - t0
        pva, pte = model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]
        thr = best_f1_threshold(yva, pva)
        results[name] = {"threshold_from_validation": thr, "validation": evaluate(yva, pva, thr),
                         "test": evaluate(yte, pte, thr), "train_seconds": round(times[name], 2),
                         "threshold_table_test": threshold_table(yte, pte, np.linspace(0.05, 0.95, 19))}
        models[name], scores_te[name] = model, pte
        log(f"[train] {name:20s} {times[name]:6.1f}s  test PR-AUC={results[name]['test']['pr_auc']:.3f} "
            f"F1={results[name]['test']['f1']:.3f} recall={results[name]['test']['recall']:.3f}")
    primary = "XGBoost"
    imp = importance_of(primary, models[primary])
    # ---- hybrid score on validation/test (graph + rules computed causally)
    w = settings["hybrid_weights"]
    pva_x, pte_x = models[primary].predict_proba(Xva)[:, 1], scores_te[primary]
    hv = np.array([hybrid_score(p, a, b, w) for p, a, b in zip(pva_x, g[i_tr:i_va], r[i_tr:i_va])])
    ht = np.array([hybrid_score(p, a, b, w) for p, a, b in zip(pte_x, g[i_va:], r[i_va:])])
    thr_high = best_f1_threshold(yva, hv)
    cand = np.unique(np.quantile(hv, np.linspace(0.5, 0.9999, 500)))

    def _prec(t):
        pr = hv >= t
        return (pr & (yva == 1)).sum() / max(pr.sum(), 1)
    p95 = min([t for t in cand if t >= thr_high and _prec(t) >= 0.95] or [thr_high * 2])
    med = max(10.0, 0.7 * thr_high)
    crit = min(95.0, max(p95, 2.0 * thr_high))
    rec_thr = {"medium": round(float(med), 2), "high": round(float(thr_high), 2), "critical": round(float(crit), 2)}
    hybrid = {"weights": w, "thresholds": rec_thr, "test": evaluate(yte, ht, rec_thr["high"]),
              "validation": evaluate(yva, hv, rec_thr["high"]),
              "rules_only_test": evaluate(yte, r[i_va:], 25), "graph_only_test": evaluate(yte, g[i_va:], 25),
              "threshold_table_test": threshold_table(yte, ht, np.linspace(5, 95, 19))}
    log(f"[train] HYBRID test PR-AUC={hybrid['test']['pr_auc']:.3f} F1={hybrid['test']['f1']:.3f} thresholds={rec_thr}")
    # ---- latency benchmark (single-row inference through the primary model)
    one = Xte.iloc[[0]]
    t0 = time.perf_counter()
    for _ in range(200):
        models[primary].predict_proba(one)
    single_ms = (time.perf_counter() - t0) / 200 * 1000
    t0 = time.perf_counter()
    models[primary].predict_proba(Xte)
    batch_tps = len(Xte) / (time.perf_counter() - t0)
    # ---- persist
    version = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    arch = MODELS_DIR / "archive" / version
    if (MODELS_DIR / "metrics.json").exists():
        arch.mkdir(parents=True, exist_ok=True)
        for f in ("model.joblib", "metrics.json", "model_config.json", "model_metadata.json"):
            if (MODELS_DIR / f).exists():
                (arch / f).write_bytes((MODELS_DIR / f).read_bytes())
    fill = {c: float(Xtr[c].median()) for c in FEATURE_COLUMNS}
    bundle = {"model": models[primary], "model_name": primary, "feature_columns": FEATURE_COLUMNS,
              "fill_values": fill, "version": version}
    joblib.dump(bundle, MODELS_DIR / "model.joblib", compress=3)
    joblib.dump({"Logistic Regression": models["Logistic Regression"], "Random Forest": models["Random Forest"]},
                MODELS_DIR / "baseline_models.joblib", compress=3)
    if snap is not None:
        (MODELS_DIR / "warm_state.pkl").write_bytes(snap)
    metrics = {"dataset": DATASET_LABEL, "tag": tag, "version": version, "primary_model": primary,
               "models": results, "hybrid": hybrid, "feature_importance": imp,
               "performance": {"feature_replay_seconds": round(t_feat, 2), "train_seconds": {k: round(v, 2) for k, v in times.items()},
                               "single_row_model_inference_ms": round(single_ms, 3),
                               "batch_inference_rows_per_second": round(batch_tps, 0),
                               "total_pipeline_seconds": round(time.perf_counter() - t_all, 1)}}
    config = {"feature_columns": FEATURE_COLUMNS, "recommended_settings": {"risk_thresholds": rec_thr},
              "ml_threshold": results[primary]["threshold_from_validation"], "split": {"train": i_tr, "val": i_va - i_tr, "test": n - i_va},
              "split_method": "chronological (time-ordered rows)", "imbalance_handling": "class_weight / scale_pos_weight=sqrt(neg/pos); no SMOTE",
              "xgboost_params": {k: str(v) for k, v in models[primary].get_params().items() if k in
                                 ("n_estimators", "learning_rate", "max_depth", "subsample", "colsample_bytree", "scale_pos_weight")},
              "best_iteration": int(getattr(models[primary], "best_iteration", -1))}
    meta = {"version": version, "trained_at_utc": datetime.now(timezone.utc).isoformat(), "primary_model": primary,
            "dataset": DATASET_LABEL, "rows": n, "fraud_rows": int(y.sum()), "fraud_rate": float(y.mean()),
            "train_rows": i_tr, "known_fraud_seed_accounts": len(seeds), "label_overrides_used": len(label_overrides or {}),
            "tag": tag}
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (MODELS_DIR / "model_config.json").write_text(json.dumps(config, indent=2))
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(meta, indent=2))
    # reference sample for drift monitoring (train-period features + ML score)
    ref = Xtr.sample(min(20000, len(Xtr)), random_state=SEED).copy()
    ref["ml_prob"] = models[primary].predict_proba(ref[FEATURE_COLUMNS])[:, 1]
    ref.to_csv(MODELS_DIR / "reference_features.csv.gz", index=False)
    # reports & experiment tracking
    ev = REPORTS_DIR / "evaluation"
    ev.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hybrid["threshold_table_test"]).to_csv(ev / "threshold_analysis_hybrid.csv", index=False)
    pd.DataFrame(results[primary]["threshold_table_test"]).to_csv(ev / "threshold_analysis_xgboost.csv", index=False)
    make_plots(ev, results, yte, scores_te, imp, hybrid["test"]["confusion_matrix"])
    trackers = []
    for name in results:
        flat = {k: v for k, v in results[name]["test"].items() if isinstance(v, float)}
        trackers.append(log_experiment(name, {"model": name, "tag": tag, "train_seconds": results[name]["train_seconds"]},
                                       flat, {"dataset": "synthetic transactions.csv", "rows": n, "fraud_rate": float(y.mean()),
                                              "feature_importance": imp if name == primary else {},
                                              "artifact": MODELS_DIR / "model.joblib" if name == primary else None}, ev))
    metrics["experiment_tracking"] = trackers[0]
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log(f"[train] saved model {version}; tracking={trackers[0]}; total {time.perf_counter() - t_all:.0f}s")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    a = ap.parse_args()
    train_all(a.dataset)


if __name__ == "__main__":
    main()

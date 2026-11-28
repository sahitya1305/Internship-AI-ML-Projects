"""Trains a small model end-to-end in a temp dir (real training code path)."""
import json

import joblib
import numpy as np
import pytest

import src.training.train as tr
from src.features.engineering import FEATURE_COLUMNS


@pytest.fixture(scope="module")
def trained(tmp_path_factory, small_df):
    tmp = tmp_path_factory.mktemp("m")
    csv = tmp / "d.csv"
    small_df.to_csv(csv, index=False)
    mp = pytest.MonkeyPatch()
    mp.setattr(tr, "MODELS_DIR", tmp / "models")
    mp.setattr(tr, "REPORTS_DIR", tmp / "reports")
    metrics = tr.train_all(csv, quiet=True)
    yield tmp, metrics
    mp.undo()


def test_artifacts_saved(trained):
    tmp, m = trained
    for f in ("model.joblib", "metrics.json", "model_config.json", "model_metadata.json", "warm_state.pkl", "reference_features.csv.gz"):
        assert (tmp / "models" / f).exists(), f
    assert m["primary_model"] == "XGBoost"


def test_compares_three_models_with_imbalance_metrics(trained):
    _, m = trained
    assert set(m["models"]) == {"Logistic Regression", "Random Forest", "XGBoost"}
    t = m["models"]["XGBoost"]["test"]
    for k in ("precision", "recall", "f1", "roc_auc", "pr_auc", "false_positive_rate", "confusion_matrix"):
        assert k in t
    assert t["pr_auc"] > 0.3 and t["roc_auc"] > 0.8  # clearly better than chance on the synthetic data
    cm = t["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == t["n"] and cm["tp"] + cm["fn"] == t["n_fraud"]


def test_chronological_split(trained):
    tmp, _ = trained
    cfg = json.loads((tmp / "models" / "model_config.json").read_text())
    assert cfg["split_method"].startswith("chronological")
    assert sum(cfg["split"].values()) > 14000
    th = cfg["recommended_settings"]["risk_thresholds"]
    assert th["medium"] < th["high"] < th["critical"]


def test_model_reload_and_predict(trained, small_df):
    tmp, _ = trained
    b = joblib.load(tmp / "models" / "model.joblib")
    assert b["feature_columns"] == FEATURE_COLUMNS
    x = np.zeros((3, len(FEATURE_COLUMNS)))
    p = b["model"].predict_proba(x)[:, 1]
    assert p.shape == (3,) and ((p >= 0) & (p <= 1)).all()


def test_experiment_log_written(trained):
    tmp, _ = trained
    lines = (tmp / "reports" / "evaluation" / "experiments.jsonl").read_text().splitlines()
    assert len(lines) == 3 and "pr_auc" in json.loads(lines[0])["metrics"]


def test_feature_importance_sums_to_one(trained):
    _, m = trained
    assert abs(sum(m["feature_importance"].values()) - 1) < 1e-6

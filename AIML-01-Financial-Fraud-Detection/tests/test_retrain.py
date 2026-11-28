"""Controlled retraining: real training run into a temp directory, then hot reload."""
import shutil
import time

import pytest

import src.training.train as tr
from backend.database.db import Database
from backend.services.retrain import RetrainManager
from backend.services.scoring import ScoringService
from src.config import MODELS_DIR
from tests.conftest import make_tx


def test_retrain_uses_feedback_and_reloads_model(tmp_path, monkeypatch):
    mdir = tmp_path / "models"
    shutil.copytree(MODELS_DIR, mdir, ignore=shutil.ignore_patterns("archive"))
    monkeypatch.setattr(tr, "MODELS_DIR", mdir)
    monkeypatch.setattr(tr, "REPORTS_DIR", tmp_path / "reports")
    svc = ScoringService(Database(tmp_path / "r.db"), models_dir=mdir)
    old = svc.version
    svc.score(make_tx(1))
    svc.feedback("TT000001", "fraud", "ann")
    rm = RetrainManager(svc)
    assert rm.status()["status"] == "never_run"
    st = rm.start()
    assert st["status"] == "running" and st["analyst_labels_used"] == 1
    t0 = time.time()
    while rm.running and time.time() - t0 < 240:
        time.sleep(1)
    done = rm.status()
    assert done["status"] == "completed", done
    assert done["new_version"] != old and svc.version == done["new_version"]
    assert (mdir / "archive").exists()  # previous model archived
    assert svc.score(make_tx(2))["risk_level"]  # reloaded model serves requests

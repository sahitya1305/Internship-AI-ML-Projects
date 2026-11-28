"""Controlled retraining (background thread). Never triggered automatically."""
from __future__ import annotations

import threading
from datetime import datetime

from src.training.train import train_all


class RetrainManager:
    def __init__(self, service):
        self.svc, self.db = service, service.db
        self._thread = None

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def status(self) -> dict:
        return self.db.get_state("retrain", {"status": "never_run"})

    def start(self) -> dict:
        if self.running:
            return {**self.status(), "message": "Retraining already running"}
        overrides = self.db.feedback_labels()
        self.db.set_state("retrain", {"status": "running", "started": datetime.now().isoformat(timespec="seconds"),
                                      "analyst_labels_used": len(overrides)})

        def job():
            try:
                m = train_all(label_overrides=overrides, save_snapshot=False, tag="retrain", quiet=True)
                self.svc.reload_model()
                self.db.set_state("retrain", {"status": "completed", "finished": datetime.now().isoformat(timespec="seconds"),
                                              "new_version": m["version"], "analyst_labels_used": len(overrides),
                                              "test_pr_auc": m["models"][m["primary_model"]]["test"]["pr_auc"]})
            except Exception as exc:
                self.db.set_state("retrain", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:300]})

        self._thread = threading.Thread(target=job, daemon=True, name="retrain")
        self._thread.start()
        return self.status()

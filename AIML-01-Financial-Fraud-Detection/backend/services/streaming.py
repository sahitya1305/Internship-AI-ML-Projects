"""LOCAL STREAMING SIMULATOR (no Kafka required).

Replays the held-out part of the dataset (or generates new transactions) at a
controllable speed through the exact same scoring path as the API. This is a real
processing loop (thread), not an animation. Kafka mode lives in src/streaming/.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime

import numpy as np

from src.data.loader import load_dataset
from src.features.engineering import to_epoch


class StreamSimulator:
    MODE = "local-simulation"

    def __init__(self, service, dataset_path=None):
        self.svc, self.db = service, service.db
        self.dataset_path = dataset_path
        self._rows: list[dict] | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.speed, self.source = 5.0, "replay"
        self.processed = self.alerts = self.errors = 0
        self.last_tx = None
        self.started_at = None
        self.last_error = None
        self._rng = np.random.default_rng(11)
        self._gen_counter = int(self.db.get_state("gen_counter", 0))

    # ---- data
    def rows(self) -> list[dict]:
        if self._rows is None:
            df = load_dataset(self.dataset_path)
            tail = df.iloc[self.svc.warm_rows:]
            self._rows = tail.to_dict("records")
        return self._rows

    @property
    def cursor(self) -> int:
        return int(self.db.get_state("cursor", 0))

    def reset_cursor(self, value=0):
        self.db.set_state("cursor", value)

    def _next_replay(self):
        rows, cur = self.rows(), self.cursor
        if cur >= len(rows):
            return None
        self.db.set_state("cursor", cur + 1)
        r = dict(rows[cur])
        r["timestamp"] = r["timestamp"].to_pydatetime() if hasattr(r["timestamp"], "to_pydatetime") else r["timestamp"]
        return r

    def _next_generated(self):
        st = self.svc.state
        custs = [c for c, n in st.n.items() if n >= 20 and c.startswith("C")]
        cust = custs[int(self._rng.integers(0, len(custs)))]
        avg = st.sum[cust] / st.n[cust]
        self._gen_counter += 1
        self.db.set_state("gen_counter", self._gen_counter)
        anomalous = self._rng.random() < 0.08
        typ = "TRANSFER" if (anomalous or self._rng.random() < 0.2) else "PAYMENT"
        amount = float(avg * (self._rng.uniform(8, 25) if anomalous else self._rng.lognormal(0, 0.5)))
        old = max(avg * 40, amount * 1.5)
        return {"transaction_id": f"GEN-{self._gen_counter:07d}", "timestamp": st.last_time_seen + float(self._rng.uniform(1, 40)),
                "customer_id": cust, "account_id": "A" + cust[1:], "card_id": "K" + cust[1:], "type": typ,
                "amount": round(amount, 2), "channel": "MOBILE",
                "merchant_id": "" if typ == "TRANSFER" else f"M{int(self._rng.integers(1, 200)):04d}",
                "dest_account_id": f"A{int(self._rng.integers(1, 1500)):05d}" if typ == "TRANSFER" else "",
                "device_id": f"D-GEN-{self._gen_counter}" if anomalous and self._rng.random() < .5 else st.last_device.get(cust, "UNKNOWN"),
                "location": st.last_loc.get(cust, "UNKNOWN"), "old_balance": round(old, 2), "new_balance": round(old - amount, 2),
                "is_fraud": None, "fraud_scenario": "GENERATED_ANOMALY" if anomalous else "GENERATED"}

    # ---- loop
    def _run(self):
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                tx = self._next_replay() if self.source == "replay" else self._next_generated()
                if tx is None:
                    self.last_error = "End of replay data reached"
                    break
                res = self.svc.score(tx, source="stream")
                if not res.get("duplicate"):
                    self.processed += 1
                    self.alerts += res["risk_level"] in ("Medium", "High", "Critical")
                self.last_tx = tx["transaction_id"]
            except Exception as exc:  # keep the loop alive
                self.errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"[:200]
                time.sleep(0.5)
            wait = 1.0 / max(self.speed, 0.01) - (time.perf_counter() - t0)
            if wait > 0:
                self._stop.wait(wait)
        self.db.set_state("stream_running", False)

    def start(self, speed: float = 5.0, source: str = "replay") -> dict:
        with self._lock:
            if self.running:
                self.speed = speed
                return self.status()
            self.speed, self.source = float(speed), source
            self._stop.clear()
            self.processed = self.alerts = self.errors = 0
            self.last_error = None
            self.started_at = datetime.now().isoformat(timespec="seconds")
            self._thread = threading.Thread(target=self._run, name="stream-simulator", daemon=True)
            self.db.set_state("stream_running", True)
            self._thread.start()
        return self.status()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        return self.status()

    def set_speed(self, speed: float):
        self.speed = float(speed)

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def status(self) -> dict:
        try:
            total = len(self.rows())
        except Exception:
            total = None
        return {"running": self.running, "mode": self.MODE, "kafka": "not used in this mode", "source": self.source,
                "speed_tps": self.speed, "processed_this_session": self.processed, "alerts_this_session": self.alerts,
                "errors": self.errors, "last_error": self.last_error, "last_transaction_id": self.last_tx,
                "replay_cursor": self.cursor, "replay_total": total, "started_at": self.started_at}

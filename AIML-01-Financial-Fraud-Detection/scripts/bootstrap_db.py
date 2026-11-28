"""Score the first N held-out transactions so the dashboard starts populated."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.database.db import Database
from backend.services.scoring import ScoringService
from backend.services.streaming import StreamSimulator
from src.config import DB_PATH


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--reset", action="store_true", help="delete the existing database first")
    a = ap.parse_args()
    if a.reset and DB_PATH.exists():
        for ext in ("", "-wal", "-shm"):
            p = DB_PATH.with_name(DB_PATH.name + ext)
            p.unlink(missing_ok=True)
    db = Database(DB_PATH)
    if db.get_state("cursor", 0) >= a.n:
        print(f"[bootstrap] database already holds >= {a.n} scored transactions - skipping")
        return
    svc = ScoringService(db)
    sim = StreamSimulator(svc)
    t0, done = time.perf_counter(), 0
    while sim.cursor < a.n:
        tx = sim._next_replay()
        if tx is None:
            break
        svc.score(tx, source="bootstrap")
        done += 1
    print(f"[bootstrap] scored {done} transactions in {time.perf_counter() - t0:.1f}s (cursor={sim.cursor})")
    from src.monitoring.drift import analyze_drift, load_reference
    import pandas as pd
    res = analyze_drift(load_reference(), pd.DataFrame(db.recent_features(2000)))
    if res["status"] == "ok":
        db.save_monitoring(res["method"], res["drift_share"], res["severity"], res["recommendation"], {k: v for k, v in res.items() if k != "features"})


if __name__ == "__main__":
    main()

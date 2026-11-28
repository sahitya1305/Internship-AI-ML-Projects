"""Measure REAL performance on this machine and write reports/evaluation/benchmark.json.

    python scripts/benchmark.py            (API must NOT be required; uses TestClient + in-process service)
"""
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import platform

from fastapi.testclient import TestClient

import backend.api.main as m
from src.config import MODELS_DIR, REPORTS_DIR
from src.data.loader import load_dataset


def main(n_single=300, n_batch=2000):
    tmp = Path(tempfile.mkdtemp()) / "bench.db"
    t0 = time.perf_counter()
    m.init_context(db_path=tmp)
    startup = time.perf_counter() - t0
    svc = m.ctx.svc
    rows = load_dataset().iloc[svc.warm_rows:].to_dict("records")
    for r in rows:
        r["timestamp"] = r["timestamp"].to_pydatetime()
    # in-process scoring latency (features + model + graph + rules + explanation), then +persistence
    t_score = []
    for r in rows[:n_single]:
        t = time.perf_counter()
        res = svc.score(r, persist=True)
        t_score.append((time.perf_counter() - t) * 1000)
    inner = [r["latency_ms"] for r in [svc.score(x, persist=False) for x in rows[n_single:n_single + 200]]]
    # batch throughput (persisted)
    t = time.perf_counter()
    svc.score_batch(rows[n_single + 200:n_single + 200 + n_batch])
    batch_tps = n_batch / (time.perf_counter() - t)
    # HTTP latency
    api_ms = []
    with TestClient(m.app) as c:
        for i, r in enumerate(rows[3000:3200]):
            body = {k: r[k] for k in ("customer_id", "account_id", "type", "amount", "channel", "device_id", "location",
                                      "merchant_id", "dest_account_id", "old_balance", "new_balance")}
            body["transaction_id"] = f"BENCH{i}"
            body["timestamp"] = r["timestamp"].isoformat()
            t = time.perf_counter()
            assert c.post("/api/score", json=body).status_code == 200
            api_ms.append((time.perf_counter() - t) * 1000)
    pct = lambda a, p: sorted(a)[int(p * (len(a) - 1))]
    metrics = json.loads((MODELS_DIR / "metrics.json").read_text())
    out = {"machine": f"{platform.system()} {platform.machine()} Python {platform.python_version()}",
           "note": "Measured in the build sandbox (1 vCPU, 3 GB RAM). Re-run on your laptop for your own numbers.",
           "service_startup_seconds": round(startup, 2),
           "training_seconds": metrics["performance"]["train_seconds"],
           "feature_replay_seconds_for_122k_rows": metrics["performance"]["feature_replay_seconds"],
           "single_transaction_pipeline_ms": {"median_scoring_only": round(statistics.median(inner), 2), "p95_scoring_only": round(pct(inner, .95), 2),
                                              "median_with_db_persist": round(statistics.median(t_score), 2), "p95_with_db_persist": round(pct(t_score, .95), 2)},
           "model_only_single_row_ms": metrics["performance"]["single_row_model_inference_ms"],
           "model_only_batch_rows_per_second": metrics["performance"]["batch_inference_rows_per_second"],
           "pipeline_batch_throughput_tx_per_second": round(batch_tps, 1),
           "api_post_score_ms_in_process_testclient": {"median": round(statistics.median(api_ms), 2), "p95": round(pct(api_ms, .95), 2)}}
    p = REPORTS_DIR / "evaluation" / "benchmark.json"
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

"""OPTIONAL Kafka mode (producer + scoring consumer).

STATUS: implemented but NOT VERIFIED against a live broker in the build
environment (no Docker/Kafka available there). The local stream simulator in
backend/services/streaming.py is the verified default. See docs/LIMITATIONS.md.

    python -m src.streaming.kafka_io producer --speed 20
    python -m src.streaming.kafka_io consumer
"""
from __future__ import annotations

import argparse
import json
import time

from src.config import KAFKA_ALERT_TOPIC, KAFKA_BOOTSTRAP, KAFKA_TX_TOPIC


def serialize(tx: dict) -> bytes:
    d = {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in tx.items()}
    return json.dumps(d, default=str).encode("utf-8")


def deserialize(raw: bytes) -> dict:
    return json.loads(raw.decode("utf-8"))


def _kafka():
    try:
        import kafka  # kafka-python
        return kafka
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("kafka-python is not installed: pip install kafka-python") from exc


def run_producer(speed: float = 10.0, limit: int | None = None):
    kafka = _kafka()
    from backend.services.scoring import ScoringService
    from src.data.loader import load_dataset
    svc = ScoringService()
    rows = load_dataset().iloc[svc.warm_rows:].to_dict("records")[:limit]
    prod = kafka.KafkaProducer(bootstrap_servers=KAFKA_BOOTSTRAP, value_serializer=serialize, request_timeout_ms=10000)
    for i, r in enumerate(rows, 1):
        prod.send(KAFKA_TX_TOPIC, r)
        if i % 100 == 0:
            print(f"[producer] published {i} transactions")
        time.sleep(1.0 / speed)
    prod.flush()


def run_consumer():
    kafka = _kafka()
    from backend.services.scoring import ScoringService
    svc = ScoringService()
    cons = kafka.KafkaConsumer(KAFKA_TX_TOPIC, bootstrap_servers=KAFKA_BOOTSTRAP, value_deserializer=deserialize,
                               group_id="fraudwatch-scorer", auto_offset_reset="earliest", enable_auto_commit=True)
    prod = kafka.KafkaProducer(bootstrap_servers=KAFKA_BOOTSTRAP, value_serializer=serialize)
    print(f"[consumer] listening on '{KAFKA_TX_TOPIC}' at {KAFKA_BOOTSTRAP}")
    for msg in cons:
        res = svc.score(msg.value, source="kafka")
        if res["risk_level"] in ("Medium", "High", "Critical") and not res.get("duplicate"):
            prod.send(KAFKA_ALERT_TOPIC, {"transaction_id": res["transaction_id"], "risk_level": res["risk_level"],
                                          "final_score": res["final_score"], "decision": res["decision"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["producer", "consumer"])
    ap.add_argument("--speed", type=float, default=10.0)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    run_producer(a.speed, a.limit) if a.role == "producer" else run_consumer()


if __name__ == "__main__":
    main()

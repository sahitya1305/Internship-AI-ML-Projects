from backend.database.db import Database
from tests.conftest import make_tx


def pred(level="Low", score=5.0):
    return {"ml_probability": 0.1, "graph_risk": 0, "rule_score": 0, "final_score": score, "risk_level": level, "decision": "APPROVE",
            "rule_hits": [], "graph": {}, "features": {"amount": 1.0}, "explanation": {"reasons": ["r"]}, "latency_ms": 1.0, "model_version": "v"}


def test_insert_and_duplicate_ignored(db):
    assert db.save_scored(make_tx(1), pred()) is True
    assert db.save_scored(make_tx(1), pred()) is False
    assert db.overview()["total_transactions"] == 1
    t = db.get_transaction("TT000001")
    assert t["risk_level"] == "Low" and t["features"] == {"amount": 1.0} and t["explanation"]["reasons"] == ["r"]


def test_alert_created_only_for_medium_plus(db):
    db.save_scored(make_tx(1), pred("Low"))
    db.save_scored(make_tx(2), pred("High", 60))
    al = db.list_alerts()
    assert [a["transaction_id"] for a in al] == ["TT000002"]
    assert db.list_alerts(risk_level="Critical") == []


def test_case_lifecycle_notes_feedback_and_persistence(tmp_path):
    path = tmp_path / "p.db"
    d = Database(path)
    d.save_scored(make_tx(1), pred("High", 60))
    c = d.create_case("Look at it", "TT000001", "High", "ann")
    assert c["status"] == "New" and d.list_alerts()[0]["status"] == "case_opened"
    u = d.update_case(c["case_id"], status="Investigating", priority="Critical", note="called customer", author="ann")
    assert u["status"] == "Investigating" and u["priority"] == "Critical" and u["notes"][0]["note"] == "called customer"
    d.add_feedback("TT000001", "fraud", "ann", "confirmed", c["case_id"])
    assert d.feedback_labels() == {"TT000001": 1}
    d2 = Database(path)  # simulated application restart
    again = d2.get_case(c["case_id"])
    assert again["status"] == "Investigating" and len(again["notes"]) == 1 and again["feedback"][0]["label"] == "fraud"
    assert d2.update_case(999, status="Closed") is None


def test_sql_injection_is_inert(db):
    db.save_scored(make_tx(1), pred())
    assert db.list_transactions(customer_id="x' OR '1'='1")[1] == 0
    db.create_case("t'); DROP TABLE cases;--")
    assert len(db.list_cases()) == 1


def test_state_kv_and_monitoring(db):
    db.set_state("k", {"a": 1})
    assert db.get_state("k") == {"a": 1} and db.get_state("missing", 5) == 5
    db.save_monitoring("m", 0.2, "low", "ok", {"x": 1})
    assert db.monitoring_history()[0]["severity"] == "low"

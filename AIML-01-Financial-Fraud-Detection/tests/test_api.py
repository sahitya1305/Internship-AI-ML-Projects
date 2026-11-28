import time

import pytest
from fastapi.testclient import TestClient

import backend.api.main as m


@pytest.fixture()
def client(tmp_path):
    m.init_context(db_path=tmp_path / "api.db")
    with TestClient(m.app) as c:
        yield c
    m.ctx.sim.stop()
    m.ctx.svc = m.ctx.sim = m.ctx.retrain = None


def tx(i=1, **kw):
    d = {"transaction_id": f"API{i:05d}", "customer_id": "C00300", "account_id": "A00300", "type": "PAYMENT", "amount": 42.5,
         "channel": "POS", "merchant_id": "M0001", "device_id": "D00300", "location": "NYC"}
    d.update(kw)
    return d


def test_health(client):
    j = client.get("/health").json()
    assert j["status"] == "ok" and j["model_loaded"] and "SYNTHETIC" in j["dataset"]


def test_swagger_docs_available(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    for p in ["/health", "/api/overview", "/api/score", "/api/score/batch", "/api/transactions", "/api/transactions/{transaction_id}", "/api/alerts",
              "/api/cases", "/api/cases/{case_id}", "/api/feedback", "/api/model/metrics", "/api/model/info", "/api/monitoring/drift",
              "/api/graph", "/api/stream/status", "/api/stream/start", "/api/stream/stop"]:
        assert p in paths, p


def test_score_and_fetch_transaction(client):
    r = client.post("/api/score", json=tx(1))
    assert r.status_code == 200
    j = r.json()
    assert 0 <= j["final_score"] <= 100 and j["risk_level"] in ("Low", "Medium", "High", "Critical") and j["api_latency_ms"] > 0
    t = client.get("/api/transactions/API00001").json()
    assert t["final_score"] == j["final_score"] and "customer_history" in t and "graph_neighbourhood" in t
    assert client.get("/api/transactions/NOPE").status_code == 404


@pytest.mark.parametrize("bad", [{"amount": -5}, {"amount": 0}, {"type": "WIRE"}, {"transaction_id": "bad id!"}, {"channel": "FAX"},
                                 {"customer_id": "x" * 200}, {"amount": "abc"}])
def test_validation_rejects_bad_input(client, bad):
    assert client.post("/api/score", json=tx(2, **bad)).status_code == 422


def test_missing_required_field(client):
    d = tx(3)
    del d["customer_id"]
    assert client.post("/api/score", json=d).status_code == 422


def test_batch_and_limits(client):
    ok = client.post("/api/score/batch", json={"transactions": [tx(i, timestamp=f"2026-01-01T10:{i:02d}:00") for i in range(10, 15)]})
    assert ok.status_code == 200 and ok.json()["count"] == 5
    assert client.post("/api/score/batch", json={"transactions": []}).status_code == 422
    assert client.post("/api/score/batch", json={"transactions": [tx(i) for i in range(501)]}).status_code == 422


def test_listing_filters_and_overview(client):
    client.post("/api/demo/scenario/high_value")
    client.post("/api/score", json=tx(5))
    lst = client.get("/api/transactions", params={"limit": 10, "order": "score"}).json()
    assert lst["total"] == 2 and lst["items"][0]["final_score"] >= lst["items"][1]["final_score"]
    assert client.get("/api/transactions", params={"risk_level": "Critical"}).json()["total"] >= 1
    assert client.get("/api/transactions", params={"limit": 5000}).status_code == 422
    o = client.get("/api/overview").json()
    assert o["total_transactions"] == 2 and "risk_distribution" in o and o["stream"]["mode"] == "local-simulation"
    al = client.get("/api/alerts").json()
    assert al["count"] >= 1 and al["items"][0]["explanation"]["reasons"]
    assert client.get("/api/alerts", params={"risk_level": "Low"}).status_code == 422


def test_case_management_and_feedback_flow(client):
    client.post("/api/demo/scenario/new_device")
    tid = client.get("/api/alerts").json()["items"][0]["transaction_id"]
    c = client.post("/api/cases", json={"title": "Check ATO", "transaction_id": tid, "priority": "High"})
    assert c.status_code == 201
    cid = c.json()["case_id"]
    p = client.patch(f"/api/cases/{cid}", json={"status": "Confirmed Fraud", "note": "customer confirmed"}).json()
    assert p["status"] == "Confirmed Fraud" and p["notes"][0]["note"] == "customer confirmed"
    assert client.patch(f"/api/cases/{cid}", json={"status": "Bogus"}).status_code == 422
    assert client.patch("/api/cases/9999", json={"status": "Closed"}).status_code == 404
    assert client.post("/api/cases", json={"title": "x" * 5, "transaction_id": "NOPE"}).status_code == 404
    f = client.post("/api/feedback", json={"transaction_id": tid, "label": "fraud", "analyst": "ann", "case_id": cid})
    assert f.status_code == 201
    assert client.post("/api/feedback", json={"transaction_id": "NOPE", "label": "fraud"}).status_code == 404
    assert client.get(f"/api/cases/{cid}").json()["feedback"][0]["label"] == "fraud"
    assert len(client.get("/api/cases", params={"status": "Confirmed Fraud"}).json()["items"]) == 1
    assert client.get("/api/cases", params={"status": "Nope"}).status_code == 422
    assert client.get("/api/alerts", params={"status": "confirmed_fraud"}).json()["count"] == 1


def test_model_endpoints(client):
    mi = client.get("/api/model/info").json()
    assert mi["model_name"] == "XGBoost" and "NO trained GNN" in mi["graph_method"] and "Feast NOT used" in mi["feature_store"]
    mt = client.get("/api/model/metrics").json()
    assert mt["models"]["XGBoost"]["test"]["pr_auc"] > 0.5 and "SYNTHETIC" in mt["dataset"]


def test_graph_endpoint(client):
    g = client.get("/api/graph").json()
    assert g["summary"]["nodes"] > 1000 and g["rings"] and "no trained GNN" in g["method"]
    assert g["subgraph"]["nodes"]


def test_drift_endpoint_requires_data_then_works(client):
    assert client.get("/api/monitoring/drift").json()["status"] == "insufficient_data"
    assert client.post("/api/monitoring/drift/simulate").status_code == 409
    client.post("/api/stream/start", json={"speed": 500, "source": "replay"})
    t0 = time.time()
    while client.get("/api/stream/status").json()["processed_this_session"] < 300 and time.time() - t0 < 60:
        time.sleep(0.3)
    client.post("/api/stream/stop")
    d = client.get("/api/monitoring/drift", params={"window": 300, "save": True}).json()
    assert d["status"] == "ok" and d["severity"] in ("low", "moderate", "high") and d["report_id"] >= 1
    s = client.post("/api/monitoring/drift/simulate", params={"window": 300}).json()
    assert s["drift_share"] > d["drift_share"] and "SIMULATED" in s["note"]


def test_stream_start_stop_and_status(client):
    s0 = client.get("/api/stream/status").json()
    assert s0["running"] is False and s0["mode"] == "local-simulation"
    assert client.post("/api/stream/start", json={"speed": 100, "source": "generated"}).json()["running"] is True
    time.sleep(1.5)
    mid = client.get("/api/stream/status").json()
    assert mid["running"] and mid["processed_this_session"] > 0
    end = client.post("/api/stream/stop").json()
    assert end["running"] is False
    assert client.get("/api/overview").json()["total_transactions"] >= end["processed_this_session"]
    assert client.post("/api/stream/start", json={"speed": 0}).status_code == 422


def test_demo_scenarios(client):
    assert len(client.get("/api/demo/scenarios").json()["scenarios"]) == 5
    r = client.post("/api/demo/scenario/rapid").json()
    assert len(r["results"]) == 7
    assert client.post("/api/demo/scenario/bogus").status_code == 404


def test_retrain_requires_confirmation(client):
    assert client.post("/api/model/retrain", json={"confirm": False}).status_code == 400
    assert client.get("/api/model/retrain").json()["status"] in ("never_run", "completed", "failed", "running")


def test_api_key_enforced_when_configured(client, monkeypatch):
    monkeypatch.setattr(m, "API_KEY", "secret-test-key")
    assert client.get("/api/overview").status_code == 401
    assert client.get("/api/overview", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/overview", headers={"X-API-Key": "secret-test-key"}).status_code == 200
    assert client.get("/health").status_code == 200  # health stays open for probes


def test_oversized_body_rejected(client):
    r = client.post("/api/score", content=b"x" * 3_000_000, headers={"content-type": "application/json"})
    assert r.status_code == 413


def test_online_feature_endpoint(client):
    j = client.get("/api/features/customer/C00040").json()
    assert j["cust_txn_count"] > 0 and "Feast not used" in j["backend"]
    assert client.get("/api/features/customer/NOBODY").status_code == 404

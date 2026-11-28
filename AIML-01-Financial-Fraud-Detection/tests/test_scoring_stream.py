import time

from backend.database.db import Database
from backend.services.scoring import ScoringService
from backend.services.streaming import StreamSimulator
from src.streaming.kafka_io import deserialize, serialize
from src.streaming.scenarios import SCENARIOS, build_scenario
from tests.conftest import make_tx


def test_score_returns_complete_result_and_persists(svc):
    r = svc.score(make_tx(1, customer_id="C00040", account_id="A00040"))
    for k in ("ml_probability", "graph_risk", "rule_score", "final_score", "risk_level", "decision", "rule_hits", "explanation", "features"):
        assert k in r
    assert 0 <= r["final_score"] <= 100 and r["explanation"]["method"].startswith("XGBoost")
    assert svc.db.get_transaction("TT000001")["final_score"] == r["final_score"]


def test_duplicate_returns_same_without_double_counting(svc):
    a = svc.score(make_tx(1))
    n = svc.state.n["CX1"]
    b = svc.score(make_tx(1))
    assert b["duplicate"] is True and b["final_score"] == a["final_score"] and svc.state.n["CX1"] == n


def test_preview_does_not_change_state(svc):
    svc.score(make_tx(1))
    n = svc.state.n["CX1"]
    svc.score(make_tx(2), persist=False)
    assert svc.state.n["CX1"] == n and not svc.db.transaction_exists("TT000002")


def test_suspicious_scores_higher_than_normal(svc):
    normal = svc.score(make_tx(1, customer_id="C00500", account_id="A00500", amount=30))
    for i in range(2, 8):  # build some history
        svc.score(make_tx(i, customer_id="C00500", account_id="A00500", amount=30, timestamp=1_750_000_000 + 4000 * i))
    bad = svc.score(make_tx(20, customer_id="C00500", account_id="A00500", type="TRANSFER", amount=9000, device_id="DEVIL",
                            location="LAG", dest_account_id="AEVIL", timestamp=1_750_000_000 + 4000 * 9, old_balance=9500, new_balance=500))
    assert bad["final_score"] > normal["final_score"] + 30 and bad["risk_level"] in ("High", "Critical")
    assert bad["explanation"]["reasons"] and bad["rule_hits"]


def test_restart_replays_persisted_state(db):
    s1 = ScoringService(db)
    for i in range(1, 6):
        s1.score(make_tx(i))
    s2 = ScoringService(db)  # new process over the same database
    assert s2.state.n["CX1"] == s1.state.n["CX1"] and s2.replayed == 5
    assert s2.state.compute(make_tx(9))["cust_txn_count"] == s1.state.compute(make_tx(9))["cust_txn_count"]


def test_feedback_marks_graph_and_persists(svc):
    svc.score(make_tx(1, type="TRANSFER", dest_account_id="AMULE"))
    svc.feedback("TT000001", "fraud", "ann")
    assert {"AX1", "AMULE"} <= svc.graph.known_fraud


def test_batch_scoring(svc):
    out = svc.score_batch([make_tx(i, timestamp=1_750_000_000 + 100 * i) for i in range(1, 6)])
    assert len(out) == 5 and svc.db.overview()["total_transactions"] == 5


def test_demo_scenarios_deterministic_and_meaningful(tmp_path):
    runs = []
    for k in range(2):
        s = ScoringService(Database(tmp_path / f"d{k}.db"))
        runs.append({n: [(r["transaction_id"], round(r["final_score"], 6), r["risk_level"]) for r in
                         (s.score(t, source="demo") for t in build_scenario(n, s.state, 1, s.graph))] for n in SCENARIOS})
    assert runs[0] == runs[1]  # repeatable
    lv = {n: [x[2] for x in runs[0][n]] for n in SCENARIOS}
    assert lv["normal"] == ["Low"]
    assert lv["high_value"][0] in ("High", "Critical") and lv["new_device"][0] in ("High", "Critical")
    assert any(x in ("High", "Critical") for x in lv["rapid"]) and lv["rapid"][0] == "Low"
    assert lv["shared_device"][-1] in ("Medium", "High", "Critical")


def test_stream_simulator_generated_and_replay(svc):
    sim = StreamSimulator(svc)
    sim.start(speed=200, source="generated")
    t0 = time.time()
    while sim.processed < 30 and time.time() - t0 < 20:
        time.sleep(0.1)
    st = sim.stop()
    assert st["running"] is False and st["processed_this_session"] >= 30 and st["errors"] == 0
    assert svc.db.overview()["total_transactions"] >= 30
    sim2 = StreamSimulator(svc)
    sim2.start(speed=200, source="replay")
    t0 = time.time()
    while sim2.processed < 20 and time.time() - t0 < 20:
        time.sleep(0.1)
    sim2.stop()
    assert sim2.cursor >= 20 and sim2.status()["mode"] == "local-simulation"
    cur = sim2.cursor
    assert StreamSimulator(svc).cursor == cur  # cursor persisted in SQLite


def test_stream_speed_is_respected(svc):
    sim = StreamSimulator(svc)
    sim.start(speed=10, source="generated")
    time.sleep(2.0)
    sim.stop()
    assert 8 <= sim.processed <= 30


def test_kafka_message_roundtrip():
    tx = make_tx(1)
    assert deserialize(serialize(tx))["transaction_id"] == "TT000001"


def test_feature_store_offline_and_online(svc, tmp_path):
    import pandas as pd
    from src.feature_store.store import LocalFeatureStore
    from src.features.engineering import FEATURE_COLUMNS
    r = svc.score(make_tx(1, customer_id="C00040", account_id="A00040"))
    fs = LocalFeatureStore(tmp_path / "fs.db", svc.state)
    frame = pd.DataFrame([r["features"]])
    assert fs.materialize(frame, pd.Series(["TT000001"]), pd.Series(["C00040"]), pd.Series([1.0])) == 1
    got = fs.get_historical_features(["TT000001", "missing"])
    assert len(got) == 1 and abs(got.iloc[0]["amount"] - r["features"]["amount"]) < 1e-9 and list(got.columns)[1:] == FEATURE_COLUMNS
    assert list(fs.get_historical_features(["TT000001"], views=["device_location"]).columns)[1:] == ["new_device", "device_change", "new_location", "location_change", "device_shared_accounts"]
    online = fs.get_online_features("C00040")
    assert online["cust_txn_count"] == svc.state.n["C00040"] and fs.get_online_features("nobody") == {}

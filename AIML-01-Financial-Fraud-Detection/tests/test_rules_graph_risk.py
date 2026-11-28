import copy

from src.config import DEFAULT_SETTINGS
from src.features.engineering import FeatureState
from src.graph.store import GraphStore
from src.inference.risk import decision_for, hybrid_score, risk_level
from src.inference.rules import RuleEngine
from tests.conftest import make_tx


def _warm(n=10):
    s = FeatureState()
    for i in range(n):
        s.process(make_tx(i, amount=50.0))
    return s


def test_normal_transaction_triggers_no_rules():
    s = _warm()
    tx = make_tx(50, amount=48.0)
    assert RuleEngine(DEFAULT_SETTINGS["rules"]).evaluate(s.compute(tx), tx) == []


def test_rules_fire_with_explanation_severity_points():
    s = _warm()
    tx = make_tx(50, amount=6000.0, type="TRANSFER", device_id="DNEW", location="LAG", dest_account_id="AZ", old_balance=6500, new_balance=500)
    hits = RuleEngine(DEFAULT_SETTINGS["rules"]).evaluate(s.compute(tx), tx)
    names = {h["rule"] for h in hits}
    assert {"LARGE_AMOUNT", "AMOUNT_VS_AVERAGE", "NEW_DEVICE", "NEW_LOCATION", "ACCOUNT_TAKEOVER_PATTERN", "BALANCE_DRAIN"} <= names
    for h in hits:
        assert h["explanation"] and h["severity"] in ("Low", "Medium", "High", "Critical") and h["points"] > 0
    assert RuleEngine.score(hits) <= 100


def test_rules_configurable():
    s = _warm()
    tx = make_tx(50, amount=6000.0)
    cfg = copy.deepcopy(DEFAULT_SETTINGS["rules"])
    cfg["large_amount"]["enabled"] = False
    assert "LARGE_AMOUNT" not in {h["rule"] for h in RuleEngine(cfg).evaluate(s.compute(tx), tx)}
    cfg["large_amount"].update(enabled=True, threshold=100000)
    assert "LARGE_AMOUNT" not in {h["rule"] for h in RuleEngine(cfg).evaluate(s.compute(tx), tx)}


def test_rapid_and_structuring_rules():
    s = FeatureState()
    for i in range(5):
        s.process(make_tx(i, timestamp=1_750_000_000.0 + 10 * i))
    tx = make_tx(9, timestamp=1_750_000_000.0 + 60)
    assert "RAPID_TRANSACTIONS" in {h["rule"] for h in RuleEngine(DEFAULT_SETTINGS["rules"]).evaluate(s.compute(tx), tx)}
    s = FeatureState()
    for i in range(3):
        s.process(make_tx(i, amount=9500.0, type="TRANSFER", dest_account_id="AZ", timestamp=1_750_000_000.0 + 600 * i))
    tx = make_tx(9, amount=9600.0, type="TRANSFER", dest_account_id="AZ", timestamp=1_750_000_000.0 + 2000)
    assert "STRUCTURING" in {h["rule"] for h in RuleEngine(DEFAULT_SETTINGS["rules"]).evaluate(s.compute(tx), tx)}


def _graph():
    g = GraphStore()
    for i, a in enumerate(["A1", "A2", "A3"]):
        g.add_transaction(make_tx(i, customer_id="C" + a[1:], account_id=a, device_id="DSHARED", card_id="K" + a))
    g.add_transaction(make_tx(9, customer_id="C9", account_id="A9", device_id="DALONE"))
    return g


def test_shared_device_risk_and_rings():
    g = _graph()
    assert g.risk(make_tx(20, account_id="A9", device_id="DALONE"))["graph_risk"] == 0
    r = g.risk(make_tx(21, account_id="A4", device_id="DSHARED"))
    assert r["graph_risk"] >= 40 and len(r["shared_device_accounts"]) == 3
    rings = g.refresh_rings()
    assert len(rings) == 1 and set(rings[0]["accounts"]) == {"A1", "A2", "A3"}
    assert g.risk(make_tx(22, account_id="A1", device_id="DSHARED"))["ring_id"] == 1


def test_known_fraud_link_and_mule_fan_in():
    g = _graph()
    g.mark_fraud({"A1"})
    r = g.risk(make_tx(30, account_id="A7", device_id="DSHARED"))
    assert r["linked_fraud_accounts"] == ["A1"] and r["graph_risk"] >= 35 + 40
    m = GraphStore()
    for k in range(9):
        m.add_transaction(make_tx(k, customer_id=f"C{k}", account_id=f"A{k}", type="TRANSFER", dest_account_id="MULE", device_id=f"D{k}"))
    assert m.risk(make_tx(50, account_id="A50", type="TRANSFER", dest_account_id="MULE", device_id="D50"))["graph_risk"] > 0
    assert m.mule_candidates()[0]["account_id"] == "MULE"


def test_subgraph_contains_neighbours():
    g = _graph()
    sub = g.subgraph(account="A1")
    kinds = {n["kind"] for n in sub["nodes"]}
    assert {"account", "device", "card"} <= kinds and any(e["rel"] == "USES_DEVICE" for e in sub["edges"])


def test_hybrid_score_weights_and_levels():
    w = {"ml": 0.8, "graph": 0.05, "rules": 0.15}
    assert hybrid_score(0.0, 0, 0, w) == 0 and hybrid_score(1, 100, 100, w) == 100
    assert abs(hybrid_score(1, 0, 0, w) - 80) < 1e-9
    assert hybrid_score(0.5, 0, 0, {"ml": 1, "graph": 1, "rules": 1}) < hybrid_score(0.5, 100, 0, {"ml": 1, "graph": 1, "rules": 1})
    t = {"medium": 20, "high": 40, "critical": 70}
    assert [risk_level(x, t) for x in (5, 25, 45, 90)] == ["Low", "Medium", "High", "Critical"]
    assert decision_for("Critical") == "BLOCK" and decision_for("Low") == "APPROVE"

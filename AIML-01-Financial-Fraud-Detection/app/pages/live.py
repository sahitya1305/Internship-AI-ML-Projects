import pandas as pd
import streamlit as st

from app.components import api
from app.components.theme import badge, header, note, style_levels, TEAL, AMBER


def _controls():
    st_ = api.get("/api/stream/status")
    c = st.columns([1, 1, 2, 2])
    speed = c[2].slider("Speed (transactions/second)", 1, 100, int(st_["speed_tps"]) or 5)
    source = c[3].selectbox("Source", ["replay", "generated"], help="replay = held-out dataset rows (labelled); generated = new synthetic events")
    if c[0].button("Start stream", type="primary", disabled=st_["running"], width="stretch"):
        api.post("/api/stream/start", {"speed": speed, "source": source})
        st.rerun()
    if c[1].button("Stop stream", disabled=not st_["running"], width="stretch"):
        api.post("/api/stream/stop")
        st.rerun()
    if st_["running"] and abs(speed - st_["speed_tps"]) > 0.5:
        api.post("/api/stream/start", {"speed": speed, "source": st_["source"]})
    return st_


@st.fragment(run_every=2)
def _feed():
    s = api.get("/api/stream/status")
    c = st.columns(5)
    c[0].markdown("**Status**<br>" + (badge("RUNNING", TEAL) if s["running"] else badge("STOPPED", "#94a3b8")), unsafe_allow_html=True)
    c[1].metric("Processed (session)", s["processed_this_session"])
    c[2].metric("Alerts (session)", s["alerts_this_session"])
    c[3].metric("Replay cursor", f"{s['replay_cursor']:,} / {s['replay_total'] or '?'}")
    c[4].metric("Errors", s["errors"])
    d = api.get("/api/transactions", limit=25)
    rows = pd.DataFrame(d["items"])
    if rows.empty:
        st.info("No transactions yet.")
        return
    seen = st.session_state.get("seen_alert_ids", set())
    for r in d["items"][:10]:
        if r["risk_level"] in ("High", "Critical") and r["transaction_id"] not in seen:
            seen.add(r["transaction_id"])
            if st.session_state.get("toasts_ready"):
                st.toast(f"{r['risk_level']} risk: {r['transaction_id']} score {r['final_score']:.0f}", icon="🚨")
    st.session_state["seen_alert_ids"], st.session_state["toasts_ready"] = seen, True
    view = rows[["transaction_id", "timestamp", "customer_id", "amount", "merchant_id", "type", "final_score", "risk_level", "decision"]].rename(
        columns={"merchant_id": "merchant", "final_score": "risk_score"})
    view["merchant"] = view["merchant"].replace("", "-")
    view["risk_score"] = view["risk_score"].round(1)
    st.dataframe(style_levels(view), width="stretch", hide_index=True, height=640)
    if s["last_error"]:
        st.warning(s["last_error"])


def render():
    header("Live Transaction Monitor", "Transactions flow through feature engineering, the XGBoost model, graph risk and the rule engine in real time.")
    note("<b>Streaming mode: LOCAL SIMULATION</b> (a processing thread inside the API). Kafka is <b>not</b> used here; "
         "the optional Kafka producer/consumer in <code>src/streaming/kafka_io.py</code> is not verified.")
    st.write("")
    _controls()
    _feed()
    st.divider()
    st.subheader("Deterministic demo scenarios")
    sc = api.get("/api/demo/scenarios")["scenarios"]
    cols = st.columns(len(sc))
    for col, s in zip(cols, sc):
        if col.button(s["name"].replace("_", " ").title(), width="stretch", help=s["description"]):
            res = api.post(f"/api/demo/scenario/{s['name']}")
            st.session_state["scenario_result"] = res
    if "scenario_result" in st.session_state:
        res = st.session_state["scenario_result"]
        st.caption(res["description"])
        df = pd.DataFrame([{"transaction_id": r["transaction_id"], "ml_probability": round(r["ml_probability"], 3), "rule_score": r["rule_score"],
                            "graph_risk": r["graph_risk"], "risk_score": round(r["final_score"], 1), "risk_level": r["risk_level"],
                            "decision": r["decision"], "rules": ", ".join(h["rule"] for h in r["rule_hits"])} for r in res["results"]])
        st.dataframe(style_levels(df), width="stretch", hide_index=True)

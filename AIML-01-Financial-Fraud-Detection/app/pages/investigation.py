import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import api
from app.components.charts import gauge, network
from app.components.theme import AMBER, TEAL, header, level_badge, style_levels
from app.pages.alerts import action_panel
from src.data.eda import _layout


def render():
    header("Transaction Investigation", "Drill into one transaction: scores, explanation, rules, graph relationships and customer history.")
    recent = api.get("/api/transactions", limit=40, order="score")["items"]
    c = st.columns([2, 2])
    typed = c[0].text_input("Transaction ID", st.session_state.get("inv_tid", ""), placeholder="e.g. T00105471")
    pick = c[1].selectbox("...or pick a high-scoring transaction", [""] + [r["transaction_id"] for r in recent])
    tid = typed or pick
    if not tid:
        st.info("Enter or select a transaction.")
        return
    try:
        t = api.get(f"/api/transactions/{tid}")
    except api.ApiError as e:
        st.error(str(e))
        return
    st.markdown(f"### {tid}  {level_badge(t['risk_level'])}  &nbsp; Decision: **{t['decision']}**", unsafe_allow_html=True)
    a, b, c3, d = st.columns(4)
    thr = t["explanation"].get("thresholds")
    a.plotly_chart(gauge(t["final_score"], "Final risk score", thr), width="stretch")
    b.plotly_chart(gauge(t["ml_prob"] * 100, "Model probability (%)", thr), width="stretch")
    c3.plotly_chart(gauge(t["graph_risk"], "Graph risk", thr), width="stretch")
    d.plotly_chart(gauge(t["rule_score"], "Rule score", thr), width="stretch")
    l, r = st.columns(2)
    with l:
        st.markdown("**Transaction details**")
        det = {k: t[k] for k in ["timestamp", "customer_id", "account_id", "type", "amount", "channel", "device_id", "location",
                                 "merchant_id", "dest_account_id", "old_balance", "new_balance", "latency_ms"]}
        det["ground_truth_label (synthetic)"] = t.get("label")
        st.dataframe(pd.DataFrame({"field": det.keys(), "value": [str(v) for v in det.values()]}), hide_index=True, width="stretch")
    with r:
        st.markdown("**Explanation: reasons for the score**")
        for x in t["explanation"].get("reasons", []) or ["No elevated risk signals."]:
            st.markdown(f"- {x}")
        top = t["explanation"].get("top_features", [])
        if top:
            df = pd.DataFrame(top).sort_values("contribution")
            fig = go.Figure(go.Bar(x=df.contribution, y=df.feature, orientation="h",
                                   marker_color=[AMBER if v > 0 else TEAL for v in df.contribution]))
            st.plotly_chart(_layout(fig, f"Model feature contributions ({t['explanation']['method']})", 330), width="stretch")
    st.markdown("**Rule triggers**")
    rules = t.get("rules") or []
    st.dataframe(pd.DataFrame(rules) if rules else pd.DataFrame({"rule": ["No rules triggered"]}), hide_index=True, width="stretch")
    with st.expander("All feature values used by the model"):
        f = pd.DataFrame({"feature": t["features"].keys(), "value": [round(v, 4) for v in t["features"].values()]})
        st.dataframe(f, hide_index=True, width="stretch", height=300)
    g = t["graph"]
    st.markdown("**Graph relationships**")
    cc = st.columns(3)
    cc[0].write("Accounts sharing the device: " + (", ".join(g.get("shared_device_accounts", [])) or "none"))
    cc[1].write("Linked confirmed-fraud accounts: " + (", ".join(g.get("linked_fraud_accounts", [])) or "none"))
    cc[2].write(f"Device-sharing cluster: {g.get('ring_id') or 'none'}")
    st.plotly_chart(network(t["graph_neighbourhood"], 480, "Neighbourhood of the sending account"), width="stretch")
    st.markdown("**Customer transaction history**")
    h = pd.DataFrame(t["customer_history"])
    if not h.empty:
        h["final_score"] = h["final_score"].round(1)
        st.dataframe(style_levels(h), hide_index=True, width="stretch", height=260)
    action_panel(tid, "inv")

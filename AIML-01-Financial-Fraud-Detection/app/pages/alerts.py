import pandas as pd
import streamlit as st

from app.components import api
from app.components.theme import header, level_badge, style_levels


def action_panel(tid: str, key: str):
    """Create case / record feedback for a transaction (shared with Investigation page)."""
    with st.expander("Analyst actions", expanded=False):
        a, b = st.columns(2)
        title = a.text_input("Case title", f"Investigate {tid}", key=f"t_{key}")
        prio = a.selectbox("Priority", ["Low", "Medium", "High", "Critical"], index=2, key=f"p_{key}")
        if a.button("Create case", key=f"c_{key}"):
            c = api.post("/api/cases", {"title": title, "transaction_id": tid, "priority": prio, "assignee": "analyst"})
            st.success(f"Case #{c['case_id']} created")
        label = b.radio("Analyst verdict", ["fraud", "legitimate"], horizontal=True, key=f"l_{key}")
        comment = b.text_input("Comment", key=f"m_{key}")
        if b.button("Record feedback", key=f"f_{key}"):
            api.post("/api/feedback", {"transaction_id": tid, "label": label, "analyst": "analyst", "comment": comment})
            st.success("Feedback stored (used by controlled retraining)")


def render():
    header("Fraud Alerts", "Medium, High and Critical alerts with the evidence behind each one.")
    c = st.columns(4)
    level = c[0].selectbox("Risk level", ["All", "Critical", "High", "Medium"])
    status = c[1].selectbox("Status", ["All", "open", "case_opened", "confirmed_fraud", "false_positive"])
    order = c[2].selectbox("Sort by", ["Highest score", "Most recent"])
    limit = c[3].slider("Rows", 10, 500, 100)
    d = api.get("/api/alerts", risk_level=None if level == "All" else level, status=None if status == "All" else status,
                limit=limit, order="score" if order == "Highest score" else "recent")
    items = d["items"]
    counts = pd.Series([i["risk_level"] for i in items]).value_counts()
    m = st.columns(3)
    for col, lv in zip(m, ["Critical", "High", "Medium"]):
        col.metric(f"{lv} alerts shown", int(counts.get(lv, 0)))
    if not items:
        st.info("No alerts match the filters.")
        return
    df = pd.DataFrame(items)[["alert_id", "transaction_id", "timestamp", "customer_id", "type", "amount", "ml_prob", "graph_risk",
                              "rule_score", "final_score", "risk_level", "status"]]
    df[["ml_prob", "final_score"]] = df[["ml_prob", "final_score"]].round(3)
    st.dataframe(style_levels(df), width="stretch", hide_index=True, height=330)
    sel = st.selectbox("Inspect alert", [i["transaction_id"] for i in items])
    a = next(i for i in items if i["transaction_id"] == sel)
    st.markdown(f"### {sel}  {level_badge(a['risk_level'])}", unsafe_allow_html=True)
    c = st.columns(4)
    c[0].metric("Final risk score", f"{a['final_score']:.1f}")
    c[1].metric("Model fraud probability", f"{a['ml_prob']:.1%}")
    c[2].metric("Graph risk", f"{a['graph_risk']:.0f}")
    c[3].metric("Rule score", f"{a['rule_score']:.0f}")
    l, r = st.columns(2)
    l.markdown("**Rule triggers**")
    rules = a.get("rules") or []
    l.dataframe(pd.DataFrame(rules) if rules else pd.DataFrame({"rule": ["none"]}), hide_index=True, width="stretch")
    r.markdown("**Reasons for flagging**")
    for x in (a.get("explanation") or {}).get("reasons", []):
        r.markdown(f"- {x}")
    action_panel(sel, "alert")

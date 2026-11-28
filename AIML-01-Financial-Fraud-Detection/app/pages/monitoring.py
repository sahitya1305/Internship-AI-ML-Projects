import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from app.components import api
from app.components.theme import AMBER, LEVEL_COLOR, MUTED, RED, TEAL, badge, header, note
from src.data.eda import _layout

SEV = {"low": "#22c55e", "moderate": AMBER, "high": RED, "unknown": MUTED}


def _show(res: dict):
    if res["status"] != "ok":
        st.info(res["message"])
        return
    c = st.columns(4)
    c[0].markdown("**Drift severity**<br>" + badge(res["severity"].upper(), SEV[res["severity"]]), unsafe_allow_html=True)
    c[1].metric("Drifted feature share", f"{res['drift_share']:.0%}")
    c[2].metric("Predicted-fraud rate (ref / now)", f"{res['predicted_fraud_rate_reference']:.2%} / {res['predicted_fraud_rate_current']:.2%}")
    c[3].metric("Rows compared", f"{res['rows_reference']:,} vs {res['rows_current']:,}")
    st.markdown(f"**Recommended action:** {res['recommendation']}")
    f = pd.DataFrame(res["features"])
    fig = go.Figure(go.Bar(x=f.feature, y=f.psi, marker_color=[RED if l == "alert" else AMBER if l == "warn" else TEAL for l in f.level]))
    fig.add_hline(y=0.25, line_dash="dash", line_color=RED)
    fig.add_hline(y=0.1, line_dash="dot", line_color=AMBER)
    st.plotly_chart(_layout(fig, "Population Stability Index per feature (0.1 warn / 0.25 alert)", 340), width="stretch")
    dist = res.get("distributions", {})
    if dist:
        cols = st.columns(3)
        for i, (feat, d) in enumerate(dist.items()):
            mid = [(a + b) / 2 for a, b in zip(d["edges"][:-1], d["edges"][1:])]
            r, cur = pd.Series(d["reference"]), pd.Series(d["current"])
            fig = go.Figure()
            fig.add_scatter(x=mid, y=r / max(r.sum(), 1), name="reference", line=dict(color=TEAL))
            fig.add_scatter(x=mid, y=cur / max(cur.sum(), 1), name="current", line=dict(color=AMBER))
            cols[i % 3].plotly_chart(_layout(fig, feat, 240), width="stretch")
    with st.expander("Feature drift table, missing values and alerts"):
        st.dataframe(f, hide_index=True, width="stretch")
        st.write("Missing values in current window:", res["missing_values_current"] or "none")
        for a in res["alerts"]:
            st.warning(a)


def render():
    header("Data Quality & Monitoring", "Reference (training period) vs the most recent scored transactions.")
    note("Numbers come from a <b>PSI + KS statistical</b> module. An <b>Evidently AI</b> HTML report can also be generated on demand.")
    window = st.slider("Recent window (transactions)", 200, 10000, 2000, step=200)
    c = st.columns(4)
    run = c[0].button("Analyse drift", type="primary")
    save = c[1].button("Analyse and save report")
    stress = c[2].button("Drift stress test (simulated shift)")
    ev = c[3].button("Generate Evidently report")
    try:
        if stress:
            res = api.post("/api/monitoring/drift/simulate", window=window)
            st.warning(res["note"])
        else:
            res = api.get("/api/monitoring/drift", window=window, save=save or None, evidently=ev or None)
        _show(res)
        if ev:
            e = res.get("evidently", {})
            if e.get("available"):
                st.success(f"Evidently {e['version']} report generated")
                components.html(open(e["html"], encoding="utf-8").read(), height=700, scrolling=True)
            else:
                st.error(f"Evidently unavailable: {e.get('error')}. The statistical fallback above is still valid.")
        hist = res.get("history") or api.get("/api/monitoring/drift", window=window)["history"]
        if hist:
            st.subheader("Saved monitoring events")
            st.dataframe(pd.DataFrame(hist), hide_index=True, width="stretch")
    except api.ApiError as e:
        st.error(str(e))
    st.divider()
    st.subheader("Controlled retraining")
    st.caption("Retraining is never automatic. It refits the models on the dataset with analyst feedback labels applied, then hot-reloads the model.")
    rs = api.get("/api/model/retrain")
    st.json(rs)
    ok = st.checkbox("I understand this replaces the active model")
    if st.button("Trigger retraining", disabled=not ok):
        api.post("/api/model/retrain", {"confirm": True})
        st.rerun()

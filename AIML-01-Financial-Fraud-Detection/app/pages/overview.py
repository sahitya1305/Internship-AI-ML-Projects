import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components import api
from app.components.charts import level_bar
from app.components.theme import AMBER, RED, TEAL, card, header, money
from src.data.eda import _layout


@st.fragment(run_every=5)
def _body():
    o = api.get("/api/overview")
    c = st.columns(4)
    card(c[0], "Total transactions", f"{o['total_transactions']:,}", "scored through the pipeline")
    card(c[1], "Flagged (High/Critical)", f"{o['flagged_transactions']:,}", f"{o['critical_transactions']} critical", AMBER)
    card(c[2], "Ground-truth fraud", f"{o['actual_fraud_transactions']:,}", f"fraud rate {o['fraud_rate']:.2%} (synthetic labels)", RED)
    card(c[3], "Fraud amount", money(o["fraud_amount"]), f"{o['frauds_caught']} caught by High/Critical")
    st.write("")
    c = st.columns(4)
    card(c[0], "Average risk score", f"{o['avg_risk_score']:.1f}", "0-100 hybrid score")
    lat = o["avg_latency_ms"]
    card(c[1], "Scoring latency", f"{lat:.1f} ms" if lat is not None else "NOT MEASURED",
         f"p95 {o['p95_latency_ms']:.1f} ms (features+model+graph+rules)" if o["p95_latency_ms"] else "")
    card(c[2], "Open alerts / cases", f"{o['open_alerts']} / {o['open_cases']}", "Medium+ alerts; New/Investigating cases")
    card(c[3], "Est. prevented loss", money(o["estimated_prevented_loss"]), "illustrative - see assumption below", TEAL)
    st.caption("Assumption: " + o["prevented_loss_assumption"])
    ts = pd.DataFrame(o["timeseries"])
    if ts.empty:
        st.info("No transactions yet. Start the stream on the Live Monitor page.")
        return
    ts["bucket"] = pd.to_datetime(ts["bucket"])
    a, b = st.columns(2)
    f = go.Figure(go.Bar(x=ts.bucket, y=ts.transactions, marker_color=TEAL))
    a.plotly_chart(_layout(f, "Transactions over time (hourly, by transaction timestamp)"), width="stretch")
    f = go.Figure()
    f.add_scatter(x=ts.bucket, y=ts.fraud, name="Ground-truth fraud", line=dict(color=RED))
    f.add_scatter(x=ts.bucket, y=ts.flagged, name="Flagged High/Critical", line=dict(color=AMBER, dash="dot"))
    b.plotly_chart(_layout(f, "Fraud trend"), width="stretch")
    a, b, c3 = st.columns(3)
    n_f = o["actual_fraud_transactions"]
    fig = px.pie(names=["Legitimate", "Fraud"], values=[o["total_transactions"] - n_f, n_f], hole=.55,
                 color_discrete_sequence=[TEAL, RED])
    a.plotly_chart(_layout(fig, "Fraud vs legitimate", 320), width="stretch")
    bt = pd.DataFrame(o["by_type"])
    fig = px.bar(bt, x="type", y=["fraud", "flagged"], barmode="group", color_discrete_sequence=[RED, AMBER])
    b.plotly_chart(_layout(fig, "Fraud and flagged by transaction type", 320), width="stretch")
    c3.plotly_chart(level_bar(o["risk_distribution"], 320), width="stretch")
    fig = go.Figure(go.Scatter(x=ts.bucket, y=ts.volume, fill="tozeroy", line=dict(color="#60a5fa")))
    st.plotly_chart(_layout(fig, "Transaction volume (amount per hour)", 280), width="stretch")


def render():
    header("Executive Overview", "Live KPIs computed from transactions scored and stored by the platform.")
    _body()

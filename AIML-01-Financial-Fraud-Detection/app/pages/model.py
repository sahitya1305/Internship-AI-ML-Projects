import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components import api
from app.components.theme import AMBER, RED, TEAL, header, synthetic_note
from src.config import REPORTS_DIR
from src.data.eda import _layout


def render():
    header("Model Performance", "Metrics loaded from models/metrics.json (the same model the API serves). Chronological hold-out test set.")
    synthetic_note()
    m = api.get("/api/model/metrics")
    info = api.get("/api/model/info")
    st.caption(f"Active model: **{info['model_name']}** version `{info['active_version']}` | tracking: {m.get('experiment_tracking')}")
    rows = []
    for n, r in m["models"].items():
        t = r["test"]
        rows.append({"model": n, "precision": t["precision"], "recall": t["recall"], "f1": t["f1"], "roc_auc": t["roc_auc"],
                     "pr_auc": t["pr_auc"], "false_positive_rate": t["false_positive_rate"], "train_seconds": r["train_seconds"]})
    h = m["hybrid"]["test"]
    rows.append({"model": "Hybrid (ML+graph+rules)", "precision": h["precision"], "recall": h["recall"], "f1": h["f1"], "roc_auc": h["roc_auc"],
                 "pr_auc": h["pr_auc"], "false_positive_rate": h["false_positive_rate"], "train_seconds": None})
    df = pd.DataFrame(rows)
    st.subheader("Model comparison (test set)")
    st.dataframe(df.style.format({c: "{:.4f}" for c in df.columns if c not in ("model", "train_seconds")}, na_rep="-"), hide_index=True, width="stretch")
    st.caption("Accuracy is deliberately not reported: with ~1.3% fraud, predicting 'legitimate' always would score ~98.7%.")
    a, b = st.columns(2)
    sel = a.selectbox("Confusion matrix for", list(m["models"]) + ["Hybrid"], index=2)
    cm = (h if sel == "Hybrid" else m["models"][sel]["test"])["confusion_matrix"]
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig = px.imshow(z, text_auto=True, x=["Pred legit", "Pred fraud"], y=["Actual legit", "Actual fraud"], color_continuous_scale="Tealgrn")
    a.plotly_chart(_layout(fig, "Confusion matrix", 340), width="stretch")
    imp = pd.Series(m["feature_importance"]).head(15)[::-1]
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=TEAL))
    b.plotly_chart(_layout(fig, "XGBoost feature importance (gain)", 340), width="stretch")
    st.subheader("Threshold analysis")
    which = st.radio("Score", ["XGBoost probability", "Hybrid score (0-100)"], horizontal=True)
    tt = pd.DataFrame(m["models"]["XGBoost"]["threshold_table_test"] if which.startswith("XGB") else m["hybrid"]["threshold_table_test"])
    fig = go.Figure()
    for c, col in (("precision", TEAL), ("recall", AMBER), ("f1", "#a78bfa"), ("false_positive_rate", RED)):
        fig.add_scatter(x=tt.threshold, y=tt[c], name=c, line=dict(color=col))
    st.plotly_chart(_layout(fig, "Precision / recall / F1 / FPR vs threshold", 340), width="stretch")
    st.dataframe(tt.round(4), hide_index=True, width="stretch", height=230)
    st.caption(f"Risk-level cut-offs in use: {info['risk_thresholds']} | hybrid weights: {info['hybrid_weights']}")
    img = REPORTS_DIR / "evaluation" / "pr_curves.png"
    if img.exists():
        st.image(str(img), caption="Precision-recall curves (test set, synthetic data)", width=560)
    st.subheader("Measured performance")
    st.json(m["performance"])

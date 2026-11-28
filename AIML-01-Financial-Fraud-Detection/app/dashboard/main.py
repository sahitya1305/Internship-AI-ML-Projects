"""FRAUDWATCH AI dashboard entry point.   streamlit run app/dashboard/main.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

st.set_page_config(page_title="FRAUDWATCH AI", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

from app.components import api, theme  # noqa: E402
from app.pages import alerts, cases, dataset, investigation, live, model, monitoring, network, overview  # noqa: E402

PAGES = {
    "Executive Overview": overview, "Live Transaction Monitor": live, "Fraud Alerts": alerts,
    "Transaction Investigation": investigation, "Fraud Network Graph": network, "Case Management": cases,
    "Model Performance": model, "Data Quality & Monitoring": monitoring, "Dataset Explorer": dataset,
}

theme.inject()
with st.sidebar:
    st.markdown("<div class='fw-brand'>FRAUDWATCH AI</div><div class='fw-sub'>Real-time financial fraud detection</div>", unsafe_allow_html=True)
    st.write("")
    page = st.radio("Navigate", list(PAGES), label_visibility="collapsed")
    st.divider()
    h = api.health()
    if h and h.get("model_loaded"):
        st.markdown(theme.badge("API online", theme.TEAL) + " " + theme.badge("Stream running" if h.get("stream_running") else "Stream stopped",
                    theme.AMBER if not h.get("stream_running") else theme.TEAL), unsafe_allow_html=True)
        st.caption(f"Model {h['model_version']}")
    else:
        st.markdown(theme.badge("API offline", theme.RED), unsafe_allow_html=True)
    st.caption("Streaming mode: local simulation (Kafka optional, unverified)")
    st.caption("Data: SYNTHETIC. Internship prototype, not a production banking system.")

if not (h and h.get("model_loaded")):
    st.error("The API is not reachable or no model is loaded. Run `python run.py setup` then `python run.py` (or `python run.py api`).")
    if page != "Dataset Explorer":
        st.stop()
try:
    PAGES[page].render()
except api.ApiError as exc:
    st.error(str(exc))

"""FRAUDWATCH AI visual theme + small UI helpers."""
from __future__ import annotations

import pandas as pd
import streamlit as st

NAVY, PANEL, TEAL, AMBER, RED, MUTED = "#0b132b", "#131c3a", "#2dd4bf", "#f59e0b", "#ef4444", "#94a3b8"
LEVEL_COLOR = {"Low": "#22c55e", "Medium": AMBER, "High": "#f97316", "Critical": RED}

CSS = f"""
<style>
.block-container {{padding-top: 2rem; padding-bottom: 2rem; max-width: 1500px;}}
section[data-testid="stSidebar"] {{background: #0a1024; border-right: 1px solid #1e2a4f;}}
h1, h2, h3 {{letter-spacing: -0.01em;}}
.fw-brand {{font-size: 1.35rem; font-weight: 800; letter-spacing: .08em; color: {TEAL};}}
.fw-sub {{color: {MUTED}; font-size: .78rem; margin-top: -4px;}}
.fw-card {{background: linear-gradient(160deg,#16214a 0%,{PANEL} 100%); border: 1px solid #243262; border-radius: 12px;
          padding: 14px 16px; height: 100%;}}
.fw-card .lbl {{color: {MUTED}; font-size: .74rem; text-transform: uppercase; letter-spacing: .06em;}}
.fw-card .val {{font-size: 1.65rem; font-weight: 700; color: #f8fafc; line-height: 1.25;}}
.fw-card .sub {{color: {MUTED}; font-size: .72rem;}}
.fw-badge {{display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .75rem; font-weight: 600;}}
.fw-note {{border-left: 3px solid {AMBER}; background: #1c2540; padding: 8px 12px; border-radius: 4px; color: #cbd5e1; font-size: .83rem;}}
.fw-title {{font-size: 1.6rem; font-weight: 700; margin-bottom: 2px;}}
.fw-desc {{color: {MUTED}; margin-bottom: 14px;}}
div[data-testid="stMetric"] {{background: {PANEL}; border: 1px solid #243262; padding: 10px 14px; border-radius: 10px;}}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, desc: str = ""):
    st.markdown(f"<div class='fw-title'>{title}</div><div class='fw-desc'>{desc}</div>", unsafe_allow_html=True)


def card(col, label: str, value: str, sub: str = "", color: str | None = None):
    style = f" style='color:{color}'" if color else ""
    col.markdown(f"<div class='fw-card'><div class='lbl'>{label}</div><div class='val'{style}>{value}</div>"
                 f"<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)


def badge(text: str, color: str) -> str:
    return f"<span class='fw-badge' style='background:{color}22;color:{color};border:1px solid {color}66'>{text}</span>"


def level_badge(level: str) -> str:
    return badge(level, LEVEL_COLOR.get(level, MUTED))


def note(text: str):
    st.markdown(f"<div class='fw-note'>{text}</div>", unsafe_allow_html=True)


def synthetic_note():
    note("Results shown come from a <b>SYNTHETIC</b>, locally generated dataset - not real banking data. "
         "This is an internship prototype, not a production fraud-prevention system.")


def style_levels(df: pd.DataFrame, col: str = "risk_level"):
    def colour(v):
        c = LEVEL_COLOR.get(v)
        return f"background-color:{c}33;color:{c};font-weight:600" if c else ""
    return df.style.map(colour, subset=[col]) if col in df.columns else df.style


def money(x) -> str:
    return f"{x:,.0f}" if x is not None else "-"

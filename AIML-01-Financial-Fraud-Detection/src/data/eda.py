"""Exploratory data analysis: statistics (JSON-safe) and Plotly figures."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import REPORTS_DIR

NAVY, TEAL, AMBER, RED = "#0b132b", "#2dd4bf", "#f59e0b", "#ef4444"


def _layout(fig, title=None, h=360):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(text=title, x=0.02, xanchor="left") if title else None,
        height=h,
        autosize=True,
        margin=dict(l=20, r=20, t=55, b=35),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        )
    )
    return fig


def compute_eda(df: pd.DataFrame) -> dict:
    """Dataset overview, quality report and behaviour statistics."""
    has_label = "is_fraud" in df.columns
    n = len(df)
    fraud = int(df["is_fraud"].sum()) if has_label else 0
    amt = df["amount"]
    out = {
        "total_transactions": n,
        "fraud_cases": fraud,
        "legitimate_transactions": n - fraud,
        "fraud_percentage": round(100 * fraud / n, 4) if n else 0.0,
        "missing_values": {c: int(v) for c, v in df.isna().sum().items() if v},
        "empty_string_cells": {c: int((df[c] == "").sum()) for c in df.columns
                               if df[c].dtype == object and (df[c] == "").any()},
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_transaction_ids": int(df["transaction_id"].duplicated().sum()),
        "amount_stats": {k: round(float(v), 2) for k, v in amt.describe().items()},
        "unique_customers": int(df["customer_id"].nunique()),
        "unique_devices": int(df["device_id"].nunique()) if "device_id" in df else 0,
        "date_range": [str(df["timestamp"].min()), str(df["timestamp"].max())],
    }
    if has_label:
        out["amount_stats_by_class"] = {
            ("fraud" if k else "legitimate"): {a: round(float(b), 2) for a, b in g["amount"].describe().items()}
            for k, g in df.groupby("is_fraud")}
        out["fraud_by_type"] = {k: {"transactions": int(v["n"]), "fraud": int(v["f"]),
                                    "fraud_rate_pct": float(round(100 * v["f"] / v["n"], 3))}
                                for k, v in df.groupby("type")["is_fraud"].agg(n="size", f="sum").iterrows()}
        if "fraud_scenario" in df:
            out["fraud_by_scenario"] = {k: int(v) for k, v in
                                        df[df.is_fraud == 1]["fraud_scenario"].value_counts().items()}
    per_cust = df.groupby("customer_id")["amount"].agg(["size", "mean"])
    out["customer_behaviour"] = {"avg_txns_per_customer": round(float(per_cust["size"].mean()), 2),
                                 "median_txns_per_customer": float(per_cust["size"].median()),
                                 "max_txns_per_customer": int(per_cust["size"].max())}
    return out


def eda_figures(df: pd.DataFrame) -> dict[str, go.Figure]:
    d = df.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    d["label"] = np.where(d.get("is_fraud", 0) == 1, "Fraud", "Legitimate")
    cmap = {"Legitimate": TEAL, "Fraud": RED}
    figs: dict[str, go.Figure] = {}
    daily = d.set_index("timestamp").resample("D").agg(tx=("amount", "size"), fraud=("is_fraud", "sum"))
    f = go.Figure()
    f.add_bar(x=daily.index, y=daily.tx, name="Transactions", marker_color=TEAL, opacity=.75)
    f.add_scatter(x=daily.index, y=daily.fraud, name="Fraud", yaxis="y2", line=dict(color=RED, width=2))
    f.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False))
    figs["trend"] = _layout(f, "Daily transaction volume and fraud count")
    cnt = d["label"].value_counts().reindex(["Legitimate", "Fraud"]).fillna(0)
    figs["imbalance"] = _layout(px.bar(x=cnt.index, y=cnt.values, color=cnt.index, color_discrete_map=cmap,
                                       log_y=True, labels={"x": "", "y": "Transactions (log scale)"}),
                                "Class imbalance")
    bt = d.groupby(["type", "label"]).size().reset_index(name="n")
    figs["by_type"] = _layout(px.bar(bt, x="type", y="n", color="label", barmode="group", color_discrete_map=cmap,
                                     log_y=True, labels={"n": "Transactions (log)"}), "Transactions by type")
    if d["is_fraud"].sum():
        rate = d.groupby("type")["is_fraud"].mean().mul(100).reset_index()
        figs["fraud_rate_type"] = _layout(px.bar(rate, x="type", y="is_fraud", color_discrete_sequence=[AMBER],
                                                 labels={"is_fraud": "Fraud rate (%)"}), "Fraud rate by type")
    d["log_amount"] = np.log10(d["amount"].clip(lower=0.01))
    figs["amount"] = _layout(px.histogram(d, x="log_amount", color="label", nbins=60, barmode="overlay",
                                           opacity=.65, color_discrete_map=cmap, histnorm="percent",
                                           labels={"log_amount": "log10(amount)"}), "Amount distribution (%)")
    d["hour"] = d["timestamp"].dt.hour
    hr = d.groupby(["hour", "label"]).size().reset_index(name="n")
    hr["pct"] = hr["n"] / hr.groupby("label")["n"].transform("sum") * 100
    figs["hour"] = _layout(px.line(hr, x="hour", y="pct", color="label", color_discrete_map=cmap, markers=True,
                                   labels={"pct": "% of class"}), "Transactions by hour of day")
    num = d.select_dtypes("number").drop(columns=["log_amount", "hour"], errors="ignore")
    if num.shape[1] > 1:
        c = num.corr()
        figs["corr"] = _layout(px.imshow(c, color_continuous_scale="Tealgrn", zmin=-1, zmax=1, aspect="auto"),
                               "Feature correlation", 420)
    top = d.groupby("customer_id").size().sort_values(ascending=False).head(15)
    figs["top_customers"] = _layout(px.bar(x=top.index, y=top.values, color_discrete_sequence=[TEAL],
                                           labels={"x": "Customer", "y": "Transactions"}),
                                    "Most active customers")
    return figs


def save_eda_report(df: pd.DataFrame, out_dir: Path | None = None) -> Path:
    out_dir = Path(out_dir or REPORTS_DIR / "eda")
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = compute_eda(df)
    (out_dir / "eda_summary.json").write_text(json.dumps(stats, indent=2))
    figs = eda_figures(df)
    html = ["<html><head><meta charset='utf-8'><title>EDA report (SYNTHETIC data)</title></head>"
            "<body style='background:#0b132b;color:#e5e7eb;font-family:Segoe UI,sans-serif'>"
            "<h1>EDA report</h1><p>Dataset label: SYNTHETIC (generated locally)</p>"
            f"<pre>{json.dumps(stats, indent=2)}</pre>"]
    for i, fig in enumerate(figs.values()):
        html.append(fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False))
    (out_dir / "eda_report.html").write_text("".join(html) + "</body></html>", encoding="utf-8")
    return out_dir / "eda_report.html"

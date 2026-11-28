"""Plotly figures shared by dashboard pages."""
from __future__ import annotations

import math

import networkx as nx
import pandas as pd
import plotly.graph_objects as go

from app.components.theme import AMBER, LEVEL_COLOR, MUTED, RED, TEAL
from src.data.eda import _layout

KIND_COLOR = {"account": TEAL, "device": AMBER, "card": "#a78bfa", "merchant": "#60a5fa", "customer": "#64748b"}
KIND_SYMBOL = {"account": "circle", "device": "diamond", "card": "square", "merchant": "triangle-up", "customer": "circle-open"}


def gauge(value: float, title: str, thresholds: dict | None = None, height=210):
    t = thresholds or {"medium": 25, "high": 45, "critical": 70}
    fig = go.Figure(go.Indicator(mode="gauge+number", value=value, title={"text": title, "font": {"size": 13}},
                                 number={"suffix": "", "valueformat": ".1f"},
                                 gauge={"axis": {"range": [0, 100]}, "bar": {"color": TEAL},
                                        "steps": [{"range": [0, t["medium"]], "color": "#14301f"},
                                                  {"range": [t["medium"], t["high"]], "color": "#3a2e10"},
                                                  {"range": [t["high"], t["critical"]], "color": "#46230f"},
                                                  {"range": [t["critical"], 100], "color": "#4a1515"}]}))
    return _layout(fig, None, height)


def network(sub: dict, height=560, title=None):
    nodes, edges = sub["nodes"], sub["edges"]
    if not nodes:
        return _layout(go.Figure(), "No graph data for this selection", 300)
    g = nx.Graph()
    for n in nodes:
        g.add_node(n["id"])
    for e in edges:
        g.add_edge(e["source"], e["target"])
    pos = nx.spring_layout(g, seed=7, k=4.0 / math.sqrt(max(len(nodes), 1)), iterations=200, scale=2.0)
    fig = go.Figure()
    for e in edges:
        (x0, y0), (x1, y1) = pos[e["source"]], pos[e["target"]]
        col = RED if e["rel"] == "TRANSFERS_TO" else "#475569"
        fig.add_trace(go.Scatter(x=[x0, x1, None], y=[y0, y1, None], mode="lines", hoverinfo="text",
                                 text=f"{e['rel']} | {e['count']} tx | {e['amount']:,.0f}", showlegend=False,
                                 line=dict(width=min(1 + math.log1p(e["count"]), 5), color=col)))
    for kind in KIND_COLOR:
        ns = [n for n in nodes if n["kind"] == kind]
        if not ns:
            continue
        fig.add_trace(go.Scatter(
            x=[pos[n["id"]][0] for n in ns], y=[pos[n["id"]][1] for n in ns], mode="markers+text", name=kind,
            text=[n["label"] if (n["kind"] == "device" or (n["kind"] == "account" and (len(nodes) <= 30 or n["known_fraud"]))) else "" for n in ns], textposition="top center", textfont=dict(size=9),
            hovertext=[f"{n['id']}<br>degree {n['degree']}" + ("<br>KNOWN FRAUD" if n["known_fraud"] else "") +
                       (f"<br>cluster #{n['ring_id']}" if n["ring_id"] else "") for n in ns], hoverinfo="text",
            marker=dict(size=[18 if n["known_fraud"] else 13 for n in ns], symbol=KIND_SYMBOL[kind], color=KIND_COLOR[kind],
                        line=dict(width=[3 if n["known_fraud"] else 1 for n in ns], color=[RED if n["known_fraud"] else "#0b132b" for n in ns]))))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _layout(fig, title, height)


def level_bar(dist: dict, height=300):
    order = ["Low", "Medium", "High", "Critical"]
    fig = go.Figure(go.Bar(x=order, y=[dist.get(k, 0) for k in order], marker_color=[LEVEL_COLOR[k] for k in order]))
    fig.update_yaxes(type="log")
    return _layout(fig, "Risk level distribution (log scale)", height)

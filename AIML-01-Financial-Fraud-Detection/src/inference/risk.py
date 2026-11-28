"""Hybrid risk score (ML + graph + rules), risk levels and decisions."""
from __future__ import annotations

LEVELS = ["Low", "Medium", "High", "Critical"]
DECISIONS = {"Low": "APPROVE", "Medium": "APPROVE_MONITOR", "High": "REVIEW", "Critical": "BLOCK"}


def hybrid_score(ml_prob: float, graph_risk: float, rule_score: float, weights: dict) -> float:
    """final = w_ml*ML*100 + w_graph*graph + w_rules*rules (weights are normalised)."""
    tot = sum(weights.values()) or 1.0
    s = (weights["ml"] * ml_prob * 100.0 + weights["graph"] * graph_risk + weights["rules"] * rule_score) / tot
    return float(max(0.0, min(100.0, s)))


def risk_level(score: float, thresholds: dict) -> str:
    if score >= thresholds["critical"]:
        return "Critical"
    if score >= thresholds["high"]:
        return "High"
    if score >= thresholds["medium"]:
        return "Medium"
    return "Low"


def decision_for(level: str) -> str:
    return DECISIONS[level]

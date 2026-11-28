"""Configurable rule-based fraud engine (independent of the ML model)."""
from __future__ import annotations

SEV = [(45, "Critical"), (28, "High"), (18, "Medium"), (0, "Low")]


def _sev(points: float) -> str:
    return next(name for lim, name in SEV if points >= lim)


class RuleEngine:
    def __init__(self, rules_cfg: dict):
        self.cfg = rules_cfg

    def evaluate(self, f: dict, tx: dict, graph: dict | None = None) -> list[dict]:
        graph = graph or {}
        c, out = self.cfg, []

        def hit(name, expl, pts):
            out.append({"rule": name, "explanation": expl, "severity": _sev(pts), "points": float(pts)})

        def on(name):
            return c.get(name, {}).get("enabled", False)

        typ = str(tx.get("type", "")).upper()
        r = c.get("large_amount", {})
        if on("large_amount") and f["amount"] >= r["threshold"]:
            hit("LARGE_AMOUNT", f"Transaction amount {f['amount']:,.2f} is at or above the {r['threshold']:,} limit", r["points"])
        r = c.get("amount_vs_average", {})
        if on("amount_vs_average") and f["cust_txn_count"] >= r["min_history"] and f["amount_ratio_to_avg"] >= r["ratio"]:
            hit("AMOUNT_VS_AVERAGE", f"Amount is {f['amount_ratio_to_avg']:.1f}x the customer's average ({f['cust_avg_amount']:,.2f})", r["points"])
        r = c.get("rapid_transactions", {})
        if on("rapid_transactions") and (f["txn_5m"] >= r["count_5m"] or f["txn_1m"] >= r["count_1m"]):
            hit("RAPID_TRANSACTIONS", f"{f['txn_5m']} earlier transactions in 5 minutes ({f['txn_1m']} in 1 minute)", r["points"])
        r = c.get("new_device", {})
        if on("new_device") and f["new_device"] and f["cust_txn_count"] >= r["min_history"]:
            hit("NEW_DEVICE", "Transaction made from a device never seen for this customer", r["points"])
        r = c.get("new_location", {})
        if on("new_location") and f["new_location"] and f["cust_txn_count"] >= r["min_history"]:
            hit("NEW_LOCATION", f"Transaction from a new location ({tx.get('location')})", r["points"])
        r = c.get("account_takeover_combo", {})
        if on("account_takeover_combo") and f["new_device"] and f["new_location"]:
            hit("ACCOUNT_TAKEOVER_PATTERN", "New device AND new location together suggest account takeover", r["points"])
        r = c.get("suspicious_time", {})
        if on("suspicious_time") and r["start_hour"] <= f["hour"] <= r["end_hour"] and f["amount_ratio_to_avg"] >= r["min_ratio"]:
            hit("SUSPICIOUS_TIME", f"Unusually large transaction at {int(f['hour']):02d}:00", r["points"])
        r = c.get("shared_device", {})
        if on("shared_device") and f["device_shared_accounts"] >= r["min_accounts"]:
            hit("SHARED_DEVICE", f"Device is used by {int(f['device_shared_accounts'])} different accounts", r["points"])
        r = c.get("mule_destination", {})
        if on("mule_destination") and f["dest_distinct_senders"] >= r["min_senders"]:
            hit("MULE_DESTINATION", f"Destination account already received money from {int(f['dest_distinct_senders'])} distinct senders", r["points"])
        r = c.get("structuring", {})
        if on("structuring") and (f["near_limit_1h"] >= r["count_1h"] - 1 and 9000 <= f["amount"] < 10000):
            hit("STRUCTURING", f"Repeated amounts just below the 10,000 limit ({int(f['near_limit_1h']) + 1} within an hour)", r["points"])
        r = c.get("balance_drain", {})
        if on("balance_drain") and typ in ("TRANSFER", "CASH_OUT") and f["balance_ratio"] >= r["ratio"]:
            hit("BALANCE_DRAIN", f"Transaction moves {f['balance_ratio']:.0%} of the account balance", r["points"])
        r = c.get("repeated_transfers", {})
        if on("repeated_transfers") and f["dest_repeat_count"] >= r["count"] and f["amount_ratio_to_avg"] >= 2:
            hit("REPEATED_TRANSFERS", f"Repeated larger-than-usual transfer to the same destination ({int(f['dest_repeat_count'])} prior)", r["points"])
        r = c.get("graph_fraud_link", {})
        if on("graph_fraud_link") and graph.get("linked_fraud_accounts"):
            hit("GRAPH_FRAUD_LINK", f"Linked to confirmed-fraud accounts {', '.join(graph['linked_fraud_accounts'][:3])}", r["points"])
        return out

    @staticmethod
    def score(hits: list[dict]) -> float:
        return float(min(100.0, sum(h["points"] for h in hits)))

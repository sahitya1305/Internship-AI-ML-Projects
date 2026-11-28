"""Financial entity graph (NetworkX) with incremental updates, heuristic graph
risk scoring, ring / mule detection and subgraph extraction for visualisation.

IMPORTANT: this is a graph HEURISTIC, not a trained GNN. No graph neural network
is trained in this project (PyTorch Geometric was not used - see docs/LIMITATIONS.md).
"""
from __future__ import annotations

import networkx as nx

DEVICE_SHARE_POINTS = {0: 0, 1: 10, 2: 25}


class GraphStore:
    def __init__(self):
        self.g = nx.MultiDiGraph()
        self.dev_accts: dict[str, set] = {}
        self.acct_devs: dict[str, set] = {}
        self.dest_senders: dict[str, set] = {}
        self.acct_in: dict[str, float] = {}
        self.acct_out: dict[str, float] = {}
        self.known_fraud: set[str] = set()
        self.ring_of: dict[str, int] = {}
        self.rings: list[dict] = []
        self._updates_since_refresh = 0

    # ------------------------------------------------------------------ build
    def _node(self, nid: str, kind: str):
        if nid not in self.g:
            self.g.add_node(nid, kind=kind)

    def _edge(self, u: str, v: str, rel: str, amt: float):
        if self.g.has_edge(u, v, rel):
            d = self.g[u][v][rel]
            d["count"] += 1
            d["amount"] += amt
        else:
            self.g.add_edge(u, v, key=rel, rel=rel, count=1, amount=amt)

    def add_transaction(self, tx: dict) -> None:
        acct, cust = tx["account_id"], tx["customer_id"]
        amt = float(tx["amount"])
        a = f"acct:{acct}"
        self._node(a, "account")
        self._node(f"cust:{cust}", "customer")
        self._edge(f"cust:{cust}", a, "OWNS", 0.0)
        dev = tx.get("device_id")
        if dev and dev != "UNKNOWN":
            self._node(f"dev:{dev}", "device")
            self._edge(a, f"dev:{dev}", "USES_DEVICE", amt)
            self.dev_accts.setdefault(dev, set()).add(acct)
            self.acct_devs.setdefault(acct, set()).add(dev)
        if tx.get("card_id"):
            self._node(f"card:{tx['card_id']}", "card")
            self._edge(a, f"card:{tx['card_id']}", "USES_CARD", amt)
        if tx.get("merchant_id"):
            self._node(f"merch:{tx['merchant_id']}", "merchant")
            self._edge(a, f"merch:{tx['merchant_id']}", "PAID_MERCHANT", amt)
        dest, typ = tx.get("dest_account_id"), str(tx.get("type", "")).upper()
        if dest and typ == "TRANSFER":
            self._node(f"acct:{dest}", "account")
            self._edge(a, f"acct:{dest}", "TRANSFERS_TO", amt)
            self.dest_senders.setdefault(dest, set()).add(acct)
            self.acct_in[dest] = self.acct_in.get(dest, 0.0) + amt
        if typ in ("TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT"):
            self.acct_out[acct] = self.acct_out.get(acct, 0.0) + amt
        self._updates_since_refresh += 1

    def mark_fraud(self, accounts) -> None:
        self.known_fraud.update(accounts)

    # ------------------------------------------------------------- risk score
    def risk(self, tx: dict) -> dict:
        """Graph risk (0-100) for the sender account of `tx` BEFORE it is added."""
        acct, dev = tx["account_id"], tx.get("device_id")
        dev = None if dev == "UNKNOWN" else dev
        dest = tx.get("dest_account_id") if str(tx.get("type", "")).upper() == "TRANSFER" else None
        reasons, score = [], 0.0
        others = (self.dev_accts.get(dev, set()) | {acct}) - {acct} if dev else set()
        if others:
            pts = 40 if len(others) >= 3 else DEVICE_SHARE_POINTS[min(len(others), 2)]
            score += pts
            reasons.append(f"Device {dev} is shared with {len(others)} other account(s)")
        if dest:
            n_send = len(self.dest_senders.get(dest, set() ) | {acct})
            if n_send >= 8:
                score += min(30, 10 + 4 * (n_send - 8))
                reasons.append(f"Destination {dest} receives transfers from {n_send} distinct accounts (mule pattern)")
        linked = set()
        for d in (self.acct_devs.get(acct, set()) | ({dev} if dev else set())):
            linked |= self.dev_accts.get(d, set()) & self.known_fraud
        linked.discard(acct)
        if dest and dest in self.known_fraud:
            linked.add(dest)
        if linked:
            score += 35
            reasons.append(f"Connected to {len(linked)} previously confirmed fraud account(s)")
        elif acct in self.known_fraud:
            score += 20
            reasons.append("Account previously involved in confirmed fraud")
        rid = self.ring_of.get(acct)
        if rid is not None:
            score += 25
            reasons.append(f"Account belongs to device-sharing cluster #{rid}")
        return {"graph_risk": float(min(score, 100.0)), "reasons": reasons, "shared_device_accounts": sorted(others),
                "linked_fraud_accounts": sorted(linked), "ring_id": rid,
                "dest_distinct_senders": len(self.dest_senders.get(dest, set())) if dest else 0}

    # --------------------------------------------------------------- analysis
    def refresh_rings(self, min_accounts: int = 3) -> list[dict]:
        """Clusters of >=3 accounts connected through shared devices."""
        b = nx.Graph()
        for dev, accts in self.dev_accts.items():
            if len(accts) >= 2:
                for ac in accts:
                    b.add_edge(f"acct:{ac}", f"dev:{dev}")
        rings, ring_of = [], {}
        comps = sorted((c for c in nx.connected_components(b)), key=lambda c: -len(c))
        for c in comps:
            members = sorted(n[5:] for n in c if n.startswith("acct:"))
            if len(members) < min_accounts:
                continue
            rid = len(rings) + 1
            devs = sorted(n[4:] for n in c if n.startswith("dev:"))
            mset = set(members)
            n_tr = amt_tr = 0
            for u in members:
                for _, v, k, d in self.g.out_edges(f"acct:{u}", keys=True, data=True):
                    if k == "TRANSFERS_TO" and v[5:] in mset:
                        n_tr += d["count"]
                        amt_tr += d["amount"]
            kf = sorted(mset & self.known_fraud)
            rings.append({"ring_id": rid, "accounts": members, "devices": devs, "size": len(members),
                          "internal_transfers": n_tr, "internal_amount": round(amt_tr, 2),
                          "known_fraud_accounts": kf,
                          "risk": round(min(100.0, 25 + 8 * len(members) + 30 * (len(kf) > 0)
                                            + (15 if n_tr >= len(members) else 0)), 1)})
            for m in members:
                ring_of[m] = rid
        self.rings, self.ring_of = rings, ring_of
        self._updates_since_refresh = 0
        return rings

    def maybe_refresh(self, every: int = 500):
        if self._updates_since_refresh >= every:
            self.refresh_rings()

    def mule_candidates(self, min_senders: int = 8) -> list[dict]:
        out = []
        for dest, senders in self.dest_senders.items():
            if len(senders) >= min_senders:
                inn, outn = self.acct_in.get(dest, 0.0), self.acct_out.get(dest, 0.0)
                out.append({"account_id": dest, "distinct_senders": len(senders), "received": round(inn, 2),
                            "sent_out": round(outn, 2), "pass_through_ratio": round(outn / inn, 2) if inn else 0.0,
                            "known_fraud": dest in self.known_fraud})
        return sorted(out, key=lambda x: -x["distinct_senders"])

    def high_degree(self, kind: str = "device", top: int = 10) -> list[dict]:
        rows = [(n, self.g.degree(n)) for n, d in self.g.nodes(data=True) if d.get("kind") == kind]
        return [{"node": n, "degree": d} for n, d in sorted(rows, key=lambda x: -x[1])[:top]]

    def summary(self) -> dict:
        kinds: dict[str, int] = {}
        for _, d in self.g.nodes(data=True):
            kinds[d.get("kind", "?")] = kinds.get(d.get("kind", "?"), 0) + 1
        shared = [d for d, a in self.dev_accts.items() if len(a) >= 2]
        return {"nodes": self.g.number_of_nodes(), "edges": self.g.number_of_edges(), "nodes_by_kind": kinds,
                "shared_devices": len(shared), "rings": len(self.rings), "mule_candidates": len(self.mule_candidates()),
                "known_fraud_accounts": len(self.known_fraud)}

    # ---------------------------------------------------------- visualisation
    def _node_dict(self, n: str) -> dict:
        kind = self.g.nodes[n].get("kind", "?")
        raw = n.split(":", 1)[1]
        return {"id": n, "label": raw, "kind": kind,
                "known_fraud": kind == "account" and raw in self.known_fraud,
                "ring_id": self.ring_of.get(raw) if kind == "account" else None,
                "degree": self.g.degree(n)}

    def subgraph(self, account: str | None = None, ring_id: int | None = None, max_nodes: int = 70) -> dict:
        """Return {'nodes': [...], 'edges': [...]} for plotting."""
        keep: set[str] = set()
        if ring_id is not None:
            ring = next((r for r in self.rings if r["ring_id"] == ring_id), None)
            if ring:
                for m in ring["accounts"]:
                    keep.add(f"acct:{m}")
                for d in ring["devices"]:
                    keep.add(f"dev:{d}")
        elif account:
            root = f"acct:{account}"
            if root in self.g:
                keep.add(root)
                nbrs = sorted(set(self.g.successors(root)) | set(self.g.predecessors(root)),
                              key=lambda n: -sum(d["count"] for d in (self.g.get_edge_data(root, n) or {}).values()))
                for n in nbrs[:25]:
                    keep.add(n)
                for dnode in [n for n in keep if n.startswith("dev:")]:
                    for p in list(self.g.predecessors(dnode))[:8]:
                        keep.add(p)
        else:  # overview: strongest suspicious clusters
            for r in sorted(self.rings, key=lambda r: -r["risk"])[:4]:
                keep.update(f"acct:{m}" for m in r["accounts"])
                keep.update(f"dev:{d}" for d in r["devices"])
            for m in self.mule_candidates()[:3]:
                keep.add(f"acct:{m['account_id']}")
                keep.update(f"acct:{s}" for s in list(self.dest_senders.get(m["account_id"], ()))[:6])
        keep = set(list(keep)[:max_nodes]) if len(keep) > max_nodes else keep
        edges = []
        for u, v, k, d in self.g.edges(keys=True, data=True):
            if u in keep and v in keep and k != "OWNS":
                edges.append({"source": u, "target": v, "rel": k, "count": d["count"], "amount": round(d["amount"], 2)})
        return {"nodes": [self._node_dict(n) for n in keep], "edges": edges}

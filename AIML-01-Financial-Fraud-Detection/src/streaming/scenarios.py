"""Deterministic demo scenarios (repeatable; no randomness)."""
from __future__ import annotations

SCENARIOS = ["normal", "high_value", "rapid", "new_device", "shared_device"]
DESCRIPTIONS = {
    "normal": "Typical payment by an established customer (expected: Low risk, APPROVE).",
    "high_value": "Very large transfer to a new beneficiary from a known device (expected: elevated risk).",
    "rapid": "Seven card payments within about a minute (expected: rapid-transaction rule + model).",
    "new_device": "Large transfer from a new device in a new location (expected: account-takeover pattern).",
    "shared_device": "Four different accounts transferring to one new account from one shared device.",
}
POOL_OFFSETS = [5, 17, 29, 41, 53, 65, 77, 89]


def _pool(state, graph=None) -> list[str]:
    ids = []
    for c, n in state.n.items():
        acct = "A" + c[1:]
        if graph is not None and (acct in graph.known_fraud or acct in graph.ring_of
                                  or any(len(graph.dev_accts.get(d, ())) > 1 for d in graph.acct_devs.get(acct, ()))):
            continue  # keep demo customers clean of graph signals
        if n >= 30 and c.startswith("C") and 26 <= int(c[1:]) <= 1500:
            ids.append(c)
    return sorted(ids)


def _base(state, cust: str, offset: float):
    n = state.n[cust]
    avg = state.sum[cust] / n
    acct = "A" + cust[1:]
    return {"customer_id": cust, "account_id": acct, "card_id": "K" + cust[1:],
            "timestamp": state.last_time_seen + 120 + offset, "avg": avg,
            "device_id": state.last_device.get(cust, "UNKNOWN"), "location": state.last_loc.get(cust, "UNKNOWN")}


def _bal(tx):
    old = max(tx["avg"] * 40, tx["amount"] * 1.5)
    tx["old_balance"], tx["new_balance"] = round(old, 2), round(old - tx["amount"], 2)
    tx.pop("avg", None)
    return tx


def build_scenario(name: str, state, run_id: int, graph=None) -> list[dict]:
    if name not in SCENARIOS:
        raise KeyError(name)
    pool = _pool(state, graph)
    pick = lambda k: pool[POOL_OFFSETS[k] % len(pool)]
    tag = f"DEMO-{name.upper()}-{run_id:03d}"
    out: list[dict] = []
    if name == "normal":
        b = _base(state, pick(0), 0)
        out.append(_bal({**b, "transaction_id": f"{tag}-1", "type": "PAYMENT", "amount": round(b["avg"], 2),
                         "merchant_id": "M0010", "channel": "POS"}))
    elif name == "high_value":
        b = _base(state, pick(1), 0)
        out.append(_bal({**b, "transaction_id": f"{tag}-1", "type": "TRANSFER", "amount": round(max(b["avg"] * 30, 8000), 2),
                         "dest_account_id": f"A-DEMO-DEST-{run_id}", "channel": "WEB"}))
    elif name == "rapid":
        b = _base(state, pick(2), 0)
        for i in range(7):
            out.append(_bal({**b, "transaction_id": f"{tag}-{i + 1}", "timestamp": b["timestamp"] + 9 * i, "type": "PAYMENT",
                             "amount": round(25 + 11 * i, 2), "merchant_id": f"M{20 + i:04d}", "channel": "WEB"}))
    elif name == "new_device":
        b = _base(state, pick(3), 0)
        out.append(_bal({**b, "transaction_id": f"{tag}-1", "type": "TRANSFER", "amount": round(max(b["avg"] * 6, 1500), 2),
                         "dest_account_id": f"A-DEMO-DEST-{run_id}", "device_id": f"D-DEMO-NEW-{run_id}",
                         "location": "LAG", "channel": "MOBILE"}))
    elif name == "shared_device":
        for i in range(4):
            b = _base(state, pick(4 + i), 30 * i)
            out.append(_bal({**b, "transaction_id": f"{tag}-{i + 1}", "type": "TRANSFER", "amount": round(400 + 90 * i, 2),
                             "dest_account_id": f"A-DEMO-MULE-{run_id}", "device_id": f"D-DEMO-SHARED-{run_id}",
                             "location": "LON", "channel": "MOBILE"}))
    return out

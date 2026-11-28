"""Deterministic SYNTHETIC financial transaction generator.

Produces a PaySim-like dataset with legitimate behaviour (including hard
look-alikes such as legitimate large transfers, travel, new phones, night
activity and shopping bursts) and nine fraud scenarios:

  LARGE_UNUSUAL, RAPID_SUCCESSIVE, ACCOUNT_TAKEOVER, NIGHT_TRANSACTION,
  NEW_DEVICE, LOCATION_CHANGE, STRUCTURING, MULE_TRANSFER, FRAUD_RING

The data is SYNTHETIC. It is NOT real banking data and results obtained on it
must not be presented as real-world fraud-detection performance.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.config import DATASET_PATH

CITIES = ["NYC", "LAX", "CHI", "HOU", "MIA", "SEA", "BOS", "DEN", "ATL", "SFO"]
REMOTE_CITIES = ["LON", "LAG", "BKK", "MOW", "SAO"]
TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
TYPE_MEDIAN = {"PAYMENT": 40, "TRANSFER": 250, "CASH_OUT": 120, "CASH_IN": 500, "DEBIT": 70}
HOUR_W = np.array([0.8] * 6 + [3, 4, 5] + [7] * 12 + [4, 3, 2], dtype=float)
HOUR_W /= HOUR_W.sum()
# weights are per EPISODE (multi-row episodes such as rapid bursts produce many rows each)
SCENARIO_WEIGHTS = {
    "ACCOUNT_TAKEOVER": 0.20, "LARGE_UNUSUAL": 0.16, "RAPID_SUCCESSIVE": 0.07,
    "NIGHT_TRANSACTION": 0.13, "NEW_DEVICE": 0.15, "LOCATION_CHANGE": 0.14,
    "STRUCTURING": 0.04, "MULE_TRANSFER": 0.05, "FRAUD_RING": 0.06,
}
COLUMNS = [
    "transaction_id", "timestamp", "customer_id", "account_id", "card_id", "merchant_id",
    "dest_account_id", "type", "amount", "channel", "device_id", "location",
    "old_balance", "new_balance", "is_fraud", "fraud_scenario",
]


class _Gen:
    def __init__(self, n_customers, n_merchants, days, target_rows, fraud_rate, seed, start):
        self.rng = np.random.default_rng(seed)
        self.days, self.start = days, datetime.fromisoformat(start)
        self.target_rows, self.fraud_rate = target_rows, fraud_rate
        self.n_merchants = n_merchants
        self.rows: list[dict] = []
        self.dev_counter = 0
        r = self.rng
        # --- customers ---------------------------------------------------
        self.cust: list[dict] = []
        for i in range(n_customers):
            self.cust.append(self._new_cust("business" if i < 25 else "normal"))
        self.mules = [self._new_cust("mule") for _ in range(40)]
        for k in range(0, 40, 3):  # mules share devices in small groups (2-3)
            dev = self._dev()
            for m in self.mules[k:k + 3]:
                m["devices"] = [dev]
        self.rings: list[list[dict]] = []
        for _ in range(6):
            members = [self._new_cust("ring") for _ in range(int(r.integers(4, 7)))]
            shared = [self._dev(), self._dev()]
            for m in members:
                m["devices"] = [shared[0]] if r.random() < 0.6 else list(shared)
            self.rings.append(members)
        self.everyone = self.cust + self.mules + [m for g in self.rings for m in g]
        for idx, c in enumerate(self.everyone, start=1):
            c["id"] = idx
            c["customer_id"], c["account_id"], c["card_id"] = f"C{idx:05d}", f"A{idx:05d}", f"K{idx:05d}"
        # a few legitimate shared devices (families)
        for _ in range(40):
            a, b = r.choice(len(self.cust), 2, replace=False)
            self.cust[b]["devices"] = [self.cust[a]["devices"][0]]
        # contacts for transfers
        accts = [c["account_id"] for c in self.cust]
        for c in self.cust:
            c["contacts"] = list(r.choice(accts, 3, replace=False))
        for c in self.mules + [m for g in self.rings for m in g]:
            c["contacts"] = list(r.choice(accts, 3, replace=False))

    def _dev(self):
        self.dev_counter += 1
        return f"D{self.dev_counter:05d}"

    def _new_cust(self, kind):
        r = self.rng
        scale = float(r.lognormal(0, 0.45)) * (4.0 if kind == "business" else 1.0)
        return {
            "kind": kind, "home": str(r.choice(CITIES)), "scale": scale,
            "devices": [self._dev()] if kind not in ("mule", "ring") else [],
            "balance0": 150000.0 if kind == "business" else float(r.lognormal(np.log(2500), 0.9)),
            "rate": float(r.gamma(2.0, 0.34 if kind != "business" else 0.9)) * (0.25 if kind in ("mule", "ring") else 1),
            "pref": r.dirichlet([6, 2.5, 2, 1.2, 1.2]),
        }

    # -- helpers ------------------------------------------------------------
    def _ts(self, day_f):
        return self.start + timedelta(days=float(day_f))

    def _row(self, c, ts, typ, amount=None, frac=None, device=None, loc=None, dest=None, merchant=None,
             fraud=0, scenario="NONE", channel=None):
        r = self.rng
        if typ in ("PAYMENT", "DEBIT") and merchant is None:
            merchant = f"M{int(r.integers(1, self.n_merchants + 1)):04d}"
        if typ == "TRANSFER" and dest is None:
            dest = c["contacts"][int(r.integers(0, len(c["contacts"])))]
        if channel is None:
            channel = {"PAYMENT": r.choice(["POS", "WEB", "MOBILE"], p=[.5, .25, .25]),
                       "TRANSFER": r.choice(["MOBILE", "WEB"], p=[.7, .3]),
                       "CASH_OUT": r.choice(["ATM", "MOBILE"], p=[.7, .3]),
                       "CASH_IN": r.choice(["ATM", "MOBILE"], p=[.6, .4]),
                       "DEBIT": "WEB"}[typ]
        self.rows.append({
            "timestamp": ts, "customer_id": c["customer_id"], "account_id": c["account_id"],
            "card_id": c["card_id"], "merchant_id": merchant or "", "dest_account_id": dest or "",
            "type": typ, "amount": amount, "frac": frac, "channel": str(channel),
            "device_id": device or c["devices"][0], "location": loc or c["home"],
            "is_fraud": fraud, "fraud_scenario": scenario,
        })

    def _typical(self, c, typ):
        return TYPE_MEDIAN[typ] * c["scale"]

    # -- legitimate behaviour ---------------------------------------------------
    def legit(self):
        r = self.rng
        n_legit = int(self.target_rows * (1 - self.fraud_rate))
        total_rate = sum(c["rate"] for c in self.everyone)
        k = n_legit / (total_rate * self.days)
        for c in self.everyone:
            n = int(r.poisson(c["rate"] * k * self.days))
            days = r.uniform(0, self.days, n)
            hours = r.choice(24, n, p=HOUR_W)
            ts_list = sorted(self._ts(int(d) + h / 24 + r.uniform(0, 1 / 24)) for d, h in zip(days, hours))
            types = r.choice(TYPES, n, p=c["pref"])
            dev = c["devices"][0]
            for ts, typ in zip(ts_list, types):
                if r.random() < 0.004 and c["kind"] == "normal":  # legitimate phone upgrade
                    dev = self._dev()
                    c["devices"] = [dev] + c["devices"]
                loc = str(r.choice(CITIES)) if r.random() < 0.015 else None  # legitimate travel
                amt = float(r.lognormal(np.log(self._typical(c, typ)), 0.8))
                if typ == "TRANSFER" and r.random() < 0.01:  # legit large transfer to a contact
                    amt *= float(r.uniform(6, 15))
                amt = round(min(max(amt, 1.0), 20000), 2)
                self._row(c, ts, typ, amount=amt, device=dev, loc=loc)
                if typ == "PAYMENT" and r.random() < 0.012:  # legit shopping burst
                    for j in range(int(r.integers(2, 4))):
                        self._row(c, ts + timedelta(seconds=int(r.integers(40, 150)) * (j + 1)), "PAYMENT",
                                  amount=round(float(r.lognormal(np.log(35 * c["scale"]), 0.6)), 2), device=dev)

    # -- fraud scenarios ----------------------------------------------------------
    def _victim(self, business=False):
        pool = self.cust[:25] if business else self.cust[25:]
        return pool[int(self.rng.integers(0, len(pool)))]

    def _t0(self, lo=0.0, hi=None):
        return self.rng.uniform(lo, (hi if hi is not None else self.days - 0.2))

    def _mule_cashout(self, mule, ts, sc):
        r = self.rng
        if r.random() < 0.75:
            self._row(mule, ts + timedelta(minutes=float(r.uniform(2, 30))), "CASH_OUT", frac=0.9,
                      device=mule["devices"][0], fraud=1, scenario=sc, channel="ATM")
            return 1
        return 0

    def episode(self, sc):
        r = self.rng
        n0 = len(self.rows)
        t0 = self._t0()
        day, hour = int(t0), int(r.choice(24, p=HOUR_W))
        base = self._ts(day + hour / 24 + r.uniform(0, 1 / 24))
        if sc == "ACCOUNT_TAKEOVER":
            v, mule = self._victim(), self.mules[int(r.integers(0, len(self.mules)))]
            dev, loc = self._dev(), str(r.choice(REMOTE_CITIES + CITIES))
            self._row(v, base, "TRANSFER", frac=float(r.uniform(.5, .95)), dest=mule["account_id"],
                      device=dev, loc=loc, fraud=1, scenario=sc, channel="MOBILE")
            if r.random() < .6:
                self._row(v, base + timedelta(minutes=float(r.uniform(1, 6))), "CASH_OUT", frac=.9,
                          device=dev, loc=loc, fraud=1, scenario=sc)
            self._mule_cashout(mule, base, "MULE_TRANSFER")
        elif sc == "LARGE_UNUSUAL":
            v = self._victim()
            typ = str(r.choice(["TRANSFER", "CASH_OUT"]))
            dest = self.mules[int(r.integers(0, len(self.mules)))]["account_id"] if r.random() < .4 else None
            self._row(v, base, typ, amount=round(self._typical(v, typ) * float(r.uniform(10, 40)), 2),
                      dest=dest if typ == "TRANSFER" else None, fraud=1, scenario=sc)
        elif sc == "RAPID_SUCCESSIVE":
            v = self._victim()
            dev = self._dev() if r.random() < .5 else None
            loc = str(r.choice(REMOTE_CITIES)) if r.random() < .3 else None
            t = base
            for _ in range(int(r.integers(5, 11))):
                self._row(v, t, "PAYMENT", amount=round(float(r.uniform(5, 250)), 2), device=dev, loc=loc,
                          fraud=1, scenario=sc, channel="WEB")
                t += timedelta(seconds=int(r.integers(5, 50)))
        elif sc == "NIGHT_TRANSACTION":
            v = self._victim()
            ts = self._ts(day + float(r.uniform(1, 4.5)) / 24)
            self._row(v, ts, "TRANSFER", amount=round(self._typical(v, "TRANSFER") * float(r.uniform(3, 8)), 2),
                      dest=f"A{int(r.integers(1, 1500)):05d}", fraud=1, scenario=sc)
        elif sc == "NEW_DEVICE":
            v = self._victim()
            typ = str(r.choice(["TRANSFER", "CASH_OUT"]))
            self._row(v, base, typ, amount=round(self._typical(v, typ) * float(r.uniform(1.5, 4)), 2),
                      dest=f"A{int(r.integers(1, 1500)):05d}" if typ == "TRANSFER" else None,
                      device=self._dev(), fraud=1, scenario=sc)
        elif sc == "LOCATION_CHANGE":
            v = self._victim()
            typ = str(r.choice(["PAYMENT", "CASH_OUT"]))
            self._row(v, base, typ, amount=round(self._typical(v, typ) * float(r.uniform(3, 6)), 2),
                      loc=str(r.choice(REMOTE_CITIES)), fraud=1, scenario=sc,
                      channel="ATM" if typ == "CASH_OUT" else "POS")
        elif sc == "STRUCTURING":
            v, dest, t = self._victim(business=True), f"A{int(r.integers(1, 1500)):05d}", base
            for _ in range(int(r.integers(5, 10))):
                self._row(v, t, "TRANSFER", amount=round(float(r.uniform(9000, 9900)), 2), dest=dest,
                          fraud=1, scenario=sc)
                t += timedelta(minutes=float(r.uniform(8, 25)))
        elif sc == "MULE_TRANSFER":  # fan-in: many victims -> one mule -> cash-out
            mule, t = self.mules[int(r.integers(0, len(self.mules)))], base
            for _ in range(int(r.integers(4, 9))):
                v = self._victim()
                self._row(v, t, "TRANSFER", amount=round(float(r.uniform(150, 900)), 2), dest=mule["account_id"],
                          fraud=1, scenario=sc)
                t += timedelta(minutes=float(r.uniform(3, 40)))
            self._row(mule, t + timedelta(minutes=5), "CASH_OUT", frac=.95, device=mule["devices"][0],
                      fraud=1, scenario=sc, channel="ATM")
        elif sc == "FRAUD_RING":
            ring = self.rings[int(r.integers(0, len(self.rings)))]
            order = list(r.permutation(len(ring)))
            t = base
            for a, b in zip(order, order[1:] + order[:1]):
                self._row(ring[a], t, "TRANSFER", amount=round(float(r.uniform(400, 2500)), 2),
                          dest=ring[b]["account_id"], device=ring[a]["devices"][0], fraud=1, scenario=sc,
                          channel="MOBILE")
                t += timedelta(minutes=float(r.uniform(1, 8)))
            self._row(ring[order[-1]], t, "CASH_OUT", frac=.9, device=ring[order[-1]]["devices"][0],
                      fraud=1, scenario=sc, channel="ATM")
        return sum(x["is_fraud"] for x in self.rows[n0:])

    def fraud(self):
        r = self.rng
        target = int(self.target_rows * self.fraud_rate)
        names, w = list(SCENARIO_WEIGHTS), np.array(list(SCENARIO_WEIGHTS.values()))
        made = 0
        while made < target:
            made += self.episode(str(r.choice(names, p=w / w.sum())))

    # -- balances & output ----------------------------------------------------------
    def finalize(self) -> pd.DataFrame:
        r = self.rng
        rows = sorted(self.rows, key=lambda x: x["timestamp"])
        bal = {c["account_id"]: c["balance0"] for c in self.everyone}
        out = []
        for i, x in enumerate(rows, start=1):
            old = bal.get(x["account_id"], 1000.0)
            typ, amt = x["type"], x["amount"]
            debit = typ != "CASH_IN"
            if x["frac"] is not None:
                amt = max(1.0, round(x["frac"] * old, 2))
            elif debit and amt > old:  # funded by unmodelled inflows
                old = round(amt * float(r.uniform(1.05, 3.0)), 2)
            new = old - amt if debit else old + amt
            bal[x["account_id"]] = new
            if typ == "TRANSFER" and x["dest_account_id"]:
                bal[x["dest_account_id"]] = bal.get(x["dest_account_id"], 1000.0) + amt
            out.append({**{k: x[k] for k in COLUMNS if k in x}, "transaction_id": f"T{i:08d}",
                        "amount": round(float(amt), 2), "old_balance": round(float(old), 2),
                        "new_balance": round(float(new), 2)})
        df = pd.DataFrame(out)[COLUMNS]
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        return df


def generate_dataset(n_customers=1500, n_merchants=200, days=60, target_rows=120_000,
                     fraud_rate=0.013, seed=42, start="2025-01-01") -> pd.DataFrame:
    g = _Gen(n_customers, n_merchants, days, target_rows, fraud_rate, seed, start)
    g.legit()
    g.fraud()
    return g.finalize()


def main():
    ap = argparse.ArgumentParser(description="Generate the SYNTHETIC fraud dataset")
    ap.add_argument("--rows", type=int, default=120_000)
    ap.add_argument("--customers", type=int, default=1500)
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--fraud-rate", type=float, default=0.013)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(DATASET_PATH))
    a = ap.parse_args()
    df = generate_dataset(a.customers, 200, a.days, a.rows, a.fraud_rate, a.seed)
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    from pathlib import Path
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"[SYNTHETIC] wrote {len(df):,} rows to {a.out}; fraud rate {df.is_fraud.mean():.3%}")
    print(df.fraud_scenario.value_counts().to_string())


if __name__ == "__main__":
    main()

"""Run the deterministic demo scenarios against a running API and print a table.   python scripts/demo.py"""
import os
import sys

import requests

API = os.environ.get("FRAUDWATCH_API_URL", "http://127.0.0.1:8000")
H = {"X-API-Key": os.environ["FRAUDWATCH_API_KEY"]} if os.environ.get("FRAUDWATCH_API_KEY") else {}

try:
    names = [s["name"] for s in requests.get(f"{API}/api/demo/scenarios", timeout=5).json()["scenarios"]]
except Exception:
    sys.exit(f"API not reachable at {API}. Start it with: python run.py")
for n in names:
    res = requests.post(f"{API}/api/demo/scenario/{n}", headers=H, timeout=30).json()
    print(f"\n== {n}: {res['description']}")
    for r in res["results"]:
        print(f"  {r['transaction_id']:28s} {r['risk_level']:9s} score={r['final_score']:5.1f} ml={r['ml_probability']:.3f} "
              f"rules={[h['rule'] for h in r['rule_hits']]} -> {r['decision']}")

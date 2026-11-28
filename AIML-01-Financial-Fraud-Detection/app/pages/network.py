import pandas as pd
import streamlit as st

from app.components import api
from app.components.charts import network
from app.components.theme import header, note


def render():
    header("Fraud Network Graph", "Accounts, devices, cards, merchants and transfers. Red outline = previously confirmed fraud account.")
    note("Graph analysis uses <b>NetworkX heuristics</b> (shared devices, fan-in, known-fraud links, device-sharing clusters). "
         "<b>No GNN is trained.</b>")
    g0 = api.get("/api/graph")
    s = g0["summary"]
    c = st.columns(5)
    c[0].metric("Nodes", f"{s['nodes']:,}")
    c[1].metric("Edges", f"{s['edges']:,}")
    c[2].metric("Shared devices", s["shared_devices"])
    c[3].metric("Device-sharing clusters", s["rings"])
    c[4].metric("Mule candidates", s["mule_candidates"])
    mode = st.radio("View", ["Suspicious clusters (overview)", "One cluster", "One account"], horizontal=True)
    sub = g0["subgraph"]
    if mode == "One cluster" and g0["rings"]:
        rid = st.selectbox("Cluster", [r["ring_id"] for r in g0["rings"]],
                           format_func=lambda i: f"#{i} - {next(r['size'] for r in g0['rings'] if r['ring_id'] == i)} accounts")
        sub = api.get("/api/graph", ring_id=rid)["subgraph"]
    elif mode == "One account":
        acct = st.text_input("Account ID", "A01508")
        sub = api.get("/api/graph", account=acct)["subgraph"]
    st.plotly_chart(network(sub, 620), width="stretch")
    if sub["nodes"]:
        nid = st.selectbox("Node details", [n["id"] for n in sub["nodes"]])
        n = next(x for x in sub["nodes"] if x["id"] == nid)
        st.json(n)
    a, b = st.columns(2)
    a.subheader("Device-sharing clusters")
    rings = pd.DataFrame(g0["rings"])
    if not rings.empty:
        rings["accounts"] = rings["accounts"].apply(lambda x: ", ".join(x[:6]) + ("..." if len(x) > 6 else ""))
        rings["devices"] = rings["devices"].apply(lambda x: ", ".join(x[:3]))
        rings["known_fraud_accounts"] = rings["known_fraud_accounts"].apply(len)
        a.dataframe(rings[["ring_id", "size", "risk", "internal_transfers", "known_fraud_accounts", "devices", "accounts"]], hide_index=True, width="stretch")
    b.subheader("Mule-account candidates (high fan-in)")
    b.dataframe(pd.DataFrame(g0["mule_candidates"]), hide_index=True, width="stretch")

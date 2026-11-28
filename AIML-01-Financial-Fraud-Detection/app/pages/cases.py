import pandas as pd
import streamlit as st

from app.components import api
from app.components.theme import header

STATUSES = ["New", "Investigating", "Confirmed Fraud", "False Positive", "Closed"]
PRIOS = ["Low", "Medium", "High", "Critical"]


def render():
    header("Case Management", "Persistent investigation cases stored in SQLite (survive restarts).")
    with st.expander("Create a new case"):
        c = st.columns(3)
        title = c[0].text_input("Title")
        tid = c[1].text_input("Transaction ID (optional)")
        prio = c[2].selectbox("Priority", PRIOS, index=1)
        desc = st.text_area("Description")
        if st.button("Create case"):
            try:
                n = api.post("/api/cases", {"title": title, "transaction_id": tid or None, "priority": prio, "description": desc or None, "assignee": "analyst"})
                st.success(f"Created case #{n['case_id']}")
            except api.ApiError as e:
                st.error(str(e))
    flt = st.selectbox("Filter by status", ["All"] + STATUSES)
    items = api.get("/api/cases", status=None if flt == "All" else flt)["items"]
    if not items:
        st.info("No cases yet. Create one from an alert, the Investigation page, or above.")
        return
    cols = st.columns(5)
    cnt = pd.Series([i["status"] for i in items]).value_counts()
    for col, s in zip(cols, STATUSES):
        col.metric(s, int(cnt.get(s, 0)))
    st.dataframe(pd.DataFrame(items)[["case_id", "title", "transaction_id", "status", "priority", "assignee", "updated_at"]],
                 hide_index=True, width="stretch", height=260)
    cid = st.selectbox("Open case", [i["case_id"] for i in items])
    c = api.get(f"/api/cases/{cid}")
    st.subheader(f"Case #{cid}: {c['title']}")
    l, r = st.columns(2)
    with l:
        status = st.selectbox("Status", STATUSES, index=STATUSES.index(c["status"]), key=f"s{cid}")
        prio = st.selectbox("Priority", PRIOS, index=PRIOS.index(c["priority"]), key=f"p{cid}")
        assignee = st.text_input("Assignee", c.get("assignee") or "", key=f"a{cid}")
        note = st.text_area("Add note", key=f"n{cid}")
        if st.button("Save changes", type="primary", key=f"b{cid}"):
            api.patch(f"/api/cases/{cid}", {"status": status, "priority": prio, "assignee": assignee or None, "note": note or None, "author": "analyst"})
            if c.get("transaction_id") and status in ("Confirmed Fraud", "False Positive"):
                api.post("/api/feedback", {"transaction_id": c["transaction_id"], "label": "fraud" if status == "Confirmed Fraud" else "legitimate",
                                           "analyst": assignee or "analyst", "case_id": cid, "comment": f"Case marked {status}"})
            st.success("Saved")
            st.rerun()
    with r:
        st.write(f"**Transaction:** {c.get('transaction_id') or '-'}  |  **Created:** {c['created_at']}")
        st.write(c.get("description") or "")
        st.markdown("**Notes**")
        for n in c["notes"] or []:
            st.markdown(f"- `{n['created_at']}` **{n['author']}**: {n['note']}")
        st.markdown("**Analyst feedback**")
        for f in c["feedback"] or []:
            st.markdown(f"- `{f['created_at']}` {f['analyst']}: **{f['label']}** {f.get('comment') or ''}")

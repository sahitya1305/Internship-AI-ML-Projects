# User Guide

**Sidebar** shows API status, stream state, model version, and reminders that the data is synthetic.

1. **Executive Overview**: KPIs update every 5 s. "Ground-truth fraud" uses the synthetic labels; "Flagged" means High/Critical risk. *Estimated prevented loss* = amounts of truly fraudulent transactions that were flagged; it is an illustrative upper bound.
2. **Live Transaction Monitor**: choose speed and source, press *Start stream*. Rows are real scoring results (risk score, level, decision). `replay` streams held-out dataset rows; `generated` creates new events (8 % anomalous). Scenario buttons inject deterministic cases.
3. **Fraud Alerts**: filter/sort; select an alert for rule triggers and reasons; open a case or record a verdict.
4. **Transaction Investigation**: paste a transaction ID. Gauges show the final score and its three components; the bar chart shows the model's real feature contributions; the graph shows the sending account's neighbourhood.
5. **Fraud Network Graph**: overview of suspicious clusters, one cluster, or one account. Red outline = previously confirmed fraud account; red edges = transfers.
6. **Case Management**: create cases, change status/priority/assignee, add notes. Setting *Confirmed Fraud* or *False Positive* also records analyst feedback. Everything persists in SQLite.
7. **Model Performance**: comparison table, confusion matrix, feature importance, threshold analysis, measured timings.
8. **Data Quality & Monitoring**: *Analyse drift* compares the latest N scored transactions with the training reference. *Stress test* uses an artificially shifted copy to show what a High-severity result and retraining recommendation look like. *Trigger retraining* is manual and needs the confirmation checkbox.
9. **Dataset Explorer**: preview, column info, EDA charts, feature analysis; upload your own CSV (≤20 MB, ≤300k rows), map columns, validate and explore (never stored, never scored).

Tuning: edit `config/settings.json` (e.g. `{"hybrid_weights": {"ml": 0.7, "graph": 0.1, "rules": 0.2}, "rules": {"large_amount": {"threshold": 3000}}}`) and restart the API.

# Demo Script (10 minutes)

**Prep**: `python run.py setup` (once), `python run.py`, open http://localhost:8501. Optionally `python run.py reset` for a clean start.

## Presentation outline
1. (1 min) Problem: fraud detection needs speed, explainability, low false positives, and analyst workflows. Disclose: synthetic data, prototype.
2. (1 min) Architecture slide (docs/ARCHITECTURE.md Mermaid) and the hybrid score.
3. (1 min) Data and features: nine scenarios, hard legitimate look-alikes, leakage-free features.
4. (1 min) Models and results: LR vs RF vs XGBoost, PR-AUC, why accuracy is not reported, honest hybrid finding.
5. (4 min) Live demo (below).
6. (1 min) Monitoring and retraining.
7. (1 min) Limitations and future work.

## Live demo walkthrough
1. **Dataset Explorer**: dataset info, fraud %, class imbalance chart. *(steps 3-4 of the demo list)*
2. **Model Performance**: metrics table, confusion matrix, threshold chart; note SYNTHETIC label.
3. **Live Monitor**: set speed 5, *Start stream*; watch rows and risk levels appear; point out toast alerts and counters; mention local simulation (not Kafka).
4. Click each scenario: **Normal** (Low) → **High value** (Critical) → **Rapid** (escalates after 4th payment) → **New device** (Critical, takeover pattern) → **Shared device** (risk grows as accounts join).
5. **Fraud Alerts**: sort by score, open a Critical alert, read the reasons.
6. **Investigation**: paste its ID; show gauges, contribution bars, rules, graph neighbourhood, history. **Create case**.
7. **Case Management**: set Investigating, add a note, then Confirmed Fraud (records feedback). Restart the API to show persistence (optional).
8. **Fraud Network Graph**: mule fan-in stars and device-sharing clusters.
9. **Monitoring**: *Analyse drift* (low), then *Drift stress test* (high + retraining recommendation). Mention retraining is manual and confirmation-gated.
10. Stop the stream.

CLI alternative: `python scripts/demo.py`.

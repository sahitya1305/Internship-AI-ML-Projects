# Limitations (be explicit about these in your report and demo)

1. **Synthetic data only.** Fraud scenarios are programmatic; results (PR-AUC 0.94) overstate real-world performance. Real fraud is rarer (PaySim ≈ 0.13 %), adversarial and non-stationary.
2. **No trained GNN.** PyTorch Geometric was not used; graph risk is a NetworkX heuristic with hand-set points.
3. **Kafka unverified.** Producer/consumer code exists; no broker was available. Default streaming is the local simulator (a thread replaying held-out rows).
4. **Feast not used.** A SQLite/Pandas feature store is used; `feast_repo/` was never executed.
5. **Docker and Kubernetes untested.** Files are provided and YAML-validated only. SQLite and in-process state mean a single backend replica.
6. **Not tested on Windows.** Built on Linux/Python 3.12; written cross-platform. Pickle compatibility across library versions is handled by auto-retraining.
7. **MLflow UI untested**; tracking writes to a local SQLite store. Evidently is used only for an HTML report; drift numbers come from PSI/KS.
8. **Hybrid score does not beat the standalone model** on this dataset (see RESULTS).
9. **Probabilities are not calibrated**; thresholds are tuned on validation data of the same synthetic distribution.
10. **Drift** is only demonstrated with replayed data plus an artificial stress test; no true concept drift was observed. `cust_txn_count` is excluded from drift checks because it grows by construction.
11. **Retraining** refits on the same dataset with analyst labels applied to matching transaction IDs; it does not ingest genuinely new data, and it keeps the existing warm state.
12. **Security** is basic: optional API key, input validation, parameterised SQL, upload caps, no TLS, no user accounts or roles. Not production-grade.
13. **"Estimated prevented loss"** assumes every flagged true-fraud transaction would have been blocked; it is illustrative.
14. Streaming throughput on a Windows laptop and Kafka throughput: **NOT MEASURED**.

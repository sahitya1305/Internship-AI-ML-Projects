# Results (all SYNTHETIC data; chronological hold-out test: 18,288 transactions, 203 fraud)

## Model comparison
| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | TN | FP | FN | TP | Train s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.693 | 0.611 | 0.649 | 0.9858 | 0.747 | 0.30 % | 18030 | 55 | 79 | 124 | 0.2 |
| Random Forest | 0.827 | 0.778 | 0.802 | 0.9963 | 0.894 | 0.18 % | 18052 | 33 | 45 | 158 | 12.68 |
| XGBoost | 0.887 | 0.852 | 0.869 | 0.9989 | 0.938 | 0.12 % | 18063 | 22 | 30 | 173 | 3.91 |
| Hybrid (review threshold 25.0) | 0.830 | 0.887 | 0.857 | 0.9956 | 0.907 | 0.20 % | 18048 | 37 | 23 | 180 | n/a |

Component-only PR-AUC on the test set: rules 0.369, graph heuristic 0.052. **Honest reading**: the hybrid raises recall (180 vs 173 frauds caught) at the cost of 15 extra false positives and lower PR-AUC than XGBoost alone. The rules and graph signals are much noisier than the model on this data, hence the ML-dominant default weights (0.80/0.05/0.15), chosen from validation behaviour, not test.

## XGBoost threshold analysis (test)
| Threshold | Precision | Recall |
|---|---|---|
| 0.05 | 0.601 | 0.956 |
| 0.20 | 0.798 | 0.897 |
| 0.35 | 0.879 | 0.862 |
| 0.50 | 0.913 | 0.828 |
| 0.65 | 0.924 | 0.783 |
| 0.80 | 0.960 | 0.709 |
| 0.95 | 0.991 | 0.567 |
Full tables: `reports/evaluation/threshold_analysis_*.csv`; plots: `reports/evaluation/*.png`.

## Performance (build sandbox 1 vCPU / 3 GB; see `reports/evaluation/benchmark.json`)
Feature replay (122k rows) 6.16 s · single-transaction pipeline median 1.28 ms (3.25 ms with DB write) · batch ~291 tx/s · `/api/score` median 5.42 ms in-process. Windows laptop figures: **NOT MEASURED**.

## Demo scenarios (deterministic; verified in tests)
normal → Low/APPROVE · high_value → High/Critical · rapid (7 payments) → first Low, later ones High/Critical · new_device (+new location) → High/Critical · shared_device (4 accounts) → risk rises as the device accumulates accounts.

## Monitoring
Live replay window vs training reference: PSI/KS severity *low* (drift share ≈ 7 %). The simulated shift test reports a much higher drift share and a retraining recommendation (the shift is artificial and labelled as such).

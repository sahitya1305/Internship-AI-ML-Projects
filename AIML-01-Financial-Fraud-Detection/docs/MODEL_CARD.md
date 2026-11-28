# Model Card: FRAUDWATCH AI scorer

* **Intended use**: educational demonstration of real-time fraud scoring. **Not** for real credit/banking decisions.
* **Primary model**: XGBoost classifier (`models/model.joblib`, version `20261126-034857`); 500 trees max (early-stopped at iteration 472), depth 5, lr 0.05, subsample/colsample 0.85, `scale_pos_weight = sqrt(neg/pos) = 8.74`. CPU `hist` method.
* **Comparators**: class-weighted Logistic Regression (scaled) and class-weighted Random Forest (120 trees).
* **Data**: 121,916 SYNTHETIC transactions (1.28 % fraud), 60 days, 1,570 customers; nine fraud scenarios plus hard legitimate look-alikes (phone upgrades, travel, large legitimate transfers, night activity, shopping bursts, family-shared devices).
* **Split**: chronological 70/15/15 (85,341 / 18,287 / 18,288 rows). Features, graph and rules are computed sequentially from earlier rows only. The graph's known-fraud seed accounts use training-period labels only.
* **Imbalance handling**: class weights / `scale_pos_weight`. SMOTE was not used.
* **Features (32)**: amount, log amount, hour, weekday, night/weekend, type, channel, customer history count, 1 m / 5 m / 1 h velocity, 1 h value, customer mean/std, ratio-to-average, z-score, deviation, gap since previous, new device, device change, new location, location change, accounts per device, balance ratio, balance drained, new destination, repeat-destination count, destination fan-in (count / distinct senders), merchant activity, near-limit amounts in 1 h. Labels and scenario columns are never features.
* **Decision threshold**: ML threshold 0.365 (validation-F1 optimal). Hybrid cut-offs (validation-derived): medium 17.5, high 25.0, critical 53.7 on the 0-100 score.
* **Explainability**: exact TreeSHAP contributions from XGBoost (`pred_contribs`) per transaction, plus rule and graph reasons. No invented attributions.
* **Top importance (gain)**: new_device 12.6 %, amount 10.3 %, secs_since_prev 6.6 %, log_amount 6.1 %, device_change 6.0 %, device_shared_accounts 5.5 %.
* **Test performance (synthetic, chronological hold-out)**: precision 0.887, recall 0.852, F1 0.869, ROC-AUC 0.999, PR-AUC 0.938, FPR 0.12 %.
* **Limitations**: patterns were written by the same author as the detector, so scores are optimistic; no real-world validation; probabilities are not calibrated (scale_pos_weight); concept drift is only simulated; fairness/bias analysis is not applicable to synthetic customers and was not performed; `new_device` dominance mirrors how the generator creates fraud.
* **Graph component**: NetworkX heuristic (shared devices, fan-in, known-fraud links, device-sharing clusters). **No GNN.**

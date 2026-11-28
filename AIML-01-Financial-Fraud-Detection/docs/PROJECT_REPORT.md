# Project Report: Real-Time Financial Fraud Detection Platform (FRAUDWATCH AI)

## 1. Abstract
A CPU-only fraud-monitoring prototype that scores transactions in simulated real time using a hybrid of an XGBoost classifier, a NetworkX graph heuristic and a configurable rule engine; it explains decisions, raises alerts, supports analyst case management, monitors drift and supports confirmation-gated retraining. All data is synthetic.

## 2. Problem and objectives
Analyse transactions in real time; assign risk scores and levels; detect unusual behaviour, shared devices, mule accounts and device-sharing clusters; alert; allow investigation and case management; monitor drift; support retraining. All objectives are implemented; the exceptions are listed in section 9.

## 3. Data
`src/data/generate.py` produces 121,916 transactions over 60 days (1,570 customers incl. 40 mule and 30 ring accounts, 200 merchants), 1.28 % fraud, with nine fraud scenarios (account takeover, large unusual, rapid successive, night, new device, location change, structuring, mule fan-in, fraud ring) and hard legitimate look-alikes. It is deterministic (`seed=42`). EDA (`reports/eda/eda_report.html`, dashboard) covers counts, quality, amount statistics, fraud by type/hour, trends, correlation and imbalance.

## 4. Method
* **Features**: stateful, strictly causal (see MODEL_CARD); same class for training and serving; tests prove no future leakage and train/serve parity.
* **Models**: LR, RF, XGBoost with imbalance weighting; chronological 70/15/15 split; thresholds chosen on validation; test used once for reporting.
* **Graph**: entity graph (customers, accounts, cards, devices, merchants; OWNS, USES_DEVICE, USES_CARD, PAID_MERCHANT, TRANSFERS_TO). Heuristic risk from device sharing, destination fan-in, links to confirmed-fraud accounts, device-sharing clusters. Not a GNN.
* **Rules**: 13 configurable rules each with name, explanation, severity, points.
* **Hybrid**: weighted sum with configurable weights; thresholds → Low/Medium/High/Critical → APPROVE / APPROVE_MONITOR / REVIEW / BLOCK.
* **Explainability**: TreeSHAP contributions + rule/graph reasons.
* **Platform**: FastAPI + SQLite + Streamlit; local stream simulator thread; PSI/KS drift with Evidently report; controlled retraining; MLflow (local SQLite) with JSON fallback.

## 5. Results (synthetic test set)
XGBoost: precision 0.887, recall 0.852, F1 0.869, PR-AUC 0.938, FPR 0.12 %. Hybrid at review threshold: 180/203 frauds caught, 37 false positives in 18,085 legitimate transactions (precision 0.830, recall 0.887, PR-AUC 0.907). See RESULTS.md.

## 6. Verification
75 automated tests pass (docs/TEST_RESULTS.txt). The backend and dashboard were started and exercised: every dashboard page rendered with 0 exceptions (Streamlit AppTest) and real screenshots were captured with headless Chromium (`docs/screenshots/`). Stream, scenarios, cases, feedback, drift (PSI/KS and Evidently) and retraining were exercised through the API.

## 7. Performance
Measured in a 1-vCPU sandbox: ~1.28 ms median scoring (3.25 ms with persistence), ~291 tx/s batch, 26 s for the full training pipeline. Windows-laptop numbers not measured.

## 8. Security and quality
Pydantic validation, parameterised SQL, upload size/row caps, 2 MB body limit, optional API-key header, no secrets in the repo (`.env.example`), no payload logging.

## 9. Not done / unverified
GNN (not implemented); Kafka, Docker, Kubernetes, Feast (written but never run); Windows execution (not tested); real datasets (not used). See LIMITATIONS.md.

## 10. Future work
Real data via the column-mapping loader; GraphSAGE; Kafka/Feast validation; calibration; PostgreSQL; RBAC; scheduled drift jobs with approval workflow.

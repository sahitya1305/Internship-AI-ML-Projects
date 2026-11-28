# FRAUDWATCH AI: Real-Time Financial Fraud Detection Platform

> **Internship prototype, not a production banking system.**
> All data is **SYNTHETIC** (generated locally by `src/data/generate.py`). Every metric in this repo comes from that synthetic data and must **not** be presented as real-world fraud-detection performance.

FRAUDWATCH AI scores financial transactions in (simulated) real time with a hybrid of an **XGBoost model**, a **NetworkX graph heuristic** and a **configurable rule engine**, raises alerts, explains every decision, supports analyst **case management**, and monitors **data drift**. It runs entirely on a CPU-only laptop with no Docker, Kafka or cloud service.

![overview](docs/screenshots/01_executive_overview.png)

## What is verified and what is not (read this first)

| Component | Status | Evidence |
|---|---|---|
| Synthetic dataset generator (122k rows, 1.28 % fraud, 9 fraud scenarios) | **Working, tested** | `tests/test_data.py` |
| Leakage-free feature engineering (32 features, one code path for training + inference) | **Working, tested** | `tests/test_features.py` (future-leakage and train/inference parity tests) |
| LR / Random Forest / **XGBoost (primary)** training, chronological split, metrics, thresholds | **Working, tested** | `models/metrics.json`, `tests/test_model.py` |
| Hybrid score (ML + graph + rules, configurable weights) | **Working, tested** | `tests/test_rules_graph_risk.py` |
| Rule engine (13 configurable rules) | **Working, tested** | same |
| Graph analysis (NetworkX): shared devices, mule fan-in, device-sharing clusters, known-fraud links | **Working, tested** (heuristic) | `tests/test_rules_graph_risk.py` |
| **GNN / PyTorch Geometric** | **NOT implemented.** Graph risk is a heuristic, not a trained GNN. | none |
| FastAPI backend (all 18 required endpoints + extras), validation, optional API key | **Working, tested** | `tests/test_api.py` (23 tests) |
| SQLite persistence (transactions, predictions, alerts, cases, notes, feedback, monitoring, stream state) | **Working, tested**, survives restarts | `tests/test_database.py` |
| **Local streaming simulator** (start/stop/speed, replay or generated) | **Working, tested** | `tests/test_scoring_stream.py`, live-run |
| **Kafka** producer/consumer (`src/streaming/kafka_io.py`) | **Code written, UNVERIFIED**: no broker was available. Only message (de)serialisation is unit-tested. | n/a |
| Streamlit dashboard, 9 pages | **Working**: every page rendered headlessly with 0 exceptions against the live API; real screenshots in `docs/screenshots/` | AppTest + Chromium |
| Drift monitoring (PSI + KS statistical module) | **Working, tested** | `tests/test_monitoring.py` |
| **Evidently AI** HTML report | **Working in the build environment** (v0.7.23). Dashboard numbers use the PSI/KS module, not Evidently. | `reports/monitoring/` |
| Controlled retraining (analyst feedback applied, hot-reload) | **Working, tested** end-to-end | `tests/test_retrain.py` |
| **MLflow** tracking | **Working** with local SQLite backend (`mlruns/mlflow.db`), JSON-lines fallback always written. MLflow *UI* not tested. | `reports/evaluation/experiments.jsonl` |
| **Feast** | **NOT used.** A working SQLite/Pandas feature store replaces it (`src/feature_store/store.py`). `feast_repo/` holds equivalent definitions that were **never run**. | `tests/test_scoring_stream.py::test_feature_store_*` |
| **Docker / docker-compose** | **Files written, NEVER built or run** (no Docker in the build environment) | n/a |
| **Kubernetes / Minikube** | **Manifests written, NEVER applied** (YAML syntax checked only) | n/a |
| **Windows 11 execution** | **NOT tested on Windows** (built and tested on Linux, Python 3.12). Code is cross-platform (`pathlib`, no shell scripts) and `run.py` retrains automatically if the saved model can't load. | n/a |

## Quick start (Windows 11, PowerShell)

```powershell
cd AIML-01-Financial-Fraud-Detection
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements.txt
python run.py setup                    # first run only (~1-2 min): checks dataset/model, seeds the DB
python run.py                          # starts API + dashboard
```

* Dashboard: <http://localhost:8501> (open manually) * API: <http://127.0.0.1:8000> * Swagger: <http://127.0.0.1:8000/docs>
* Stop with `Ctrl+C`. Run tests: `python run.py test`. Reset database: `python run.py reset`.
* The ZIP already contains the dataset and a trained model. If the model cannot be loaded on your machine (library-version mismatch), `run.py` retrains it automatically. Force a retrain with `python run.py setup --force`.
* If `pip install -r requirements.txt` has a version problem, use `pip install -r requirements-lock.txt` (exact tested versions).
* Full details: [docs/INSTALLATION_GUIDE.md](docs/INSTALLATION_GUIDE.md).

## Features

* **Executive overview**: KPIs, volume/fraud trends, risk distribution, measured scoring latency, prevented-loss estimate with its assumption stated.
* **Live monitor**: start/stop/speed, replay or generated source, auto-refreshing table, toast alerts. Deterministic demo-scenario buttons.
* **Alerts**: Critical/High/Medium with sorting, filters, rule triggers, graph risk, model probability, reasons.
* **Investigation**: gauges, real SHAP-style contributions (XGBoost `pred_contribs`), rules, graph neighbourhood, customer history, create case / feedback.
* **Fraud network**: interactive Plotly graph (accounts, devices, cards, merchants), device-sharing clusters, mule candidates.
* **Case management**: statuses New / Investigating / Confirmed Fraud / False Positive / Closed, notes, priority, assignee, feedback, all persisted in SQLite.
* **Model performance**, **data quality & drift monitoring**, **dataset explorer** (EDA, CSV upload with column mapping, 20 MB cap).

## Architecture (short)

```
dataset / stream ──► FeatureState (leakage-free) ──► XGBoost ─┐
                         │                                      ├─► hybrid score ─► risk level ─► decision ─► SQLite ─► alerts/cases
                         ├──► GraphStore (NetworkX) ─► graph ───┤
                         └──► RuleEngine ─► rules ──────────────┘
FastAPI  ◄── Streamlit dashboard (HTTP only)          Stream simulator thread ─► same scoring path
```
Details and Mermaid diagrams: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Model results (SYNTHETIC data, chronological hold-out test set: 18,288 tx, 203 fraud)

| Model | Precision | Recall | F1 | ROC-AUC | **PR-AUC** | FPR |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.693 | 0.611 | 0.649 | 0.986 | 0.747 | 0.30 % |
| Random Forest | 0.827 | 0.778 | 0.802 | 0.996 | 0.894 | 0.18 % |
| **XGBoost (primary)** | **0.887** | 0.852 | **0.869** | 0.999 | **0.938** | 0.12 % |
| Hybrid (ML 0.80 + graph 0.05 + rules 0.15) | 0.830 | **0.887** | 0.857 | 0.996 | 0.907 | 0.20 % |

Hybrid at its review threshold caught **180 of 203** frauds with **37 false positives out of 18,085** legitimate transactions. On this synthetic data the hybrid does **not** beat XGBoost alone on PR-AUC (it trades precision for recall and adds explainability); weights are configurable in `config/settings.json`. Rules alone: PR-AUC 0.369; graph heuristic alone: 0.052. Accuracy is deliberately not reported. See [docs/RESULTS.md](docs/RESULTS.md).

## Measured performance (build sandbox: 1 vCPU, 3 GB RAM; *re-run `python scripts/benchmark.py` on your laptop*)

| Measure | Result |
|---|---|
| Training (LR / RF / XGBoost) | 0.2 s / 12.68 s / 3.91 s; feature replay of 122k rows 6.16 s; full pipeline 26 s |
| Single transaction, full pipeline (features + model + graph + rules + explanation) | median 1.28 ms, p95 1.51 ms |
| Same incl. SQLite write | median 3.25 ms, p95 3.61 ms |
| Pipeline batch throughput | ~291 tx/s (persisted) |
| `POST /api/score` (in-process TestClient, not network) | median 5.42 ms, p95 5.78 ms |
| Kafka throughput, Windows laptop timings | **NOT MEASURED** |

## Tests

`python run.py test` → **75 passed** (≈70 s) in the build environment; full log in [docs/TEST_RESULTS.txt](docs/TEST_RESULTS.txt). Covers data generation, loading/validation, leakage and train/inference parity, rules, graph, hybrid scoring, training, model reload, database persistence, scoring, restart replay, streaming, demo determinism, API contracts and validation, case management, feedback, drift, controlled retraining, feature store.

## Demo

`python scripts/demo.py` or the Live Monitor buttons run five deterministic scenarios (normal, high-value, rapid, new device, shared device). Full 10-minute walkthrough: [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md).

## Folder structure

```
app/ (dashboard, pages, components)   backend/ (api, services, schemas, database)   src/ (data, features, feature_store, training,
inference, graph, streaming, monitoring, explainability, evaluation)   datasets/synthetic/   models/   reports/ (eda, evaluation, monitoring)
tests/   scripts/   docker/   kubernetes/   feast_repo/ (unverified)   docs/   config/settings.json   run.py   Makefile
```

## Known limitations (summary; full list in [docs/LIMITATIONS.md](docs/LIMITATIONS.md))

Synthetic data only; the 0.94 PR-AUC is **optimistic** because the generator's fraud patterns are learnable by construction. No trained GNN. Kafka, Docker, Kubernetes and Feast are unverified. Single-process SQLite design (one API replica). Streamed "live" data is a replay of held-out synthetic rows. Not tested on Windows. No authentication beyond an optional API key. Not suitable for real financial decisions.

## Future enhancements
Real datasets (PaySim / IEEE-CIS) behind the same column mapping; trained GraphSAGE; real Feast and Kafka validation; calibrated probabilities; PostgreSQL; drift-triggered retraining approval workflow; role-based access.

## Demo Video

Watch the AIML-01 Financial Fraud Detection Platform demonstration:

[**View FRAUDWATCH AI Demo Video**](https://drive.google.com/file/d/1eZtQFC626rCZQbnnKWXY1AY1gjfLMh50/view?usp=sharing)

The video demonstrates the dashboard, simulated transaction monitoring, fraud alerts, investigation features, fraud network visualization, and model performance.



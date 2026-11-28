# Architecture

```mermaid
flowchart LR
  subgraph Sources
    D[(Synthetic dataset CSV)]
    G[Generated events]
    K[Kafka topic 'transactions' - optional, UNVERIFIED]
    A[POST /api/score]
  end
  D --> SIM[Stream simulator thread]
  G --> SIM
  K --> CONS[Kafka consumer - UNVERIFIED]
  SIM --> SS
  CONS --> SS
  A --> SS
  subgraph SS[ScoringService - single scoring path]
    FE[FeatureState: leakage-free features] --> ML[XGBoost model]
    FE --> RU[Rule engine]
    GR[GraphStore - NetworkX heuristic] --> HY
    ML --> HY[Hybrid score + risk level + decision]
    RU --> HY
    HY --> EX[Explanation: TreeSHAP contributions + rules + graph reasons]
  end
  SS --> DB[(SQLite: transactions, predictions, alerts, cases, feedback, monitoring, stream state)]
  DB --> API[FastAPI]
  API --> UI[Streamlit dashboard FRAUDWATCH AI]
  DB --> MON[Drift monitoring PSI/KS + Evidently report]
  MON --> API
```

## Data flow for one transaction
1. Normalise input; reject duplicates (idempotent by `transaction_id`).
2. `FeatureState.compute` builds 32 features from **strictly earlier** transactions (velocity windows, customer baselines, device/location novelty, balance ratios, destination fan-in, structuring indicator).
3. XGBoost returns fraud probability; `GraphStore.risk` returns graph risk (0-100); `RuleEngine` returns hits and rule score (0-100).
4. `final = (0.80·ML·100 + 0.05·graph + 0.15·rules)` (weights from `config/settings.json`); risk level by thresholds (Low/Medium/High/Critical); decision APPROVE / APPROVE_MONITOR / REVIEW / BLOCK.
5. TreeSHAP contributions (`pred_contribs`) + rule explanations + graph reasons are stored with the prediction.
6. Transaction, prediction and (Medium+) alert are written atomically to SQLite; then feature state and graph are updated.

## Training/inference consistency
The same `FeatureState` class replays history during training and scores one event at a time in production, so there is no train/serve skew (verified by `test_training_inference_parity`). Training replays rows chronologically and splits 70/15/15 by time. The graph "known fraud" seed set comes from training-period labels only.

## Persistence and restart
SQLite is the source of truth. On start the service loads `models/warm_state.pkl` (state at the end of validation) and replays every stored transaction in timestamp order, so state survives restarts. Cases and feedback are plain tables.

## Streaming modes
* **Local simulation (default, verified)**: thread inside the API; replay of held-out rows or generated events; speed 1-100 tx/s.
* **Kafka (optional, unverified)**: `python -m src.streaming.kafka_io producer|consumer` with topics `transactions` / `fraud-alerts`.

## Feature store
`src/feature_store/store.py`: SQLite offline table + live online state, same entity/feature-view vocabulary as `feast_repo/`. Feast itself is not used.

## Deployment (optional, untested)
`Dockerfile`, `docker-compose.yml` (profiles `kafka`, `mlflow`), `kubernetes/fraudwatch.yaml`. SQLite + in-memory state means **one backend replica**.

# API Documentation

Base URL `http://127.0.0.1:8000` · Interactive Swagger UI: `/docs` · OpenAPI JSON: `/openapi.json`.
If `FRAUDWATCH_API_KEY` is set, send header `X-API-Key: <key>` on every `/api/*` call (`/health` stays open). Request bodies over 2 MB return 413. Validation errors return 422; unknown IDs 404.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness, model loaded, version, stream state |
| GET | `/api/overview` | KPIs, risk distribution, hourly time series, latency, prevented-loss estimate (+assumption) |
| POST | `/api/score?persist=true` | Score one transaction (idempotent by `transaction_id`; `persist=false` = what-if, no state change) |
| POST | `/api/score/batch` | Score 1-500 transactions sequentially |
| GET | `/api/transactions` | Paged list; filters `risk_level, customer_id, account_id, min_score`; `order=recent|score|amount` |
| GET | `/api/transactions/{id}` | Full detail: features, rule hits, explanation, customer history, graph neighbourhood |
| GET | `/api/alerts` | Medium/High/Critical alerts; filters `risk_level, status`; `order=score|recent` |
| GET/POST | `/api/cases` | List (filter `status`) / create case |
| GET/PATCH | `/api/cases/{id}` | Read / update status, priority, assignee, description, add note |
| POST | `/api/feedback` | Analyst verdict `fraud|legitimate` (marks graph; used by retraining) |
| GET | `/api/model/metrics` | Contents of `models/metrics.json` |
| GET | `/api/model/info` | Active model, config, weights, thresholds, graph/feature-store method |
| GET/POST | `/api/model/retrain` | Status / start **controlled** retraining (`{"confirm": true}` required) |
| GET | `/api/monitoring/drift?window=2000&save=&evidently=` | PSI/KS drift vs training reference; optional saved report and Evidently HTML |
| POST | `/api/monitoring/drift/simulate` | Drift stress test on an in-memory shifted copy (nothing stored) |
| GET | `/api/graph?account=&ring_id=&max_nodes=` | Graph summary, clusters, mule candidates, subgraph for plotting |
| GET | `/api/features/customer/{id}` | Online features from the local feature store |
| GET | `/api/stream/status` | Mode (`local-simulation`), running, speed, counters, cursor |
| POST | `/api/stream/start` | `{"speed": 5, "source": "replay"|"generated"}` |
| POST | `/api/stream/stop` | Stop the simulator |
| GET | `/api/demo/scenarios` · POST `/api/demo/scenario/{name}` | Deterministic demo transactions |

## Example
```powershell
curl -X POST http://127.0.0.1:8000/api/score -H "Content-Type: application/json" -d '{
  "transaction_id":"T-DEMO-1","customer_id":"C00300","account_id":"A00300","type":"TRANSFER","amount":9000,
  "channel":"MOBILE","device_id":"D-NEW","location":"LAG","dest_account_id":"A-X","old_balance":9500,"new_balance":500}'
```
Response (abridged): `{"transaction_id":"T-DEMO-1","ml_probability":0.97,"graph_risk":0,"rule_score":..,"final_score":..,"risk_level":"Critical","decision":"BLOCK","rule_hits":[{"rule","explanation","severity","points"}],"explanation":{"reasons":[..],"top_features":[{"feature","value","contribution"}],"method":"XGBoost TreeSHAP contributions (log-odds)"},"latency_ms":1.2,"api_latency_ms":4.1}`

Input rules: IDs `[A-Za-z0-9_\-.:]{1,64}`, `type` ∈ PAYMENT/TRANSFER/CASH_OUT/CASH_IN/DEBIT, `amount` 0 < x ≤ 1e8, `channel` ∈ POS/WEB/MOBILE/ATM. A missing `device_id`/`location` is treated as "not provided" (not as a new device).

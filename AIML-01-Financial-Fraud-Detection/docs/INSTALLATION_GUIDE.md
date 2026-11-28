# Installation Guide (Windows 11, Python 3.12, CPU only)

1. Extract `AIML-01-Financial-Fraud-Detection.zip`. Use a short path (e.g. `C:\projects\`) to avoid Windows path-length issues.
2. Open PowerShell in the extracted folder (`AIML-01-Financial-Fraud-Detection`).
3. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   If scripts are blocked: `Set-ExecutionPolicy -Scope Process Bypass`.
4. `pip install -r requirements.txt` (no CUDA, no PyTorch; typical download a few hundred MB, mostly Streamlit/Evidently/MLflow dependencies).
5. `python run.py setup`. Checks the dataset (included), loads or retrains the model, seeds the database with 3,000 scored transactions.
6. `python run.py`; open http://localhost:8501.

## Troubleshooting
* **Model cannot be loaded / pickle errors**: `run.py` retrains automatically; or `python run.py setup --force`. Or install exact versions: `pip install -r requirements-lock.txt`.
* **Port in use**: set `FRAUDWATCH_API_PORT` in `.env` (copy `.env.example`) and `--server.port` for Streamlit.
* **Dashboard says API offline**: run `python run.py` (starts both) or `python run.py api` in another terminal.
* **Evidently button shows an error**: the PSI/KS numbers are unaffected; Evidently is optional.
* **Start fresh**: `python run.py reset` (deletes `data/fraudwatch.db`, re-seeds).
* Regenerate everything from scratch: `python -m src.data.generate` then `python run.py setup --force`.

## Optional components (not verified by the build)
Docker: `docker compose up --build` · Kafka: `docker compose --profile kafka up`, `pip install kafka-python`, `python -m src.streaming.kafka_io consumer` / `producer` · Kubernetes: see comments in `kubernetes/fraudwatch.yaml`.

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR  # noqa: E402


@pytest.fixture(scope="session")
def small_df():
    from src.data.generate import generate_dataset
    return generate_dataset(n_customers=250, n_merchants=40, days=30, target_rows=15000, fraud_rate=0.02, seed=5)


@pytest.fixture(scope="session", autouse=True)
def ensure_model():
    """Service/API tests use the real trained model; train it if the repo has none."""
    if not (MODELS_DIR / "model.joblib").exists() or not (MODELS_DIR / "warm_state.pkl").exists():
        from src.data.generate import main as gen
        from src.config import DATASET_PATH
        if not DATASET_PATH.exists():
            sys.argv = ["x"]
            gen()
        from src.training.train import train_all
        train_all(quiet=True)


@pytest.fixture
def db(tmp_path):
    from backend.database.db import Database
    return Database(tmp_path / "test.db")


@pytest.fixture
def svc(db):
    from backend.services.scoring import ScoringService
    return ScoringService(db)


def make_tx(i=1, **kw):
    base = {"transaction_id": f"TT{i:06d}", "timestamp": 1_750_000_000.0 + i * 100, "customer_id": "CX1", "account_id": "AX1",
            "type": "PAYMENT", "amount": 40.0, "channel": "POS", "device_id": "DX1", "location": "NYC", "merchant_id": "M1",
            "old_balance": 3000.0, "new_balance": 2960.0}
    base.update(kw)
    return base

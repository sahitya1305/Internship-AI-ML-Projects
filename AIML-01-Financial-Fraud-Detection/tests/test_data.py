import io

import pandas as pd
import pytest

from src.data.eda import compute_eda
from src.data.generate import generate_dataset
from src.data.loader import (DatasetError, apply_column_mapping, guess_mapping, normalise_frame, read_uploaded_csv, validate_frame)


def test_generation_shape_and_imbalance(small_df):
    assert len(small_df) > 14000
    assert 0.01 < small_df.is_fraud.mean() < 0.04
    assert small_df.transaction_id.is_unique
    assert {"NONE"} < set(small_df.fraud_scenario)
    assert set(small_df[small_df.is_fraud == 1].fraud_scenario) >= {"ACCOUNT_TAKEOVER", "RAPID_SUCCESSIVE"}
    assert (small_df.amount > 0).all() and (small_df.old_balance >= 0).all()


def test_generation_is_deterministic():
    a = generate_dataset(100, 20, 10, 2000, 0.02, seed=3)
    b = generate_dataset(100, 20, 10, 2000, 0.02, seed=3)
    pd.testing.assert_frame_equal(a, b)
    c = generate_dataset(100, 20, 10, 2000, 0.02, seed=4)
    assert not a.equals(c)


def test_all_fraud_scenarios_present_and_legit_has_hard_cases(small_df):
    legit = small_df[small_df.is_fraud == 0]
    assert legit.groupby("customer_id").device_id.nunique().max() >= 2  # legitimate phone upgrades exist
    fr = small_df[small_df.is_fraud == 1]
    assert fr.fraud_scenario.nunique() >= 7


def test_validation_errors():
    ok = pd.DataFrame({"transaction_id": ["a"], "timestamp": ["2025-01-01"], "customer_id": ["c"], "account_id": ["a"], "type": ["PAYMENT"], "amount": [5]})
    assert validate_frame(ok)["rows"] == 1
    with pytest.raises(DatasetError):
        validate_frame(ok.drop(columns=["amount"]))
    with pytest.raises(DatasetError):
        validate_frame(ok.assign(amount=["x"]))
    with pytest.raises(DatasetError):
        validate_frame(ok.assign(timestamp=["not a date"]))
    assert any("duplicate" in w for w in validate_frame(pd.concat([ok, ok]))["warnings"])


def test_normalise_fills_optional_columns_and_sorts():
    df = pd.DataFrame({"transaction_id": ["b", "a"], "timestamp": ["2025-01-02", "2025-01-01"], "customer_id": ["c", "c"], "account_id": ["x", "x"],
                       "type": ["payment", "transfer"], "amount": [1, 2]})
    n = normalise_frame(df)
    assert list(n.transaction_id) == ["a", "b"] and list(n.type) == ["TRANSFER", "PAYMENT"] and "device_id" in n


def test_upload_limits_and_mapping(monkeypatch):
    with pytest.raises(DatasetError):
        read_uploaded_csv(b"\xff\xfe\x00bad")  # unparseable bytes
    monkeypatch.setattr("src.data.loader.MAX_UPLOAD_MB", 0)
    with pytest.raises(DatasetError, match="upload limit"):
        read_uploaded_csv(b"a,b\n1,2\n")
    g = guess_mapping(["nameOrig", "amount", "isFraud", "type", "step"])
    assert g["is_fraud"] == "isFraud" and g["amount"] == "amount"
    out = apply_column_mapping(pd.DataFrame({"amt": [1]}), {"amount": "amt"})
    assert "amount" in out.columns


def test_eda_numbers_match_data(small_df):
    e = compute_eda(small_df)
    assert e["total_transactions"] == len(small_df)
    assert e["fraud_cases"] == int(small_df.is_fraud.sum())
    assert e["fraud_cases"] + e["legitimate_transactions"] == e["total_transactions"]
    assert e["duplicate_transaction_ids"] == 0
    assert sum(v["fraud"] for v in e["fraud_by_type"].values()) == e["fraud_cases"]

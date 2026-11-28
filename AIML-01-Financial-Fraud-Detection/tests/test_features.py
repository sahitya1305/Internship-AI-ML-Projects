import copy

import numpy as np
import pandas as pd

from src.features.engineering import FEATURE_COLUMNS, FeatureState, build_feature_frame, to_epoch
from tests.conftest import make_tx


def test_no_future_leakage(small_df):
    """Changing LATER rows (including labels) must not alter features of earlier rows."""
    df = normalise(small_df.iloc[:3000])
    base = build_feature_frame(df)
    mod = df.copy()
    mod.loc[mod.index[2000:], "amount"] *= 50
    mod.loc[mod.index[2000:], "device_id"] = "DZ"
    mod["is_fraud"] = 1 - mod["is_fraud"]
    again = build_feature_frame(mod)
    pd.testing.assert_frame_equal(base.iloc[:2000], again.iloc[:2000])


def normalise(df):
    from src.data.loader import normalise_frame
    return normalise_frame(df)


def test_labels_never_in_features():
    assert not {"is_fraud", "fraud_scenario", "label"} & set(FEATURE_COLUMNS)


def test_compute_does_not_mutate_state():
    s = FeatureState()
    s.process(make_tx(1))
    before = copy.deepcopy(s.n), copy.deepcopy(s.hist)
    s.compute(make_tx(2))
    assert (s.n, s.hist) == before


def test_training_inference_parity(small_df):
    """Batch replay and one-at-a-time inference produce identical features (same code path)."""
    df = normalise(small_df.iloc[:1500])
    batch = build_feature_frame(df)
    s = FeatureState()
    rows = []
    for r in df.to_dict("records"):
        r["timestamp"] = to_epoch(r["timestamp"])
        rows.append(s.process(r))
    online = pd.DataFrame(rows)[FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(batch.reset_index(drop=True), online)


def test_velocity_windows():
    s = FeatureState()
    for i in range(5):
        s.process(make_tx(i, timestamp=1_750_000_000.0 + 20 * i))
    f = s.compute(make_tx(9, timestamp=1_750_000_000.0 + 110))
    assert f["txn_1m"] == 2 and f["txn_5m"] == 5 and f["txn_1h"] == 5
    far = s.compute(make_tx(10, timestamp=1_750_000_000.0 + 7200))
    assert far["txn_1h"] == 0


def test_new_device_location_and_unknown_handling():
    s = FeatureState()
    for i in range(4):
        s.process(make_tx(i))
    f = s.compute(make_tx(5, device_id="DNEW", location="LAG"))
    assert f["new_device"] == 1 and f["new_location"] == 1 and f["device_change"] == 1
    g = s.compute(make_tx(6, device_id="UNKNOWN", location="UNKNOWN"))
    assert g["new_device"] == 0 and g["new_location"] == 0  # missing != new
    first = FeatureState().compute(make_tx(1))
    assert first["new_device"] == 0 and first["cust_txn_count"] == 0


def test_amount_relative_features_and_shared_device():
    s = FeatureState()
    for i in range(10):
        s.process(make_tx(i, amount=50.0))
    f = s.compute(make_tx(11, amount=500.0))
    assert abs(f["amount_ratio_to_avg"] - 10) < 1e-6 and f["amount_deviation"] == 450
    s.process(make_tx(20, customer_id="CY", account_id="AY", device_id="DX1"))
    assert s.compute(make_tx(21, device_id="DX1"))["device_shared_accounts"] == 2


def test_dest_fan_in():
    s = FeatureState()
    for k in range(4):
        s.process(make_tx(k, customer_id=f"C{k}", account_id=f"A{k}", type="TRANSFER", dest_account_id="MULE"))
    f = s.compute(make_tx(9, customer_id="C9", account_id="A9", type="TRANSFER", dest_account_id="MULE"))
    assert f["dest_distinct_senders"] == 4 and f["dest_in_count"] == 4 and f["is_new_dest"] == 1

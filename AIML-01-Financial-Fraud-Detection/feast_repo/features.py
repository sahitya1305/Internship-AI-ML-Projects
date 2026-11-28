"""Feast definitions mirroring src/features/engineering.py (UNVERIFIED - Feast not run in the build)."""
from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float32, Int64

customer = Entity(name="customer_id", join_keys=["customer_id"])
source = FileSource(path="../datasets/processed/customer_features.parquet", timestamp_field="event_timestamp")
customer_behaviour = FeatureView(
    name="customer_behaviour", entities=[customer], ttl=timedelta(days=30), source=source,
    schema=[Field(name="cust_txn_count", dtype=Int64), Field(name="cust_avg_amount", dtype=Float32),
            Field(name="cust_std_amount", dtype=Float32), Field(name="txn_1h", dtype=Int64), Field(name="amount_sum_1h", dtype=Float32)])

"""Pydantic request/response schemas with strict validation."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ID_PATTERN = r"^[A-Za-z0-9_\-\.:]{1,64}$"
TxType = Literal["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]


class TransactionIn(BaseModel):
    transaction_id: str = Field(..., pattern=ID_PATTERN, examples=["T-DEMO-0001"])
    timestamp: datetime | None = Field(None, description="ISO-8601; defaults to now")
    customer_id: str = Field(..., pattern=ID_PATTERN, examples=["C00026"])
    account_id: str = Field(..., pattern=ID_PATTERN, examples=["A00026"])
    card_id: str | None = Field("", pattern=r"^[A-Za-z0-9_\-\.:]{0,64}$")
    merchant_id: str | None = Field("", pattern=r"^[A-Za-z0-9_\-\.:]{0,64}$")
    dest_account_id: str | None = Field("", pattern=r"^[A-Za-z0-9_\-\.:]{0,64}$")
    type: TxType
    amount: float = Field(..., gt=0, le=1e8)
    channel: Literal["POS", "WEB", "MOBILE", "ATM"] = "MOBILE"
    device_id: str | None = Field("UNKNOWN", pattern=r"^[A-Za-z0-9_\-\.:]{0,64}$")
    location: str | None = Field("UNKNOWN", pattern=r"^[A-Za-z0-9_\- ]{0,32}$")
    old_balance: float = Field(0.0, ge=0, le=1e10)
    new_balance: float = Field(0.0, ge=0, le=1e10)

    @field_validator("type", mode="before")
    @classmethod
    def _upper(cls, v):
        return v.upper() if isinstance(v, str) else v

    def to_dict(self) -> dict:
        d = self.model_dump()
        d["timestamp"] = (self.timestamp or datetime.now()).replace(tzinfo=None) if self.timestamp is None or self.timestamp.tzinfo is None else self.timestamp
        return d


class BatchIn(BaseModel):
    transactions: list[TransactionIn] = Field(..., min_length=1, max_length=500)


class CaseCreate(BaseModel):
    title: str = Field(..., min_length=3, max_length=200)
    transaction_id: str | None = Field(None, pattern=ID_PATTERN)
    priority: Literal["Low", "Medium", "High", "Critical"] = "Medium"
    assignee: str | None = Field(None, max_length=80)
    description: str | None = Field(None, max_length=4000)


class CasePatch(BaseModel):
    status: Literal["New", "Investigating", "Confirmed Fraud", "False Positive", "Closed"] | None = None
    priority: Literal["Low", "Medium", "High", "Critical"] | None = None
    assignee: str | None = Field(None, max_length=80)
    description: str | None = Field(None, max_length=4000)
    note: str | None = Field(None, max_length=4000)
    author: str | None = Field(None, max_length=80)


class FeedbackIn(BaseModel):
    transaction_id: str = Field(..., pattern=ID_PATTERN)
    label: Literal["fraud", "legitimate"]
    analyst: str | None = Field(None, max_length=80)
    comment: str | None = Field(None, max_length=2000)
    case_id: int | None = None


class StreamStart(BaseModel):
    speed: float = Field(5.0, gt=0, le=500, description="Transactions per second")
    source: Literal["replay", "generated"] = "replay"


class RetrainIn(BaseModel):
    confirm: bool = Field(False, description="Must be true: retraining is a controlled action")

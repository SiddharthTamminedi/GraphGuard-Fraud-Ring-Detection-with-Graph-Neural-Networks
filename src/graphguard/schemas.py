"""Domain schemas and invariants for GraphGuard."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator, model_validator


class EntityType(StrEnum):
    """Node types in the GraphGuard heterogeneous interaction graph."""

    ACCOUNT = "account"
    MERCHANT = "merchant"
    DEVICE = "device"


class EdgeType(StrEnum):
    """Typed directed relationships connecting entities."""

    TRANSACTED_AT = "transacted_at"
    USED_DEVICE = "used_device"
    TRANSFERRED_TO = "transferred_to"


class ChannelType(StrEnum):
    """Payment or transfer channel for a transaction event."""

    CARD_PRESENT = "card_present"
    ECOMMERCE = "ecommerce"
    P2P_TRANSFER = "p2p_transfer"
    MOBILE_APP = "mobile_app"


class FraudRingType(StrEnum):
    """Known collusive fraud topology categories."""

    NONE = "none"
    SHARED_DEVICE_ATO = "shared_device_ato"
    MULE_CHAIN = "mule_chain"
    MERCHANT_COLLUSION = "merchant_collusion"


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


class TransactionEvent(BaseModel):
    """Canonical transaction record entering ingestion, training, or scoring."""

    transaction_id: str = Field(..., min_length=1, max_length=128)
    timestamp: datetime
    account_id: str = Field(..., min_length=1, max_length=128)
    merchant_id: str | None = Field(default=None, min_length=1, max_length=128)
    target_account_id: str | None = Field(default=None, min_length=1, max_length=128)
    device_id: str = Field(..., min_length=1, max_length=128)
    amount: float = Field(..., gt=0.0)
    currency: str = Field(default="USD", min_length=3, max_length=3)
    channel: ChannelType = Field(default=ChannelType.ECOMMERCE)
    merchant_category: str = Field(default="general", min_length=1, max_length=64)
    is_fraud: bool | None = Field(default=None)
    ring_id: str | None = Field(default=None, max_length=64)
    ring_type: FraudRingType = Field(default=FraudRingType.NONE)

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        return _ensure_utc(value)

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if len(cleaned) != 3 or not cleaned.isalpha():
            raise ValueError("currency must be a 3-letter ISO code")
        return cleaned

    @field_validator("amount")
    @classmethod
    def check_finite_amount(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("amount must be finite")
        return float(value)

    @model_validator(mode="after")
    def validate_counterparty(self) -> TransactionEvent:
        if self.channel == ChannelType.P2P_TRANSFER:
            if not self.target_account_id:
                raise ValueError("target_account_id is required for p2p_transfer transactions")
            if self.target_account_id == self.account_id:
                raise ValueError("target_account_id must differ from account_id")
        elif not self.merchant_id:
            raise ValueError("merchant_id is required for non-P2P transactions")
        return self


class GraphConfig(BaseModel):
    """Configuration governing sliding-window graph construction and sampling."""

    window_hours: float = Field(default=72.0, gt=0.0, le=8760.0)
    k_hops: int = Field(default=2, ge=1, le=4)
    max_neighbors_per_hop: int = Field(default=25, ge=1, le=500)
    hash_entities: bool = Field(default=False)


class SubgraphNode(BaseModel):
    """Serialized node in an ego-subgraph explanation or inspection response."""

    node_id: str
    entity_type: EntityType
    degree: int = Field(default=0, ge=0)
    recent_tx_count: int = Field(default=0, ge=0)
    is_target: bool = Field(default=False)


class SubgraphEdge(BaseModel):
    """Serialized edge with optional importance score for explainability."""

    source: str
    target: str
    edge_type: EdgeType
    weight: float = Field(default=1.0, ge=0.0)
    importance: float = Field(default=0.0, ge=0.0, le=1.0)
    last_seen: datetime | None = None


class FeatureContribution(BaseModel):
    """Named feature attribution from the classifier."""

    feature: str
    value: float
    contribution: float


class RingExplanation(BaseModel):
    """Human-readable and visualizable explanation for a transaction risk score."""

    top_features: list[FeatureContribution] = Field(default_factory=list)
    suspicious_edges: list[SubgraphEdge] = Field(default_factory=list)
    subgraph_nodes: list[SubgraphNode] = Field(default_factory=list)
    summary: str = ""


class RiskScoreResponse(BaseModel):
    """API response for a scored transaction."""

    transaction_id: str
    risk_score: float = Field(..., ge=0.0, le=1.0)
    is_flagged: bool
    threshold: float = Field(..., ge=0.0, le=1.0)
    model_version: str
    latency_ms: float = Field(..., ge=0.0)
    cold_start_entities: list[str] = Field(default_factory=list)
    explanation: RingExplanation | None = None


class FraudAlert(BaseModel):
    """Persisted alert emitted when a transaction crosses the risk threshold."""

    alert_id: str
    transaction_id: str
    timestamp: datetime
    account_id: str
    risk_score: float = Field(..., ge=0.0, le=1.0)
    top_reasons: list[str] = Field(default_factory=list)
    flagged_entities: list[str] = Field(default_factory=list)

    @field_validator("timestamp")
    @classmethod
    def normalize_alert_ts(cls, value: datetime) -> datetime:
        return _ensure_utc(value)

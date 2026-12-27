"""Domain schemas, data contracts, and invariants for GraphGuard."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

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
    UNKNOWN = "unknown"


class EventType(StrEnum):
    """Financial event semantics preserved without silent coercion."""

    PURCHASE = "purchase"
    P2P_TRANSFER = "p2p_transfer"
    REFUND = "refund"
    REVERSAL = "reversal"
    CHARGEBACK = "chargeback"
    CASH_WITHDRAWAL = "cash_withdrawal"
    CASH_IN = "cash_in"
    AUTHORIZATION = "authorization"
    UNKNOWN = "unknown"


class TransactionStatus(StrEnum):
    """Lifecycle status of a transaction event."""

    AUTHORIZED = "authorized"
    SETTLED = "settled"
    REVERSED = "reversed"
    FAILED = "failed"
    UNKNOWN = "unknown"


class LabelSource(StrEnum):
    """Provenance of a transaction or ring label."""

    UNKNOWN = "unknown"
    SYNTHETIC_GENERATOR = "synthetic_generator"
    EXTERNAL_SIMULATOR = "external_simulator"
    CONFIRMED_INVESTIGATION = "confirmed_investigation"
    HEURISTIC = "heuristic"
    EXPERT_REVIEW = "expert_review"


class FraudRingType(StrEnum):
    """Known collusive fraud topology categories."""

    NONE = "none"
    SHARED_DEVICE_ATO = "shared_device_ato"
    MULE_CHAIN = "mule_chain"
    MERCHANT_COLLUSION = "merchant_collusion"


class RingDisposition(StrEnum):
    """Analyst review disposition for a discovered ring candidate."""

    PENDING_REVIEW = "pending_review"
    CONFIRMED_FRAUD = "confirmed_fraud"
    LEGITIMATE_COORDINATED = "legitimate_coordinated"
    NEEDS_REVIEW = "needs_review"
    UNKNOWN = "unknown"


_SIGNED_AMOUNT_EVENT_TYPES = frozenset({EventType.REFUND, EventType.REVERSAL, EventType.CHARGEBACK})
_OPTIONAL_COUNTERPARTY_EVENT_TYPES = frozenset(
    {
        EventType.REFUND,
        EventType.REVERSAL,
        EventType.CHARGEBACK,
        EventType.CASH_WITHDRAWAL,
        EventType.CASH_IN,
        EventType.UNKNOWN,
    }
)


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


class TransactionEvent(BaseModel):
    """Canonical transaction record preserving provenance, direction, and explicit missingness.

    Missing entity identifiers (such as ``device_id`` in PaySim/AMLSim) stay ``None``
    and are never fabricated into synthetic graph edges.
    """

    transaction_id: str = Field(..., min_length=1, max_length=128)
    timestamp: datetime
    ingested_at: datetime | None = None
    source_system: str = Field(default="unknown", min_length=1, max_length=64)
    event_type: EventType = Field(default=EventType.PURCHASE)
    status: TransactionStatus = Field(default=TransactionStatus.SETTLED)
    account_id: str = Field(..., min_length=1, max_length=128)
    merchant_id: str | None = Field(default=None, min_length=1, max_length=128)
    target_account_id: str | None = Field(default=None, min_length=1, max_length=128)
    device_id: str | None = Field(default=None, min_length=1, max_length=128)
    amount: float
    currency: str = Field(default="USD", min_length=3, max_length=3)
    amount_normalised: float | None = None
    fx_rate_source: str | None = Field(default=None, max_length=64)
    fx_rate_time: datetime | None = None
    channel: ChannelType = Field(default=ChannelType.ECOMMERCE)
    merchant_category: str = Field(default="general", min_length=1, max_length=64)
    is_fraud: bool | None = Field(default=None)
    label_source: LabelSource = Field(default=LabelSource.UNKNOWN)
    label_effective_time: datetime | None = None
    ring_id: str | None = Field(default=None, max_length=64)
    ring_type: FraudRingType = Field(default=FraudRingType.NONE)
    scenario_id: str | None = Field(default=None, max_length=64)

    @field_validator("timestamp", "ingested_at", "fx_rate_time", "label_effective_time")
    @classmethod
    def normalize_timestamps(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return _ensure_utc(value)

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if len(cleaned) != 3 or not cleaned.isalpha():
            raise ValueError("currency must be a 3-letter ISO code or 'UNK'")
        return cleaned

    @field_validator("amount", "amount_normalised")
    @classmethod
    def check_finite_amount(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if not math.isfinite(value):
            raise ValueError("amount must be finite")
        return float(value)

    @model_validator(mode="after")
    def validate_semantics(self) -> TransactionEvent:
        # Infer P2P event_type when caller set channel=P2P_TRANSFER with default event_type.
        if self.channel == ChannelType.P2P_TRANSFER and "event_type" not in self.model_fields_set:
            self.event_type = EventType.P2P_TRANSFER

        if self.event_type not in _SIGNED_AMOUNT_EVENT_TYPES and self.amount <= 0.0:
            raise ValueError(
                f"amount must be > 0 for event_type='{self.event_type.value}'; "
                "use refund/reversal/chargeback for zero or negative amounts"
            )

        if self.amount_normalised is not None and not self.fx_rate_source:
            raise ValueError("fx_rate_source is required when amount_normalised is provided")

        if self.target_account_id is not None and self.target_account_id == self.account_id:
            raise ValueError("target_account_id must differ from account_id")

        if self.event_type == EventType.P2P_TRANSFER or self.channel == ChannelType.P2P_TRANSFER:
            if not self.target_account_id:
                raise ValueError("target_account_id is required for p2p_transfer transactions")
        elif (
            self.event_type not in _OPTIONAL_COUNTERPARTY_EVENT_TYPES
            and not self.merchant_id
            and not self.target_account_id
        ):
            raise ValueError("merchant_id is required for non-P2P transactions")
        return self

    def missing_identity_fields(self) -> list[str]:
        """List identity fields that are genuinely absent on this event."""
        missing: list[str] = []
        if self.device_id is None:
            missing.append("device_id")
        if self.merchant_id is None and self.target_account_id is None:
            missing.append("counterparty_id")
        if self.channel == ChannelType.UNKNOWN:
            missing.append("channel")
        if self.currency == "UNK":
            missing.append("currency")
        return missing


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
    """Named feature attribution from the final XGBoost scoring model."""

    feature: str
    value: float
    contribution: float
    source: str = Field(default="hybrid_xgb_shap")


class EvidenceItem(BaseModel):
    """Traceable observed event fact supporting a transaction or ring finding."""

    transaction_id: str
    timestamp: datetime
    relation: str
    source_id: str
    target_id: str
    amount: float
    currency: str = "UNK"
    event_type: str = "unknown"

    @field_validator("timestamp")
    @classmethod
    def normalize_ev_ts(cls, value: datetime) -> datetime:
        return _ensure_utc(value)


class CounterEvidenceItem(BaseModel):
    """Observed mitigating context, hub overlap, or missingness limitation."""

    code: str
    description: str
    severity: str = Field(default="info")


class RingExplanation(BaseModel):
    """Structured explanation separating final-score SHAP, auxiliary GNN saliency, and facts."""

    top_features: list[FeatureContribution] = Field(default_factory=list)
    suspicious_edges: list[SubgraphEdge] = Field(default_factory=list)
    subgraph_nodes: list[SubgraphNode] = Field(default_factory=list)
    edge_saliency_source: str = Field(default="auxiliary_gnn_classifier")
    evidence_records: list[EvidenceItem] = Field(default_factory=list)
    counter_evidence: list[CounterEvidenceItem] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    truncated_neighbors: int = Field(default=0, ge=0)
    summary: str = ""


class RiskScoreResponse(BaseModel):
    """API response for a transaction-level risk score."""

    transaction_id: str
    risk_score: float = Field(..., ge=0.0, le=1.0)
    raw_score: float | None = Field(default=None, ge=0.0, le=1.0)
    calibration_status: str = Field(default="uncalibrated")
    is_flagged: bool
    threshold: float = Field(..., ge=0.0, le=1.0)
    model_version: str
    latency_ms: float = Field(..., ge=0.0)
    cold_start_entities: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    truncated_neighbors: int = Field(default=0, ge=0)
    explanation: RingExplanation | None = None


class FraudAlert(BaseModel):
    """Persisted alert emitted when a transaction crosses the risk threshold."""

    alert_id: str
    transaction_id: str
    timestamp: datetime
    account_id: str
    risk_score: float = Field(..., ge=0.0, le=1.0)
    calibration_status: str = Field(default="uncalibrated")
    top_reasons: list[str] = Field(default_factory=list)
    flagged_entities: list[str] = Field(default_factory=list)

    @field_validator("timestamp")
    @classmethod
    def normalize_alert_ts(cls, value: datetime) -> datetime:
        return _ensure_utc(value)


class RingCandidate(BaseModel):
    """Candidate coordinated entity/event group distinct from individual transaction risk."""

    candidate_id: str
    discovery_time: datetime
    first_seen: datetime
    last_seen: datetime
    ring_type_hypothesis: str
    member_accounts: list[str] = Field(default_factory=list)
    member_devices: list[str] = Field(default_factory=list)
    member_merchants: list[str] = Field(default_factory=list)
    transaction_ids: list[str] = Field(default_factory=list)
    motif_features: dict[str, float] = Field(default_factory=dict)
    supporting_evidence: list[EvidenceItem] = Field(default_factory=list)
    counter_evidence: list[CounterEvidenceItem] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    calibration_status: str = Field(default="uncalibrated")
    disposition: RingDisposition = Field(default=RingDisposition.PENDING_REVIEW)

    @field_validator("discovery_time", "first_seen", "last_seen")
    @classmethod
    def normalize_ring_ts(cls, value: datetime) -> datetime:
        return _ensure_utc(value)

    def all_member_entities(self) -> set[str]:
        """Return canonical union of member accounts, devices, and merchants."""
        return set(self.member_accounts) | set(self.member_devices) | set(self.member_merchants)


class RingDispositionRequest(BaseModel):
    """Analyst disposition update request for a ring candidate."""

    disposition: RingDisposition
    analyst_id: str = Field(..., min_length=1, max_length=64)
    note: str = Field(default="", max_length=1000)


class RingDispositionRecord(BaseModel):
    """Recorded analyst disposition audit entry."""

    disposition_id: str
    candidate_id: str
    disposition: RingDisposition
    analyst_id: str
    note: str = ""
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def normalize_disp_ts(cls, value: datetime) -> datetime:
        return _ensure_utc(value)


class DataQualityReport(BaseModel):
    """Explicit capability and missingness report produced by ingestion adapters."""

    source_system: str
    total_rows: int = Field(..., ge=0)
    valid_events: int = Field(..., ge=0)
    rejected_rows: int = Field(default=0, ge=0)
    capabilities: dict[str, bool] = Field(default_factory=dict)
    missing_rates: dict[str, float] = Field(default_factory=dict)
    label_counts: dict[str, int] = Field(default_factory=dict)
    currency_counts: dict[str, int] = Field(default_factory=dict)
    channel_counts: dict[str, int] = Field(default_factory=dict)
    event_type_counts: dict[str, int] = Field(default_factory=dict)
    unique_accounts: int = Field(default=0, ge=0)
    unique_devices: int = Field(default=0, ge=0)
    unique_merchants: int = Field(default=0, ge=0)
    unique_rings: int = Field(default=0, ge=0)
    duplicate_event_ids: int = Field(default=0, ge=0)
    out_of_order_events: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

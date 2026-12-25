"""GraphGuard: Graph-based fraud ring detection engine."""

from graphguard.schemas import (
    ChannelType,
    EdgeType,
    EntityType,
    FraudAlert,
    FraudRingType,
    GraphConfig,
    RiskScoreResponse,
    TransactionEvent,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ChannelType",
    "EdgeType",
    "EntityType",
    "FraudAlert",
    "FraudRingType",
    "GraphConfig",
    "RiskScoreResponse",
    "TransactionEvent",
]

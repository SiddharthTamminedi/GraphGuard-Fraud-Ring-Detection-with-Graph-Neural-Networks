"""Unit tests for UI Plotly subgraph rendering helpers."""

from __future__ import annotations

from datetime import UTC, datetime

from graphguard.schemas import (
    EdgeType,
    EntityType,
    FeatureContribution,
    RingExplanation,
    SubgraphEdge,
    SubgraphNode,
)
from graphguard.ui.viz import build_plotly_subgraph_figure


def test_build_plotly_subgraph_figure_with_nodes_and_empty() -> None:
    empty_fig = build_plotly_subgraph_figure(RingExplanation())
    assert len(empty_fig.data) == 0

    explanation = RingExplanation(
        top_features=[
            FeatureContribution(feature="dev_shared_accounts", value=4.0, contribution=1.8)
        ],
        subgraph_nodes=[
            SubgraphNode(
                node_id="account:a1", entity_type=EntityType.ACCOUNT, degree=3, is_target=True
            ),
            SubgraphNode(
                node_id="device:d1", entity_type=EntityType.DEVICE, degree=4, is_target=True
            ),
            SubgraphNode(
                node_id="merchant:m1", entity_type=EntityType.MERCHANT, degree=2, is_target=True
            ),
        ],
        suspicious_edges=[
            SubgraphEdge(
                source="account:a1",
                target="device:d1",
                edge_type=EdgeType.USED_DEVICE,
                importance=0.92,
                last_seen=datetime(2026, 1, 1, tzinfo=UTC),
            ),
            SubgraphEdge(
                source="account:a1",
                target="merchant:m1",
                edge_type=EdgeType.TRANSACTED_AT,
                importance=0.45,
                last_seen=datetime(2026, 1, 1, tzinfo=UTC),
            ),
        ],
        summary="Test ring",
    )
    fig = build_plotly_subgraph_figure(explanation)
    assert len(fig.data) >= 3

"""Unit tests for GraphGuard domain schemas and invariants."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from graphguard.schemas import (
    ChannelType,
    FraudAlert,
    GraphConfig,
    RiskScoreResponse,
    TransactionEvent,
)


def test_merchant_transaction_normalizes_timestamp_and_currency() -> None:
    ist = timezone(timedelta(hours=5, minutes=30))
    event = TransactionEvent(
        transaction_id="tx_001",
        timestamp=datetime(2026, 1, 1, 12, 0, tzinfo=ist),
        account_id="acc_1",
        merchant_id="mer_1",
        device_id="dev_1",
        amount=125.50,
        currency="usd",
        channel=ChannelType.ECOMMERCE,
    )
    assert event.timestamp.tzinfo == UTC
    assert event.timestamp.hour == 6
    assert event.timestamp.minute == 30
    assert event.currency == "USD"


def test_naive_timestamp_assumes_utc() -> None:
    event = TransactionEvent(
        transaction_id="tx_002",
        timestamp=datetime(2026, 1, 1, 8, 0),
        account_id="acc_1",
        merchant_id="mer_1",
        device_id="dev_1",
        amount=10.0,
    )
    assert event.timestamp.tzinfo == UTC


def test_non_p2p_requires_merchant_id() -> None:
    with pytest.raises(ValidationError, match="merchant_id is required"):
        TransactionEvent(
            transaction_id="tx_003",
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            account_id="acc_1",
            device_id="dev_1",
            amount=50.0,
            channel=ChannelType.ECOMMERCE,
        )


def test_p2p_requires_distinct_target_account() -> None:
    with pytest.raises(ValidationError, match="target_account_id is required"):
        TransactionEvent(
            transaction_id="tx_004",
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            account_id="acc_1",
            device_id="dev_1",
            amount=50.0,
            channel=ChannelType.P2P_TRANSFER,
        )

    with pytest.raises(ValidationError, match="must differ from account_id"):
        TransactionEvent(
            transaction_id="tx_005",
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            account_id="acc_1",
            target_account_id="acc_1",
            device_id="dev_1",
            amount=50.0,
            channel=ChannelType.P2P_TRANSFER,
        )

    valid_p2p = TransactionEvent(
        transaction_id="tx_006",
        timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        account_id="acc_1",
        target_account_id="acc_2",
        device_id="dev_1",
        amount=50.0,
        channel=ChannelType.P2P_TRANSFER,
    )
    assert valid_p2p.target_account_id == "acc_2"


@pytest.mark.parametrize("bad_amount", [0.0, -5.0, float("nan"), float("inf")])
def test_invalid_amount_rejected(bad_amount: float) -> None:
    with pytest.raises(ValidationError):
        TransactionEvent(
            transaction_id="tx_bad",
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            account_id="acc_1",
            merchant_id="mer_1",
            device_id="dev_1",
            amount=bad_amount,
        )


def test_risk_score_and_graph_config_bounds() -> None:
    cfg = GraphConfig(window_hours=24.0, k_hops=2, max_neighbors_per_hop=20)
    assert cfg.window_hours == 24.0

    with pytest.raises(ValidationError):
        GraphConfig(window_hours=-1.0)

    resp = RiskScoreResponse(
        transaction_id="tx_1",
        risk_score=0.87,
        is_flagged=True,
        threshold=0.5,
        model_version="v0.1.0",
        latency_ms=4.2,
    )
    assert resp.is_flagged

    with pytest.raises(ValidationError):
        RiskScoreResponse(
            transaction_id="tx_1",
            risk_score=1.2,
            is_flagged=True,
            threshold=0.5,
            model_version="v0.1.0",
            latency_ms=4.2,
        )

    alert = FraudAlert(
        alert_id="al_1",
        transaction_id="tx_1",
        timestamp=datetime(2026, 1, 1, 0, 0),
        account_id="acc_1",
        risk_score=0.9,
    )
    assert alert.timestamp.tzinfo == UTC

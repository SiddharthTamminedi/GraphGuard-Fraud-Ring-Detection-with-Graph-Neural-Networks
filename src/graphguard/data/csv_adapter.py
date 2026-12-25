"""Adapter to ingest external tabular transaction CSV files into GraphGuard schemas."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from graphguard.schemas import ChannelType, FraudRingType, TransactionEvent


def load_transactions_from_csv(
    csv_path: str | Path,
    column_map: dict[str, str] | None = None,
    origin_time: datetime | None = None,
    default_currency: str = "USD",
) -> list[TransactionEvent]:
    """Load and validate transaction events from a CSV file.

    Supports either canonical GraphGuard column names or custom mappings (for example,
    Kaggle credit card fraud CSVs with ``Time``, ``Amount``, ``Class``).
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    df = pd.read_csv(path)
    if column_map:
        df = df.rename(columns=column_map)

    base_ts = origin_time or datetime(2026, 1, 1, tzinfo=UTC)
    events: list[TransactionEvent] = []

    for idx, row in df.iterrows():
        tx_id = (
            str(row["transaction_id"]) if "transaction_id" in df.columns else f"csv_tx_{idx:06d}"
        )

        if "timestamp" in df.columns:
            ts_val = pd.to_datetime(row["timestamp"], utc=True).to_pydatetime()
        elif "Time" in df.columns:
            ts_val = base_ts + timedelta(seconds=float(row["Time"]))
        else:
            ts_val = base_ts + timedelta(seconds=float(idx))

        amount_raw = row["amount"] if "amount" in df.columns else row.get("Amount")
        if amount_raw is None or pd.isna(amount_raw):
            raise ValueError(f"Row {idx} missing required amount column")
        amount = float(amount_raw)
        if amount <= 0:
            amount = 0.01

        account_id = (
            str(row["account_id"])
            if "account_id" in df.columns and not pd.isna(row["account_id"])
            else f"csv_acc_{idx % 100:04d}"
        )
        device_id = (
            str(row["device_id"])
            if "device_id" in df.columns and not pd.isna(row["device_id"])
            else f"csv_dev_{idx % 80:04d}"
        )

        raw_channel = str(row.get("channel", ChannelType.ECOMMERCE.value)).lower()
        channel = (
            ChannelType(raw_channel)
            if raw_channel in {c.value for c in ChannelType}
            else ChannelType.ECOMMERCE
        )

        merchant_id = (
            str(row["merchant_id"])
            if "merchant_id" in df.columns and not pd.isna(row["merchant_id"])
            else (None if channel == ChannelType.P2P_TRANSFER else f"csv_mer_{idx % 25:04d}")
        )
        target_account_id = (
            str(row["target_account_id"])
            if "target_account_id" in df.columns and not pd.isna(row["target_account_id"])
            else None
        )

        fraud_col = (
            "is_fraud" if "is_fraud" in df.columns else ("Class" if "Class" in df.columns else None)
        )
        is_fraud = bool(int(row[fraud_col])) if fraud_col and not pd.isna(row[fraud_col]) else None

        ring_type_raw = str(row.get("ring_type", FraudRingType.NONE.value))
        ring_type = (
            FraudRingType(ring_type_raw)
            if ring_type_raw in {r.value for r in FraudRingType}
            else FraudRingType.NONE
        )

        events.append(
            TransactionEvent(
                transaction_id=tx_id,
                timestamp=ts_val,
                account_id=account_id,
                merchant_id=merchant_id,
                target_account_id=target_account_id,
                device_id=device_id,
                amount=amount,
                currency=str(row.get("currency", default_currency)),
                channel=channel,
                merchant_category=str(row.get("merchant_category", "general")),
                is_fraud=is_fraud,
                ring_id=None if pd.isna(row.get("ring_id")) else str(row.get("ring_id")),
                ring_type=ring_type,
            )
        )
    return events

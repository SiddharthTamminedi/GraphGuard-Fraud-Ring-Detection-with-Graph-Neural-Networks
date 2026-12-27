"""PaySim external synthetic mobile-money transaction adapter.

PaySim provides sender/receiver accounts, step offsets, transaction types, amounts,
and transaction fraud labels. It does NOT provide device IDs or fraud-ring IDs;
this adapter leaves ``device_id=None`` and ``ring_id=None`` rather than inventing them.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from graphguard.data.adapters.base import AdapterResult, sha256_file
from graphguard.data.csv_adapter import build_data_quality_report
from graphguard.schemas import (
    ChannelType,
    EventType,
    FraudRingType,
    LabelSource,
    TransactionEvent,
    TransactionStatus,
)

_REQUIRED_PAYSIM_COLS = frozenset({"step", "type", "amount", "nameOrig", "nameDest"})

_PAYSIM_TYPE_MAP: dict[str, tuple[EventType, ChannelType]] = {
    "TRANSFER": (EventType.P2P_TRANSFER, ChannelType.P2P_TRANSFER),
    "PAYMENT": (EventType.PURCHASE, ChannelType.MOBILE_APP),
    "CASH_OUT": (EventType.CASH_WITHDRAWAL, ChannelType.UNKNOWN),
    "CASH_IN": (EventType.CASH_IN, ChannelType.UNKNOWN),
    "DEBIT": (EventType.CASH_WITHDRAWAL, ChannelType.UNKNOWN),
}


def load_paysim_csv(
    csv_path: str | Path,
    origin_time: datetime | None = None,
    max_rows: int | None = None,
) -> AdapterResult:
    """Ingest a PaySim-format CSV without inventing device or ring identifiers."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"PaySim CSV not found: {path}")

    df = pd.read_csv(path, nrows=max_rows)
    missing_cols = sorted(_REQUIRED_PAYSIM_COLS - set(df.columns))
    if missing_cols:
        raise ValueError(f"PaySim CSV missing required columns: {missing_cols}")

    base_ts = origin_time or datetime(2026, 1, 1, tzinfo=UTC)
    base_ts = base_ts.replace(tzinfo=UTC) if base_ts.tzinfo is None else base_ts.astimezone(UTC)

    events: list[TransactionEvent] = []
    rejected = 0
    for idx, row in df.iterrows():
        raw_type = str(row["type"]).strip().upper()
        event_type, channel = _PAYSIM_TYPE_MAP.get(
            raw_type, (EventType.UNKNOWN, ChannelType.UNKNOWN)
        )
        src = str(row["nameOrig"]).strip()
        dst = str(row["nameDest"]).strip()
        amount = float(row["amount"])
        if not src or not dst or amount <= 0.0:
            rejected += 1
            continue

        is_merchant = dst.startswith("M")
        if raw_type == "PAYMENT" or is_merchant:
            merchant_id: str | None = dst
            target_account_id: str | None = None
        else:
            merchant_id = None
            target_account_id = dst if dst != src else None
            if event_type == EventType.P2P_TRANSFER and target_account_id is None:
                rejected += 1
                continue

        is_fraud = (
            bool(int(row["isFraud"]))
            if "isFraud" in df.columns and not pd.isna(row["isFraud"])
            else None
        )
        ts = base_ts + timedelta(hours=float(row["step"]))

        events.append(
            TransactionEvent(
                transaction_id=f"paysim_{idx:08d}",
                timestamp=ts,
                source_system="paysim",
                event_type=event_type,
                status=TransactionStatus.SETTLED,
                account_id=src,
                merchant_id=merchant_id,
                target_account_id=target_account_id,
                device_id=None,  # PaySim never provides device identifiers
                amount=amount,
                currency="UNK",
                channel=channel,
                merchant_category=raw_type.lower(),
                is_fraud=is_fraud,
                label_source=(
                    LabelSource.EXTERNAL_SIMULATOR if is_fraud is not None else LabelSource.UNKNOWN
                ),
                ring_id=None,  # PaySim does not provide ring membership
                ring_type=FraudRingType.NONE,
                scenario_id="paysim",
            )
        )

    warnings = [
        "PaySim timestamps are hourly simulation steps anchored to origin_time "
        f"({base_ts.isoformat()}); not real wall-clock timestamps.",
        "PaySim provides no device_id or ring_id labels; both remain None.",
        "PaySim is synthetic mobile-money data; verify source license before redistribution.",
    ]
    report = build_data_quality_report(
        events,
        source_system="paysim",
        total_rows=int(len(df)),
        rejected_rows=rejected,
        warnings=warnings,
        metadata={
            "timestamps_are_relative_steps": True,
            "origin_time_utc": base_ts.isoformat(),
            "license_warning": "code repo GPL-3.0; verify dataset terms separately",
        },
    )
    manifest = {
        "source_system": "paysim",
        "file_path": str(path),
        "file_sha256": sha256_file(path),
        "rows_read": int(len(df)),
        "valid_events": int(len(events)),
    }
    return AdapterResult(events=events, report=report, manifest=manifest)

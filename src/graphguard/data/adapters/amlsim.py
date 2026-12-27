"""IBM AMLSim external synthetic banking-network transaction adapter.

AMLSim outputs directed account-to-account transfers and optional alert/pattern
identifiers. It does NOT provide device IDs unless explicitly supplied by a custom
schema extension; this adapter leaves ``device_id=None`` rather than inventing one.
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

_REQUIRED_AMLSIM_COLS = frozenset(
    {"TX_ID", "SENDER_ACCOUNT_ID", "RECEIVER_ACCOUNT_ID", "TX_AMOUNT"}
)


def _parse_amlsim_timestamp(raw_val: object, base_ts: datetime) -> tuple[datetime, bool]:
    if raw_val is None or pd.isna(raw_val):
        raise ValueError("AMLSim row missing TIMESTAMP")
    # Integer/float steps are interpreted as days from origin_time (standard AMLSim step unit).
    if isinstance(raw_val, (int, float)):
        return base_ts + timedelta(days=float(raw_val)), True
    raw_str = str(raw_val).strip()
    if raw_str.isdigit():
        return base_ts + timedelta(days=float(int(raw_str))), True
    ts = pd.to_datetime(raw_str, utc=True).to_pydatetime()
    return ts, False


def _map_amlsim_tx_type(raw_type: str | None) -> tuple[EventType, ChannelType]:
    cleaned = (raw_type or "").strip().upper()
    if cleaned in {"TRANSFER", "WIRE", "ACH", "FAN_OUT", "FAN_IN", "CYCLE"}:
        return EventType.P2P_TRANSFER, ChannelType.P2P_TRANSFER
    if cleaned in {"CASH_OUT", "WITHDRAWAL"}:
        return EventType.CASH_WITHDRAWAL, ChannelType.UNKNOWN
    if cleaned in {"CASH_IN", "DEPOSIT"}:
        return EventType.CASH_IN, ChannelType.UNKNOWN
    if cleaned == "REFUND":
        return EventType.REFUND, ChannelType.UNKNOWN
    return EventType.P2P_TRANSFER, ChannelType.P2P_TRANSFER


def load_amlsim_csv(
    transactions_path: str | Path,
    alerts_path: str | Path | None = None,
    origin_time: datetime | None = None,
    max_rows: int | None = None,
    default_currency: str = "UNK",
) -> AdapterResult:
    """Ingest IBM AMLSim ``transactions.csv`` (and optional ``alert_transactions.csv``)."""
    tx_path = Path(transactions_path)
    if not tx_path.exists():
        raise FileNotFoundError(f"AMLSim transactions CSV not found: {tx_path}")

    df = pd.read_csv(tx_path, nrows=max_rows)
    missing_cols = sorted(_REQUIRED_AMLSIM_COLS - set(df.columns))
    if missing_cols:
        raise ValueError(f"AMLSim CSV missing required columns: {missing_cols}")
    if "TIMESTAMP" not in df.columns:
        raise ValueError("AMLSim CSV missing required 'TIMESTAMP' column")

    alert_map: dict[str, tuple[str, str]] = {}
    checksums: dict[str, str] = {tx_path.name: sha256_file(tx_path)}
    if alerts_path is not None:
        ap = Path(alerts_path)
        if not ap.exists():
            raise FileNotFoundError(f"AMLSim alerts CSV not found: {ap}")
        checksums[ap.name] = sha256_file(ap)
        adf = pd.read_csv(ap)
        if {"TX_ID", "ALERT_ID"}.issubset(adf.columns):
            for _, arow in adf.iterrows():
                tx_key = str(arow["TX_ID"]).strip()
                alert_id = str(arow["ALERT_ID"]).strip()
                atype = (
                    str(arow["ALERT_TYPE"]).strip().lower()
                    if "ALERT_TYPE" in adf.columns and not pd.isna(arow["ALERT_TYPE"])
                    else "amlsim_alert"
                )
                alert_map[tx_key] = (alert_id, atype)

    base_ts = origin_time or datetime(2026, 1, 1, tzinfo=UTC)
    base_ts = base_ts.replace(tzinfo=UTC) if base_ts.tzinfo is None else base_ts.astimezone(UTC)

    events: list[TransactionEvent] = []
    rejected = 0
    saw_relative_steps = False

    for _, row in df.iterrows():
        tx_id = str(row["TX_ID"]).strip()
        src = str(row["SENDER_ACCOUNT_ID"]).strip()
        dst = str(row["RECEIVER_ACCOUNT_ID"]).strip()
        amount = float(row["TX_AMOUNT"])
        if not tx_id or not src or not dst or src == dst:
            rejected += 1
            continue

        raw_type = (
            str(row["TX_TYPE"]) if "TX_TYPE" in df.columns and not pd.isna(row["TX_TYPE"]) else None
        )
        event_type, channel = _map_amlsim_tx_type(raw_type)
        if amount <= 0.0 and event_type != EventType.REFUND:
            rejected += 1
            continue

        ts, is_rel = _parse_amlsim_timestamp(row["TIMESTAMP"], base_ts)
        saw_relative_steps = saw_relative_steps or is_rel

        is_fraud: bool | None = None
        if "IS_FRAUD" in df.columns and not pd.isna(row["IS_FRAUD"]):
            is_fraud = bool(int(row["IS_FRAUD"]))

        ring_id: str | None = None
        scenario_id = "amlsim"
        if "ALERT_ID" in df.columns and not pd.isna(row["ALERT_ID"]):
            raw_aid = str(row["ALERT_ID"]).strip()
            if raw_aid and raw_aid != "-1":
                ring_id = f"amlsim_alert_{raw_aid}"
        elif tx_id in alert_map:
            aid, atype = alert_map[tx_id]
            ring_id = f"amlsim_alert_{aid}"
            scenario_id = f"amlsim_{atype}"

        # AMLSim ALERT_ID maps to evaluation ring_id; keep ring_type as NONE unless mapped.
        raw_dev = (
            str(row["DEVICE_ID"]).strip()
            if "DEVICE_ID" in df.columns and not pd.isna(row["DEVICE_ID"])
            else None
        )
        raw_curr = (
            str(row["CURRENCY"]).strip().upper()
            if "CURRENCY" in df.columns and not pd.isna(row["CURRENCY"])
            else default_currency
        )

        events.append(
            TransactionEvent(
                transaction_id=f"amlsim_{tx_id}",
                timestamp=ts,
                source_system="amlsim",
                event_type=event_type,
                status=TransactionStatus.SETTLED,
                account_id=src,
                target_account_id=dst,
                device_id=raw_dev or None,
                amount=amount,
                currency=raw_curr,
                channel=channel,
                merchant_category=(raw_type or "transfer").lower(),
                is_fraud=is_fraud,
                label_source=(
                    LabelSource.EXTERNAL_SIMULATOR if is_fraud is not None else LabelSource.UNKNOWN
                ),
                ring_id=ring_id,
                ring_type=FraudRingType.NONE,
                scenario_id=scenario_id,
            )
        )

    warnings = [
        "AMLSim is a synthetic multi-agent banking simulator, not real-world fraud data.",
        "AMLSim ALERT_ID values are stored only in ring_id/scenario_id for evaluation, "
        "never fed as model features.",
    ]
    if saw_relative_steps:
        warnings.append(
            "Numeric AMLSim TIMESTAMP steps were anchored to origin_time "
            f"({base_ts.isoformat()}) using 1 day/step."
        )

    report = build_data_quality_report(
        events,
        source_system="amlsim",
        total_rows=int(len(df)),
        rejected_rows=rejected,
        warnings=warnings,
        metadata={
            "timestamps_are_relative_steps": saw_relative_steps,
            "origin_time_utc": base_ts.isoformat(),
            "license_note": "IBM AMLSim repo Apache-2.0; verify generated output terms",
        },
    )
    manifest = {
        "source_system": "amlsim",
        "raw_file_checksums": checksums,
        "rows_read": int(len(df)),
        "valid_events": int(len(events)),
    }
    return AdapterResult(events=events, report=report, manifest=manifest)

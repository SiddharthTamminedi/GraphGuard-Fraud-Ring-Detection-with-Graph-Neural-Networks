"""Strict CSV ingestion adapters that preserve missingness and never fabricate identities."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from graphguard.schemas import (
    ChannelType,
    DataQualityReport,
    EventType,
    FraudRingType,
    LabelSource,
    TransactionEvent,
    TransactionStatus,
)

_CHANNEL_VALUES = {c.value for c in ChannelType}
_EVENT_TYPE_VALUES = {e.value for e in EventType}
_STATUS_VALUES = {s.value for s in TransactionStatus}
_RING_TYPE_VALUES = {r.value for r in FraudRingType}
_LABEL_SOURCE_VALUES = {ls.value for ls in LabelSource}


def _clean_optional_str(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    cleaned = str(value).strip()
    return cleaned if cleaned else None


def build_data_quality_report(
    events: list[TransactionEvent],
    source_system: str,
    *,
    total_rows: int | None = None,
    rejected_rows: int = 0,
    warnings: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> DataQualityReport:
    """Summarize missingness, label provenance, capability flags, and temporal integrity."""
    n = len(events)
    tot = total_rows if total_rows is not None else n
    warn_list = list(warnings or [])

    if n == 0:
        return DataQualityReport(
            source_system=source_system,
            total_rows=tot,
            valid_events=0,
            rejected_rows=rejected_rows,
            capabilities={
                "graph_capable": False,
                "tabular_capable": False,
                "has_device_id": False,
                "has_merchant_id": False,
                "has_account_transfers": False,
                "has_ring_labels": False,
                "has_real_timestamps": False,
            },
            warnings=warn_list,
            metadata=dict(metadata or {}),
        )

    missing_device = sum(1 for e in events if e.device_id is None)
    missing_merchant = sum(1 for e in events if e.merchant_id is None)
    missing_target = sum(1 for e in events if e.target_account_id is None)
    missing_channel = sum(1 for e in events if e.channel == ChannelType.UNKNOWN)
    missing_currency = sum(1 for e in events if e.currency == "UNK")
    missing_label = sum(1 for e in events if e.is_fraud is None)
    missing_ring = sum(1 for e in events if e.ring_id is None)

    label_counts = Counter(
        "positive" if e.is_fraud is True else ("negative" if e.is_fraud is False else "unknown")
        for e in events
    )
    currency_counts = Counter(e.currency for e in events)
    channel_counts = Counter(e.channel.value for e in events)
    event_type_counts = Counter(e.event_type.value for e in events)

    seen_ids: set[str] = set()
    dup_ids = 0
    out_of_order = 0
    prev_ts: datetime | None = None
    for ev in events:
        if ev.transaction_id in seen_ids:
            dup_ids += 1
        else:
            seen_ids.add(ev.transaction_id)
        if prev_ts is not None and ev.timestamp < prev_ts:
            out_of_order += 1
        prev_ts = ev.timestamp

    unique_accounts = len(
        {e.account_id for e in events}
        | {e.target_account_id for e in events if e.target_account_id is not None}
    )
    unique_devices = len({e.device_id for e in events if e.device_id is not None})
    unique_merchants = len({e.merchant_id for e in events if e.merchant_id is not None})
    unique_rings = len({e.ring_id for e in events if e.ring_id is not None})

    if missing_device == n:
        warn_list.append("No device_id observed in source; device nodes/edges are omitted.")
    if missing_currency > 0:
        warn_list.append(f"{missing_currency}/{n} events lack explicit ISO currency ('UNK').")
    elif len(currency_counts) > 1:
        warn_list.append(
            f"Multiple currencies detected ({sorted(currency_counts)}); "
            "raw aggregates should not mix currencies without FX normalization."
        )
    if missing_label > 0:
        warn_list.append(
            f"{missing_label}/{n} events have unknown fraud labels; "
            "kept as None rather than recoded to negative."
        )
    if out_of_order > 0:
        warn_list.append(
            f"{out_of_order} out-of-order event timestamps detected; sort or use event-time store."
        )
    if dup_ids > 0:
        warn_list.append(f"{dup_ids} duplicate transaction_id values detected.")

    has_device = unique_devices > 0
    has_merchant = unique_merchants > 0
    has_transfers = any(e.target_account_id is not None for e in events)
    timestamps_relative = bool((metadata or {}).get("timestamps_are_relative_steps", False))

    return DataQualityReport(
        source_system=source_system,
        total_rows=tot,
        valid_events=n,
        rejected_rows=rejected_rows,
        capabilities={
            "graph_capable": bool(has_merchant or has_transfers or has_device),
            "tabular_capable": True,
            "has_device_id": has_device,
            "has_merchant_id": has_merchant,
            "has_account_transfers": has_transfers,
            "has_ring_labels": unique_rings > 0,
            "has_real_timestamps": not timestamps_relative,
        },
        missing_rates={
            "device_id": round(missing_device / n, 5),
            "merchant_id": round(missing_merchant / n, 5),
            "target_account_id": round(missing_target / n, 5),
            "channel_unknown": round(missing_channel / n, 5),
            "currency_unknown": round(missing_currency / n, 5),
            "label_unknown": round(missing_label / n, 5),
            "ring_id": round(missing_ring / n, 5),
        },
        label_counts=dict(label_counts),
        currency_counts=dict(currency_counts),
        channel_counts=dict(channel_counts),
        event_type_counts=dict(event_type_counts),
        unique_accounts=unique_accounts,
        unique_devices=unique_devices,
        unique_merchants=unique_merchants,
        unique_rings=unique_rings,
        duplicate_event_ids=dup_ids,
        out_of_order_events=out_of_order,
        warnings=warn_list,
        metadata=dict(metadata or {}),
    )


def load_transactions_from_csv(
    csv_path: str | Path,
    column_map: dict[str, str] | None = None,
    origin_time: datetime | None = None,
    default_currency: str = "UNK",
    source_system: str = "csv",
    label_source: LabelSource = LabelSource.UNKNOWN,
    require_device_id: bool = False,
) -> list[TransactionEvent]:
    """Load and validate graph-capable transaction events from a CSV file.

    Refuses to fabricate missing ``account_id``, ``device_id``, ``merchant_id``,
    or row-index timestamps. Zero/negative amounts are preserved for refund,
    reversal, and chargeback event types; unknown channels stay ``unknown``;
    missing labels stay ``None``.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    df = pd.read_csv(path)
    if column_map:
        df = df.rename(columns=column_map)

    if "account_id" not in df.columns:
        raise ValueError(
            "CSV lacks required 'account_id' column. GraphGuard never fabricates synthetic "
            "account IDs; use load_tabular_csv_with_report() for identity-free tabular datasets."
        )
    if "timestamp" not in df.columns and not ("Time" in df.columns and origin_time is not None):
        raise ValueError(
            "CSV lacks a 'timestamp' column (or relative 'Time' column paired with explicit "
            "origin_time). GraphGuard never invents timestamps from row order."
        )
    if require_device_id and "device_id" not in df.columns:
        raise ValueError("CSV lacks required 'device_id' column (require_device_id=True).")
    if "transaction_id" not in df.columns:
        raise ValueError(
            "CSV lacks required 'transaction_id' column for idempotent event tracking."
        )
    if "amount" not in df.columns and "Amount" not in df.columns:
        raise ValueError("CSV lacks required 'amount' column.")

    events: list[TransactionEvent] = []
    for idx, row in df.iterrows():
        tx_id = _clean_optional_str(row.get("transaction_id"))
        if tx_id is None:
            raise ValueError(f"Row {idx} missing required transaction_id")

        account_id = _clean_optional_str(row.get("account_id"))
        if account_id is None:
            raise ValueError(f"Row {idx} missing required account_id")

        if "timestamp" in df.columns:
            raw_ts = row.get("timestamp")
            if raw_ts is None or pd.isna(raw_ts):
                raise ValueError(f"Row {idx} missing required timestamp")
            ts_val = pd.to_datetime(raw_ts, utc=True).to_pydatetime()
        else:
            assert origin_time is not None
            raw_rel = row.get("Time")
            if raw_rel is None or pd.isna(raw_rel):
                raise ValueError(f"Row {idx} missing relative Time value")
            base_ts = origin_time.replace(tzinfo=UTC) if origin_time.tzinfo is None else origin_time
            ts_val = base_ts.astimezone(UTC) + timedelta(seconds=float(raw_rel))

        amount_raw = row["amount"] if "amount" in df.columns else row.get("Amount")
        if amount_raw is None or pd.isna(amount_raw):
            raise ValueError(f"Row {idx} missing required amount value")
        amount = float(amount_raw)

        device_id = _clean_optional_str(row.get("device_id"))
        if require_device_id and device_id is None:
            raise ValueError(f"Row {idx} missing required device_id")

        merchant_id = _clean_optional_str(row.get("merchant_id"))
        target_account_id = _clean_optional_str(row.get("target_account_id"))

        raw_channel = _clean_optional_str(row.get("channel"))
        if raw_channel is not None and raw_channel.lower() in _CHANNEL_VALUES:
            channel = ChannelType(raw_channel.lower())
        else:
            channel = ChannelType.UNKNOWN

        raw_event_type = _clean_optional_str(row.get("event_type"))
        if raw_event_type is not None and raw_event_type.lower() in _EVENT_TYPE_VALUES:
            event_type = EventType(raw_event_type.lower())
        elif target_account_id is not None and merchant_id is None:
            event_type = EventType.P2P_TRANSFER
        elif amount <= 0.0:
            raise ValueError(
                f"Row {idx} has non-positive amount ({amount}) without explicit refund/reversal "
                "event_type; refusing to coerce amount."
            )
        else:
            event_type = EventType.PURCHASE

        raw_status = _clean_optional_str(row.get("status"))
        status = (
            TransactionStatus(raw_status.lower())
            if raw_status is not None and raw_status.lower() in _STATUS_VALUES
            else TransactionStatus.UNKNOWN
        )

        raw_currency = _clean_optional_str(row.get("currency"))
        currency = raw_currency.upper() if raw_currency is not None else default_currency

        fraud_col = (
            "is_fraud" if "is_fraud" in df.columns else ("Class" if "Class" in df.columns else None)
        )
        is_fraud = bool(int(row[fraud_col])) if fraud_col and not pd.isna(row[fraud_col]) else None

        raw_ls = _clean_optional_str(row.get("label_source"))
        row_label_source = (
            LabelSource(raw_ls.lower())
            if raw_ls is not None and raw_ls.lower() in _LABEL_SOURCE_VALUES
            else label_source
        )

        ring_type_raw = _clean_optional_str(row.get("ring_type"))
        ring_type = (
            FraudRingType(ring_type_raw)
            if ring_type_raw is not None and ring_type_raw in _RING_TYPE_VALUES
            else FraudRingType.NONE
        )

        raw_cat = _clean_optional_str(row.get("merchant_category"))
        raw_ingested = row.get("ingested_at")
        ingested_at = (
            pd.to_datetime(raw_ingested, utc=True).to_pydatetime()
            if raw_ingested is not None and not pd.isna(raw_ingested)
            else None
        )
        raw_label_eff = row.get("label_effective_time")
        label_eff = (
            pd.to_datetime(raw_label_eff, utc=True).to_pydatetime()
            if raw_label_eff is not None and not pd.isna(raw_label_eff)
            else None
        )

        events.append(
            TransactionEvent(
                transaction_id=tx_id,
                timestamp=ts_val,
                ingested_at=ingested_at,
                source_system=source_system,
                event_type=event_type,
                status=status,
                account_id=account_id,
                merchant_id=merchant_id,
                target_account_id=target_account_id,
                device_id=device_id,
                amount=amount,
                currency=currency,
                channel=channel,
                merchant_category=raw_cat or "unknown",
                is_fraud=is_fraud,
                label_source=row_label_source,
                label_effective_time=label_eff,
                ring_id=_clean_optional_str(row.get("ring_id")),
                ring_type=ring_type,
                scenario_id=_clean_optional_str(row.get("scenario_id")),
            )
        )
    return events


def load_tabular_csv_with_report(
    csv_path: str | Path,
    source_system: str = "tabular_csv",
    label_column: str | None = "Class",
    amount_column: str = "Amount",
    time_column: str | None = "Time",
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Ingest identity-free tabular fraud CSVs (e.g., European Credit Card Fraud) honestly.

    Marks ``graph_capable=False`` so downstream pipelines never fabricate graph links.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    df = pd.read_csv(path)
    if amount_column not in df.columns:
        raise ValueError(f"Tabular CSV missing expected amount column '{amount_column}'")

    warnings = [
        "Dataset lacks genuine account/device/counterparty identifiers; "
        "marked tabular-only (graph_capable=False). No synthetic graph edges created."
    ]
    label_counts: dict[str, int] = {}
    if label_column and label_column in df.columns:
        series = df[label_column]
        pos = int((series == 1).sum())
        neg = int((series == 0).sum())
        unk = int(series.isna().sum())
        label_counts = {"positive": pos, "negative": neg, "unknown": unk}
    else:
        label_counts = {"positive": 0, "negative": 0, "unknown": int(len(df))}

    missing_rates = {col: round(float(df[col].isna().mean()), 5) for col in df.columns}
    has_time = bool(time_column and time_column in df.columns)
    report = DataQualityReport(
        source_system=source_system,
        total_rows=int(len(df)),
        valid_events=int(len(df)),
        rejected_rows=0,
        capabilities={
            "graph_capable": False,
            "tabular_capable": True,
            "has_device_id": False,
            "has_merchant_id": False,
            "has_account_transfers": False,
            "has_ring_labels": False,
            "has_real_timestamps": has_time,
        },
        missing_rates=missing_rates,
        label_counts=label_counts,
        warnings=warnings,
        metadata={"columns": list(df.columns)},
    )
    return df, report

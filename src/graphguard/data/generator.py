"""Deterministic synthetic transaction stream generator with planted fraud rings."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from graphguard.config import DataPipelineConfig
from graphguard.schemas import ChannelType, FraudRingType, TransactionEvent

_MERCHANT_CATEGORIES = (
    "retail",
    "grocery",
    "electronics",
    "travel",
    "digital_goods",
    "dining",
    "utilities",
)


def _parse_start_time(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _sample_amount(rng: np.random.Generator, mean_log: float = 3.8, sigma: float = 0.85) -> float:
    raw = float(np.exp(rng.normal(mean_log, sigma)))
    return round(min(max(raw, 2.5), 4500.0), 2)


def _generate_benign_events(
    rng: np.random.Generator,
    config: DataPipelineConfig,
    start_dt: datetime,
) -> list[TransactionEvent]:
    accounts = [f"acc_{i:04d}" for i in range(config.num_accounts)]
    merchants = [f"mer_{i:04d}" for i in range(config.num_merchants)]
    devices = [f"dev_{i:04d}" for i in range(config.num_devices)]

    # Power-law merchant popularity so benign high-degree hub merchants exist naturally.
    raw_weights = 1.0 / (np.arange(1, config.num_merchants + 1) ** 0.85)
    merchant_probs = raw_weights / raw_weights.sum()
    merchant_cats = {
        m: str(_MERCHANT_CATEGORIES[i % len(_MERCHANT_CATEGORIES)]) for i, m in enumerate(merchants)
    }

    # Each account has 1-2 primary devices; ~10% share a household device legitimately.
    account_devices: dict[str, list[str]] = {}
    for idx, acc in enumerate(accounts):
        primary = devices[idx % config.num_devices]
        devs = [primary]
        if rng.random() < 0.15:
            devs.append(devices[int(rng.integers(0, config.num_devices))])
        if idx > 0 and rng.random() < 0.08:
            # Benign household device sharing with neighboring account
            devs[0] = account_devices[accounts[idx - 1]][0]
        account_devices[acc] = devs

    events: list[TransactionEvent] = []
    duration_sec = config.duration_hours * 3600.0
    offsets = np.sort(rng.uniform(0.0, duration_sec, size=config.num_benign_transactions))

    for i, offset in enumerate(offsets):
        acc = accounts[int(rng.integers(0, config.num_accounts))]
        dev = str(rng.choice(account_devices[acc]))
        ts = start_dt + timedelta(seconds=float(offset))

        if rng.random() < 0.14:
            # Benign P2P transfer
            target = accounts[int(rng.integers(0, config.num_accounts))]
            if target == acc:
                target = accounts[(accounts.index(acc) + 1) % config.num_accounts]
            events.append(
                TransactionEvent(
                    transaction_id=f"tx_b_{i:06d}",
                    timestamp=ts,
                    account_id=acc,
                    target_account_id=target,
                    device_id=dev,
                    amount=_sample_amount(rng, mean_log=3.9, sigma=0.75),
                    channel=ChannelType.P2P_TRANSFER,
                    merchant_category="p2p",
                    is_fraud=False,
                    ring_type=FraudRingType.NONE,
                )
            )
        else:
            mer = str(rng.choice(merchants, p=merchant_probs))
            r_ch = rng.random()
            if r_ch < 0.30:
                channel = ChannelType.CARD_PRESENT
            elif r_ch < 0.80:
                channel = ChannelType.ECOMMERCE
            else:
                channel = ChannelType.MOBILE_APP
            events.append(
                TransactionEvent(
                    transaction_id=f"tx_b_{i:06d}",
                    timestamp=ts,
                    account_id=acc,
                    merchant_id=mer,
                    device_id=dev,
                    amount=_sample_amount(rng, mean_log=3.75, sigma=0.85),
                    channel=channel,
                    merchant_category=merchant_cats[mer],
                    is_fraud=False,
                    ring_type=FraudRingType.NONE,
                )
            )
    return events


def _spread_ring_windows(
    rng: np.random.Generator,
    count: int,
    duration_hours: float,
) -> list[float]:
    """Place rings evenly across early, mid, and late timeline so val/test have unseen rings."""
    if count <= 0:
        return []
    anchors = np.linspace(0.08 * duration_hours, 0.92 * duration_hours, num=count)
    jitter = rng.uniform(-0.03 * duration_hours, 0.03 * duration_hours, size=count)
    return [
        float(np.clip(a + j, 1.0, max(duration_hours - 2.0, 1.5)))
        for a, j in zip(anchors, jitter, strict=True)
    ]


def _inject_shared_device_rings(
    rng: np.random.Generator,
    config: DataPipelineConfig,
    start_dt: datetime,
    tx_counter_start: int,
) -> list[TransactionEvent]:
    events: list[TransactionEvent] = []
    tx_idx = tx_counter_start
    anchors = _spread_ring_windows(rng, config.num_shared_device_rings, config.duration_hours)

    for r_idx, anchor_hr in enumerate(anchors):
        ring_id = f"ring_ato_{r_idx:03d}"
        ring_size = int(rng.integers(4, 8))
        # Use dedicated ring accounts + attacker devices so rings are structurally clean
        # and generalize inductively across temporal splits.
        ring_accounts = [f"acc_ato_{r_idx}_{k}" for k in range(ring_size)]
        attacker_devices = [f"dev_ato_{r_idx}_0", f"dev_ato_{r_idx}_1"]
        ring_merchants = [f"mer_{int(rng.integers(0, config.num_merchants)):04d}" for _ in range(4)]

        # Pre-ring warm-up benign-looking anchor activity on individual devices
        base_ts = start_dt + timedelta(hours=anchor_hr)
        for acc_idx, acc in enumerate(ring_accounts):
            own_dev = f"dev_ato_legit_{r_idx}_{acc_idx}"
            mer = ring_merchants[acc_idx % len(ring_merchants)]
            events.append(
                TransactionEvent(
                    transaction_id=f"tx_f_{tx_idx:06d}",
                    timestamp=base_ts - timedelta(hours=float(rng.uniform(0.5, 4.0))),
                    account_id=acc,
                    merchant_id=mer,
                    device_id=own_dev,
                    amount=_sample_amount(rng, mean_log=3.6, sigma=0.6),
                    channel=ChannelType.ECOMMERCE,
                    merchant_category="retail",
                    is_fraud=False,
                    ring_type=FraudRingType.NONE,
                )
            )
            tx_idx += 1

        # Coordinated ATO burst using shared attacker devices
        for step in range(ring_size * 2):
            acc = ring_accounts[step % ring_size]
            dev = attacker_devices[step % len(attacker_devices)]
            mer = ring_merchants[int(rng.integers(0, len(ring_merchants)))]
            ts = base_ts + timedelta(minutes=float(rng.uniform(1.0, 90.0)))
            events.append(
                TransactionEvent(
                    transaction_id=f"tx_f_{tx_idx:06d}",
                    timestamp=ts,
                    account_id=acc,
                    merchant_id=mer,
                    device_id=dev,
                    amount=_sample_amount(rng, mean_log=4.1, sigma=0.65),
                    channel=ChannelType.ECOMMERCE,
                    merchant_category="digital_goods",
                    is_fraud=True,
                    ring_id=ring_id,
                    ring_type=FraudRingType.SHARED_DEVICE_ATO,
                )
            )
            tx_idx += 1
    return events


def _inject_mule_chains(
    rng: np.random.Generator,
    config: DataPipelineConfig,
    start_dt: datetime,
    tx_counter_start: int,
) -> list[TransactionEvent]:
    events: list[TransactionEvent] = []
    tx_idx = tx_counter_start
    anchors = _spread_ring_windows(rng, config.num_mule_chains, config.duration_hours)

    for r_idx, anchor_hr in enumerate(anchors):
        ring_id = f"ring_mule_{r_idx:03d}"
        chain_len = int(rng.integers(4, 7))
        mules = [f"acc_mule_{r_idx}_{k}" for k in range(chain_len)]
        controller_dev = f"dev_mule_ctrl_{r_idx}"
        base_ts = start_dt + timedelta(hours=anchor_hr)

        # Two rapid layering passes through the mule cycle A0 -> A1 -> ... -> A(n-1) -> A0
        for pass_idx in range(2):
            pass_amount = _sample_amount(rng, mean_log=4.2, sigma=0.5)
            cur_ts = base_ts + timedelta(minutes=pass_idx * 35.0)
            for hop in range(chain_len):
                src = mules[hop]
                dst = mules[(hop + 1) % chain_len]
                # Mule accounts split use between own device and shared controller device
                dev = controller_dev if hop % 2 == 0 else f"dev_mule_{r_idx}_{hop}"
                cur_ts = cur_ts + timedelta(minutes=float(rng.uniform(2.0, 8.0)))
                # Slight fee/split decay along mule hops
                hop_amount = round(max(pass_amount * (0.94**hop), 10.0), 2)
                events.append(
                    TransactionEvent(
                        transaction_id=f"tx_f_{tx_idx:06d}",
                        timestamp=cur_ts,
                        account_id=src,
                        target_account_id=dst,
                        device_id=dev,
                        amount=hop_amount,
                        channel=ChannelType.P2P_TRANSFER,
                        merchant_category="p2p",
                        is_fraud=True,
                        ring_id=ring_id,
                        ring_type=FraudRingType.MULE_CHAIN,
                    )
                )
                tx_idx += 1
    return events


def _inject_merchant_collusion_rings(
    rng: np.random.Generator,
    config: DataPipelineConfig,
    start_dt: datetime,
    tx_counter_start: int,
) -> list[TransactionEvent]:
    events: list[TransactionEvent] = []
    tx_idx = tx_counter_start
    anchors = _spread_ring_windows(rng, config.num_merchant_collusion_rings, config.duration_hours)

    for r_idx, anchor_hr in enumerate(anchors):
        ring_id = f"ring_mcol_{r_idx:03d}"
        ring_accounts = [f"acc_mcol_{r_idx}_{k}" for k in range(5)]
        shell_merchants = [f"mer_shell_{r_idx}_0", f"mer_shell_{r_idx}_1"]
        shared_devs = [f"dev_mcol_{r_idx}_0", f"dev_mcol_{r_idx}_1"]
        base_ts = start_dt + timedelta(hours=anchor_hr)

        for step in range(14):
            acc = ring_accounts[step % len(ring_accounts)]
            mer = shell_merchants[step % len(shell_merchants)]
            dev = shared_devs[step % len(shared_devs)]
            ts = base_ts + timedelta(minutes=float(rng.uniform(1.0, 120.0)))
            events.append(
                TransactionEvent(
                    transaction_id=f"tx_f_{tx_idx:06d}",
                    timestamp=ts,
                    account_id=acc,
                    merchant_id=mer,
                    device_id=dev,
                    amount=_sample_amount(rng, mean_log=4.05, sigma=0.55),
                    channel=ChannelType.MOBILE_APP,
                    merchant_category="electronics",
                    is_fraud=True,
                    ring_id=ring_id,
                    ring_type=FraudRingType.MERCHANT_COLLUSION,
                )
            )
            tx_idx += 1
    return events


def dataframe_from_events(events: list[TransactionEvent]) -> pd.DataFrame:
    """Convert validated TransactionEvent objects into a chronologically sorted DataFrame."""
    records = [e.model_dump(mode="python") for e in events]
    df = pd.DataFrame.from_records(records)
    if df.empty:
        return df
    for col in ("channel", "ring_type", "event_type", "status", "label_source"):
        if col in df.columns:
            df[col] = df[col].astype(str)
    df = df.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)
    return df


_NULLABLE_EVENT_FIELDS = (
    "ingested_at",
    "merchant_id",
    "target_account_id",
    "device_id",
    "amount_normalised",
    "fx_rate_source",
    "fx_rate_time",
    "is_fraud",
    "label_effective_time",
    "ring_id",
    "scenario_id",
)


def events_from_dataframe(df: pd.DataFrame) -> list[TransactionEvent]:
    """Validate and convert a DataFrame back into TransactionEvent objects."""
    events: list[TransactionEvent] = []
    for row in df.to_dict(orient="records"):
        for col in _NULLABLE_EVENT_FIELDS:
            if col in row and pd.isna(row[col]):
                row[col] = None
        events.append(TransactionEvent.model_validate(row))
    return events


def generate_synthetic_transactions(config: DataPipelineConfig | None = None) -> pd.DataFrame:
    """Generate a deterministic transaction stream containing benign traffic and fraud rings."""
    cfg = config or DataPipelineConfig()
    rng = np.random.default_rng(cfg.seed)
    start_dt = _parse_start_time(cfg.start_time)

    benign = _generate_benign_events(rng, cfg, start_dt)
    ato_events = _inject_shared_device_rings(rng, cfg, start_dt, tx_counter_start=0)
    mule_events = _inject_mule_chains(rng, cfg, start_dt, tx_counter_start=len(ato_events))
    mcol_events = _inject_merchant_collusion_rings(
        rng, cfg, start_dt, tx_counter_start=len(ato_events) + len(mule_events)
    )

    all_events = benign + ato_events + mule_events + mcol_events
    return dataframe_from_events(all_events)


def summarize_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Return high-level counts and fraud statistics for a transaction DataFrame."""
    if df.empty:
        return {"total_transactions": 0, "fraud_count": 0, "fraud_rate": 0.0, "ring_types": {}}
    fraud_series = df["is_fraud"].fillna(False).astype(bool)
    fraud_count = int(fraud_series.sum())
    ring_counts = {str(k): int(v) for k, v in df["ring_type"].value_counts().to_dict().items()}
    return {
        "total_transactions": int(len(df)),
        "fraud_count": fraud_count,
        "fraud_rate": round(fraud_count / len(df), 5),
        "unique_accounts": int(df["account_id"].nunique()),
        "unique_merchants": int(df["merchant_id"].dropna().nunique()),
        "unique_devices": int(df["device_id"].nunique()),
        "ring_types": ring_counts,
        "start_time": df["timestamp"].min().isoformat(),
        "end_time": df["timestamp"].max().isoformat(),
    }

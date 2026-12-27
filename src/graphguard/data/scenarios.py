"""Hard-negative and channel-diversified stress-test scenarios for GraphGuard evaluation.

Unlike the legacy default fixture (where each fraud family had a fixed channel and clean
isolated structure), this module introduces:
- benign household/corporate shared devices (hard negatives)
- benign recurring treasury/settlement cycles (hard negatives)
- channel-diversified fraud rings (removes trivial channel->label shortcut)
- low-and-slow rings and partial missing device IDs
- refunds/reversals and optional mixed-currency events
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from graphguard.config import DataPipelineConfig
from graphguard.data.generator import dataframe_from_events
from graphguard.schemas import (
    ChannelType,
    EventType,
    FraudRingType,
    LabelSource,
    TransactionEvent,
    TransactionStatus,
)


@dataclass(frozen=True)
class GroundTruthRing:
    """Evaluation-only ground-truth coordinated group (never passed as model features)."""

    ring_id: str
    ring_type: str
    is_fraud: bool
    scenario_id: str
    member_accounts: frozenset[str]
    member_devices: frozenset[str]
    member_merchants: frozenset[str]
    transaction_ids: frozenset[str]
    first_seen: datetime
    last_seen: datetime


def _sample_amount(rng: np.random.Generator, mean_log: float = 3.85, sigma: float = 0.85) -> float:
    return round(min(max(float(np.exp(rng.normal(mean_log, sigma))), 2.5), 5000.0), 2)


def generate_hard_negative_dataset(
    config: DataPipelineConfig | None = None,
    *,
    missing_device_rate: float = 0.08,
    include_mixed_currency: bool = False,
    include_refunds: bool = True,
) -> tuple[pd.DataFrame, list[GroundTruthRing]]:
    """Generate a channel-diversified stream with legitimate coordinated hard negatives."""
    cfg = config or DataPipelineConfig(include_hard_negatives=True)
    rng = np.random.default_rng(cfg.seed)
    start_dt = datetime.fromisoformat(cfg.start_time.replace("Z", "+00:00"))
    start_dt = start_dt.replace(tzinfo=UTC) if start_dt.tzinfo is None else start_dt.astimezone(UTC)

    accounts = [f"hn_acc_{i:04d}" for i in range(cfg.num_accounts)]
    merchants = [f"hn_mer_{i:04d}" for i in range(cfg.num_merchants)]
    devices = [f"hn_dev_{i:04d}" for i in range(cfg.num_devices)]
    channels = (ChannelType.ECOMMERCE, ChannelType.MOBILE_APP, ChannelType.CARD_PRESENT)
    currencies = ("USD", "EUR", "GBP") if include_mixed_currency else ("USD",)

    # Power-law merchant popularity (creates legitimate high-degree hubs)
    weights = 1.0 / (np.arange(1, cfg.num_merchants + 1) ** 0.9)
    mer_probs = weights / weights.sum()

    events: list[TransactionEvent] = []
    ground_truth: list[GroundTruthRing] = []

    # 1. Background benign activity across all channels, occasional missing device & refunds
    offsets = np.sort(
        rng.uniform(0.0, cfg.duration_hours * 3600.0, size=cfg.num_benign_transactions)
    )
    for i, off in enumerate(offsets):
        acc = accounts[int(rng.integers(0, cfg.num_accounts))]
        raw_dev = devices[i % cfg.num_devices] if rng.random() < 0.7 else str(rng.choice(devices))
        dev: str | None = None if rng.random() < missing_device_rate else raw_dev
        ts = start_dt + timedelta(seconds=float(off))
        currency = str(rng.choice(currencies))

        if rng.random() < 0.22:
            target = accounts[int(rng.integers(0, cfg.num_accounts))]
            if target == acc:
                target = accounts[(accounts.index(acc) + 1) % cfg.num_accounts]
            events.append(
                TransactionEvent(
                    transaction_id=f"hn_b_{i:06d}",
                    timestamp=ts,
                    source_system="hard_negative_sim",
                    event_type=EventType.P2P_TRANSFER,
                    account_id=acc,
                    target_account_id=target,
                    device_id=dev,
                    amount=_sample_amount(rng, 3.9, 0.75),
                    currency=currency,
                    channel=ChannelType.P2P_TRANSFER,
                    merchant_category="p2p",
                    is_fraud=False,
                    label_source=LabelSource.SYNTHETIC_GENERATOR,
                    ring_type=FraudRingType.NONE,
                    scenario_id="benign_background",
                )
            )
        else:
            mer = str(rng.choice(merchants, p=mer_probs))
            ch = channels[int(rng.integers(0, len(channels)))]
            is_refund = include_refunds and rng.random() < 0.03
            amt = _sample_amount(rng, 3.75, 0.85)
            events.append(
                TransactionEvent(
                    transaction_id=f"hn_b_{i:06d}",
                    timestamp=ts,
                    source_system="hard_negative_sim",
                    event_type=EventType.REFUND if is_refund else EventType.PURCHASE,
                    status=TransactionStatus.REVERSED if is_refund else TransactionStatus.SETTLED,
                    account_id=acc,
                    merchant_id=mer,
                    device_id=dev,
                    amount=-amt if is_refund else amt,
                    currency=currency,
                    channel=ch,
                    merchant_category="retail",
                    is_fraud=False,
                    label_source=LabelSource.SYNTHETIC_GENERATOR,
                    ring_type=FraudRingType.NONE,
                    scenario_id="benign_refund" if is_refund else "benign_background",
                )
            )

    tx_counter = 0

    # 2. Hard Negative A: Benign household/family shared devices (3-5 accounts over many hours)
    n_households = max(cfg.num_shared_device_rings, 3)
    hh_anchors = np.linspace(0.08 * cfg.duration_hours, 0.90 * cfg.duration_hours, num=n_households)
    for h_idx, anchor in enumerate(hh_anchors):
        fam_size = int(rng.integers(3, 6))
        fam_accs = [f"hn_fam_{h_idx}_{k}" for k in range(fam_size)]
        fam_dev = f"hn_dev_fam_{h_idx}"
        fam_mers = [merchants[int(rng.integers(0, min(15, cfg.num_merchants)))] for _ in range(3)]
        base_ts = start_dt + timedelta(hours=float(anchor))
        tx_ids: set[str] = set()
        ts_list: list[datetime] = []
        # Spread over 6-36 hours (slower than rapid ATO burst, genuine benign sharing)
        for step in range(fam_size * 2):
            acc = fam_accs[step % fam_size]
            mer = fam_mers[int(rng.integers(0, len(fam_mers)))]
            ch = channels[int(rng.integers(0, len(channels)))]
            ts = base_ts + timedelta(hours=float(rng.uniform(0.0, 28.0)))
            tid = f"hn_hh_{tx_counter:06d}"
            tx_counter += 1
            tx_ids.add(tid)
            ts_list.append(ts)
            events.append(
                TransactionEvent(
                    transaction_id=tid,
                    timestamp=ts,
                    source_system="hard_negative_sim",
                    event_type=EventType.PURCHASE,
                    account_id=acc,
                    merchant_id=mer,
                    device_id=fam_dev,
                    amount=_sample_amount(rng, 3.6, 0.6),
                    currency="USD",
                    channel=ch,
                    merchant_category="grocery",
                    is_fraud=False,
                    label_source=LabelSource.SYNTHETIC_GENERATOR,
                    ring_type=FraudRingType.NONE,
                    scenario_id="benign_household_shared_device",
                )
            )
        ground_truth.append(
            GroundTruthRing(
                ring_id=f"hn_household_{h_idx:03d}",
                ring_type="benign_household_shared_device",
                is_fraud=False,
                scenario_id="benign_household_shared_device",
                member_accounts=frozenset(fam_accs),
                member_devices=frozenset({fam_dev}),
                member_merchants=frozenset(fam_mers),
                transaction_ids=frozenset(tx_ids),
                first_seen=min(ts_list),
                last_seen=max(ts_list),
            )
        )

    # 3. Hard Negative B: Benign corporate/treasury settlement cycles (directed cycle, not fraud!)
    n_cycles = max(cfg.num_mule_chains, 2)
    cyc_anchors = np.linspace(0.12 * cfg.duration_hours, 0.88 * cfg.duration_hours, num=n_cycles)
    for c_idx, anchor in enumerate(cyc_anchors):
        c_accs = [f"hn_treas_{c_idx}_{k}" for k in range(3)]
        base_ts = start_dt + timedelta(hours=float(anchor))
        tx_ids = set()
        ts_list = []
        used_devs: set[str] = set()
        for pass_idx in range(2):
            cur_ts = base_ts + timedelta(hours=pass_idx * 10.0)
            for hop in range(len(c_accs)):
                src = c_accs[hop]
                dst = c_accs[(hop + 1) % len(c_accs)]
                dev = f"hn_dev_treas_{c_idx}_{hop}"
                used_devs.add(dev)
                cur_ts = cur_ts + timedelta(hours=float(rng.uniform(0.5, 2.0)))
                tid = f"hn_settle_{tx_counter:06d}"
                tx_counter += 1
                tx_ids.add(tid)
                ts_list.append(cur_ts)
                events.append(
                    TransactionEvent(
                        transaction_id=tid,
                        timestamp=cur_ts,
                        source_system="hard_negative_sim",
                        event_type=EventType.P2P_TRANSFER,
                        account_id=src,
                        target_account_id=dst,
                        device_id=dev,
                        amount=500.0,  # Symmetric fixed settlement transfer
                        currency="USD",
                        channel=ChannelType.P2P_TRANSFER,
                        merchant_category="treasury_settlement",
                        is_fraud=False,
                        label_source=LabelSource.SYNTHETIC_GENERATOR,
                        ring_type=FraudRingType.NONE,
                        scenario_id="benign_settlement_cycle",
                    )
                )
        ground_truth.append(
            GroundTruthRing(
                ring_id=f"hn_settlement_{c_idx:03d}",
                ring_type="benign_settlement_cycle",
                is_fraud=False,
                scenario_id="benign_settlement_cycle",
                member_accounts=frozenset(c_accs),
                member_devices=frozenset(used_devs),
                member_merchants=frozenset(),
                transaction_ids=frozenset(tx_ids),
                first_seen=min(ts_list),
                last_seen=max(ts_list),
            )
        )

    def _anchors(count: int) -> list[float]:
        if count <= 0:
            return []
        base = np.linspace(0.08 * cfg.duration_hours, 0.92 * cfg.duration_hours, num=count)
        jitter = rng.uniform(-0.025 * cfg.duration_hours, 0.025 * cfg.duration_hours, size=count)
        return [
            float(np.clip(a + j, 1.0, max(cfg.duration_hours - 2.0, 1.5)))
            for a, j in zip(base, jitter, strict=True)
        ]

    # 4. Channel-diversified shared-device ATO rings (NOT restricted to ecommerce!)
    for r_idx, anchor_hr in enumerate(_anchors(cfg.num_shared_device_rings)):
        ring_id = f"hn_ring_ato_{r_idx:03d}"
        ring_size = int(rng.integers(4, 7))
        ring_accs = [f"hn_ato_{r_idx}_{k}" for k in range(ring_size)]
        atk_devs = [f"hn_dev_ato_{r_idx}_0", f"hn_dev_ato_{r_idx}_1"]
        ring_mers = [merchants[int(rng.integers(0, cfg.num_merchants))] for _ in range(3)]
        base_ts = start_dt + timedelta(hours=anchor_hr)
        tx_ids = set()
        ts_list = []

        # Legitimate pre-ring anchor on own device (also mixed channels)
        for k, acc in enumerate(ring_accs):
            events.append(
                TransactionEvent(
                    transaction_id=f"hn_f_{tx_counter:06d}",
                    timestamp=base_ts - timedelta(hours=float(rng.uniform(0.5, 5.0))),
                    source_system="hard_negative_sim",
                    event_type=EventType.PURCHASE,
                    account_id=acc,
                    merchant_id=ring_mers[k % len(ring_mers)],
                    device_id=f"hn_dev_ato_own_{r_idx}_{k}",
                    amount=_sample_amount(rng, 3.7, 0.65),
                    currency="USD",
                    channel=channels[int(rng.integers(0, len(channels)))],
                    merchant_category="retail",
                    is_fraud=False,
                    label_source=LabelSource.SYNTHETIC_GENERATOR,
                    ring_type=FraudRingType.NONE,
                    scenario_id="ato_victim_warmup",
                )
            )
            tx_counter += 1

        for step in range(ring_size * 2):
            acc = ring_accs[step % ring_size]
            dev = atk_devs[step % len(atk_devs)]
            mer = ring_mers[int(rng.integers(0, len(ring_mers)))]
            ch = channels[int(rng.integers(0, len(channels)))]  # randomized across all channels!
            ts = base_ts + timedelta(minutes=float(rng.uniform(1.0, 90.0)))
            tid = f"hn_f_{tx_counter:06d}"
            tx_counter += 1
            tx_ids.add(tid)
            ts_list.append(ts)
            events.append(
                TransactionEvent(
                    transaction_id=tid,
                    timestamp=ts,
                    source_system="hard_negative_sim",
                    event_type=EventType.PURCHASE,
                    account_id=acc,
                    merchant_id=mer,
                    device_id=dev,
                    amount=_sample_amount(rng, 4.0, 0.7),
                    currency="USD",
                    channel=ch,
                    merchant_category="retail",
                    is_fraud=True,
                    label_source=LabelSource.SYNTHETIC_GENERATOR,
                    ring_id=ring_id,
                    ring_type=FraudRingType.SHARED_DEVICE_ATO,
                    scenario_id="channel_diversified_ato",
                )
            )
        ground_truth.append(
            GroundTruthRing(
                ring_id=ring_id,
                ring_type=FraudRingType.SHARED_DEVICE_ATO.value,
                is_fraud=True,
                scenario_id="channel_diversified_ato",
                member_accounts=frozenset(ring_accs),
                member_devices=frozenset(atk_devs),
                member_merchants=frozenset(ring_mers),
                transaction_ids=frozenset(tx_ids),
                first_seen=min(ts_list),
                last_seen=max(ts_list),
            )
        )

    # 5. Mule chains (including rapid layering and one missing-hop variant)
    for r_idx, anchor_hr in enumerate(_anchors(cfg.num_mule_chains)):
        ring_id = f"hn_ring_mule_{r_idx:03d}"
        chain_len = int(rng.integers(4, 7))
        mules = [f"hn_mule_{r_idx}_{k}" for k in range(chain_len)]
        ctrl_dev = f"hn_dev_mule_ctrl_{r_idx}"
        base_ts = start_dt + timedelta(hours=anchor_hr)
        is_low_and_slow = r_idx % 2 == 1
        tx_ids = set()
        ts_list = []
        used_devs = set()

        for pass_idx in range(2):
            pass_amt = _sample_amount(rng, 4.15, 0.55)
            cur_ts = base_ts + timedelta(
                minutes=(pass_idx * 180.0 if is_low_and_slow else pass_idx * 35.0)
            )
            for hop in range(chain_len):
                src = mules[hop]
                dst = mules[(hop + 1) % chain_len]
                # Occasionally drop device_id to test missing-device robustness
                dev = (
                    None
                    if (hop == chain_len - 1 and r_idx % 3 == 0)
                    else (ctrl_dev if hop % 2 == 0 else f"hn_dev_mule_{r_idx}_{hop}")
                )
                if dev is not None:
                    used_devs.add(dev)
                step_min = (
                    float(rng.uniform(25.0, 75.0))
                    if is_low_and_slow
                    else float(rng.uniform(2.0, 10.0))
                )
                cur_ts = cur_ts + timedelta(minutes=step_min)
                tid = f"hn_f_{tx_counter:06d}"
                tx_counter += 1
                tx_ids.add(tid)
                ts_list.append(cur_ts)
                events.append(
                    TransactionEvent(
                        transaction_id=tid,
                        timestamp=cur_ts,
                        source_system="hard_negative_sim",
                        event_type=EventType.P2P_TRANSFER,
                        account_id=src,
                        target_account_id=dst,
                        device_id=dev,
                        amount=round(max(pass_amt * (0.93**hop), 10.0), 2),
                        currency="USD",
                        channel=ChannelType.P2P_TRANSFER,
                        merchant_category="p2p",
                        is_fraud=True,
                        label_source=LabelSource.SYNTHETIC_GENERATOR,
                        ring_id=ring_id,
                        ring_type=FraudRingType.MULE_CHAIN,
                        scenario_id="low_slow_mule" if is_low_and_slow else "rapid_mule_chain",
                    )
                )
        ground_truth.append(
            GroundTruthRing(
                ring_id=ring_id,
                ring_type=FraudRingType.MULE_CHAIN.value,
                is_fraud=True,
                scenario_id="low_slow_mule" if is_low_and_slow else "rapid_mule_chain",
                member_accounts=frozenset(mules),
                member_devices=frozenset(used_devs),
                member_merchants=frozenset(),
                transaction_ids=frozenset(tx_ids),
                first_seen=min(ts_list),
                last_seen=max(ts_list),
            )
        )

    # 6. Channel-diversified merchant collusion rings (NOT restricted to mobile_app!)
    for r_idx, anchor_hr in enumerate(_anchors(cfg.num_merchant_collusion_rings)):
        ring_id = f"hn_ring_mcol_{r_idx:03d}"
        ring_accs = [f"hn_mcol_{r_idx}_{k}" for k in range(5)]
        shell_mers = [f"hn_shell_mer_{r_idx}_0", f"hn_shell_mer_{r_idx}_1"]
        shared_devs = [f"hn_dev_mcol_{r_idx}_0", f"hn_dev_mcol_{r_idx}_1"]
        base_ts = start_dt + timedelta(hours=anchor_hr)
        tx_ids = set()
        ts_list = []

        for step in range(14):
            acc = ring_accs[step % len(ring_accs)]
            mer = shell_mers[step % len(shell_mers)]
            dev = shared_devs[step % len(shared_devs)]
            ch = channels[int(rng.integers(0, len(channels)))]  # diversified channels
            ts = base_ts + timedelta(minutes=float(rng.uniform(1.0, 120.0)))
            tid = f"hn_f_{tx_counter:06d}"
            tx_counter += 1
            tx_ids.add(tid)
            ts_list.append(ts)
            events.append(
                TransactionEvent(
                    transaction_id=tid,
                    timestamp=ts,
                    source_system="hard_negative_sim",
                    event_type=EventType.PURCHASE,
                    account_id=acc,
                    merchant_id=mer,
                    device_id=dev,
                    amount=_sample_amount(rng, 4.0, 0.6),
                    currency="USD",
                    channel=ch,
                    merchant_category="retail",
                    is_fraud=True,
                    label_source=LabelSource.SYNTHETIC_GENERATOR,
                    ring_id=ring_id,
                    ring_type=FraudRingType.MERCHANT_COLLUSION,
                    scenario_id="channel_diversified_merchant_collusion",
                )
            )
        ground_truth.append(
            GroundTruthRing(
                ring_id=ring_id,
                ring_type=FraudRingType.MERCHANT_COLLUSION.value,
                is_fraud=True,
                scenario_id="channel_diversified_merchant_collusion",
                member_accounts=frozenset(ring_accs),
                member_devices=frozenset(shared_devs),
                member_merchants=frozenset(shell_mers),
                transaction_ids=frozenset(tx_ids),
                first_seen=min(ts_list),
                last_seen=max(ts_list),
            )
        )

    df = dataframe_from_events(events)
    return df, ground_truth


def ground_truth_rings_from_df(df: pd.DataFrame) -> list[GroundTruthRing]:
    """Extract evaluation-only ``GroundTruthRing`` objects from labelled DataFrame rows."""
    if df.empty or "ring_id" not in df.columns:
        return []
    rings: list[GroundTruthRing] = []
    for rid, grp in df.dropna(subset=["ring_id"]).groupby("ring_id"):
        accs = set(grp["account_id"].dropna().astype(str))
        if "target_account_id" in grp.columns:
            accs |= set(grp["target_account_id"].dropna().astype(str))
        devs = set(grp["device_id"].dropna().astype(str)) if "device_id" in grp.columns else set()
        mers = (
            set(grp["merchant_id"].dropna().astype(str)) if "merchant_id" in grp.columns else set()
        )
        rtype = str(grp["ring_type"].iloc[0]) if "ring_type" in grp.columns else "unknown"
        is_fraud = bool(grp["is_fraud"].fillna(False).any())
        scenario = (
            str(grp["scenario_id"].iloc[0])
            if "scenario_id" in grp.columns and pd.notna(grp["scenario_id"].iloc[0])
            else rtype
        )
        rings.append(
            GroundTruthRing(
                ring_id=str(rid),
                ring_type=rtype,
                is_fraud=is_fraud,
                scenario_id=scenario,
                member_accounts=frozenset(accs),
                member_devices=frozenset(devs),
                member_merchants=frozenset(mers),
                transaction_ids=frozenset(grp["transaction_id"].astype(str)),
                first_seen=grp["timestamp"].min().to_pydatetime(),
                last_seen=grp["timestamp"].max().to_pydatetime(),
            )
        )
    return rings


def summarize_scenarios(df: pd.DataFrame) -> dict[str, Any]:
    """Return scenario-level counts for evaluation reporting."""
    if df.empty or "scenario_id" not in df.columns:
        return {}
    return {
        str(k): int(v)
        for k, v in df["scenario_id"].fillna("unspecified").value_counts().to_dict().items()
    }

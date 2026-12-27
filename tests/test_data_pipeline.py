"""Tests for synthetic fraud ring generator, temporal splitting, and CSV adapter."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from graphguard.config import DataPipelineConfig
from graphguard.data.csv_adapter import load_transactions_from_csv
from graphguard.data.generator import (
    events_from_dataframe,
    generate_synthetic_transactions,
    summarize_dataset,
)
from graphguard.data.splitter import temporal_split
from graphguard.schemas import FraudRingType


def test_generator_is_deterministic_and_valid() -> None:
    cfg = DataPipelineConfig(
        seed=123,
        num_accounts=100,
        num_merchants=20,
        num_devices=80,
        num_benign_transactions=400,
        num_shared_device_rings=2,
        num_mule_chains=2,
        num_merchant_collusion_rings=2,
    )
    df1 = generate_synthetic_transactions(cfg)
    df2 = generate_synthetic_transactions(cfg)
    pd.testing.assert_frame_equal(df1, df2)

    events = events_from_dataframe(df1)
    assert len(events) == len(df1)
    assert df1["timestamp"].is_monotonic_increasing

    summary = summarize_dataset(df1)
    assert summary["fraud_count"] > 0
    for ring_type in (
        FraudRingType.SHARED_DEVICE_ATO.value,
        FraudRingType.MULE_CHAIN.value,
        FraudRingType.MERCHANT_COLLUSION.value,
    ):
        assert ring_type in summary["ring_types"]


def test_fraud_amounts_overlap_benign_distribution() -> None:
    cfg = DataPipelineConfig(
        seed=42,
        num_accounts=200,
        num_merchants=30,
        num_devices=150,
        num_benign_transactions=1200,
        num_shared_device_rings=3,
        num_mule_chains=3,
        num_merchant_collusion_rings=3,
    )
    df = generate_synthetic_transactions(cfg)
    benign_q25, benign_q75 = df.loc[~df["is_fraud"], "amount"].quantile([0.25, 0.75])
    fraud_median = df.loc[df["is_fraud"], "amount"].median()
    # Fraud median should sit comfortably inside benign range, not be a trivial outlier
    assert benign_q25 * 0.5 <= fraud_median <= benign_q75 * 2.0


def test_temporal_split_prevents_leakage_and_preserves_rings_across_splits() -> None:
    cfg = DataPipelineConfig(
        seed=42,
        num_accounts=200,
        num_merchants=30,
        num_devices=150,
        num_benign_transactions=1000,
        num_shared_device_rings=4,
        num_mule_chains=4,
        num_merchant_collusion_rings=4,
    )
    df = generate_synthetic_transactions(cfg)
    split = temporal_split(df, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2)

    assert len(split.train) + len(split.val) + len(split.test) == len(df)
    assert split.train["timestamp"].max() < split.val["timestamp"].min()
    assert split.val["timestamp"].max() < split.test["timestamp"].min()
    # Rings spread across timeline ensure fraud exists in every split
    assert split.train["is_fraud"].sum() > 0
    assert split.val["is_fraud"].sum() > 0
    assert split.test["is_fraud"].sum() > 0


def test_csv_adapter_rejects_fabricated_ids_and_ingests_valid(tmp_path: Path) -> None:
    kaggle_csv = tmp_path / "kaggle_like.csv"
    kaggle_csv.write_text(
        "Time,Amount,Class\n10.0,45.5,0\n120.0,180.0,1\n",
        encoding="utf-8",
    )
    # Graph adapter must refuse to fabricate synthetic account/device IDs
    with pytest.raises(ValueError, match="account_id"):
        load_transactions_from_csv(kaggle_csv)

    # Proper tabular-only ingestion explicitly sets graph_capable=False
    from graphguard.data.csv_adapter import load_tabular_csv_with_report

    df_tab, report = load_tabular_csv_with_report(kaggle_csv)
    assert len(df_tab) == 2
    assert report.capabilities["graph_capable"] is False
    assert report.capabilities["tabular_capable"] is True

    # Valid canonical graph CSV preserves missing device_id as None and unknown channel
    valid_csv = tmp_path / "valid.csv"
    valid_csv.write_text(
        "transaction_id,timestamp,account_id,merchant_id,amount,channel,is_fraud\n"
        "t1,2026-01-01T00:00:00Z,a1,m1,45.5,weird_channel,0\n"
        "t2,2026-01-01T00:02:00Z,a2,m1,180.0,ecommerce,\n",
        encoding="utf-8",
    )
    events = load_transactions_from_csv(valid_csv)
    assert len(events) == 2
    assert events[0].device_id is None
    assert events[0].channel.value == "unknown"
    assert events[0].is_fraud is False
    assert events[1].is_fraud is None

    with pytest.raises(FileNotFoundError):
        load_transactions_from_csv(tmp_path / "missing.csv")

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


def test_csv_adapter_kaggle_and_missing_file(tmp_path: Path) -> None:
    csv_file = tmp_path / "kaggle_like.csv"
    csv_file.write_text(
        "Time,Amount,Class\n10.0,45.5,0\n120.0,180.0,1\n",
        encoding="utf-8",
    )
    events = load_transactions_from_csv(csv_file)
    assert len(events) == 2
    assert events[0].is_fraud is False
    assert events[1].is_fraud is True
    assert events[1].amount == 180.0

    with pytest.raises(FileNotFoundError):
        load_transactions_from_csv(tmp_path / "missing.csv")

"""Chronological data splitting to prevent temporal graph leakage."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TemporalSplit:
    """Leakage-free chronological train, validation, and test splits."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def temporal_split(
    df: pd.DataFrame,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
) -> TemporalSplit:
    """Split a transaction DataFrame strictly by chronological order."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    if len(df) < 10:
        raise ValueError("Dataset must contain at least 10 rows to split")

    ordered = df.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(
        drop=True
    )
    n = len(ordered)
    train_end = max(1, int(n * train_ratio))
    val_end = max(train_end + 1, int(n * (train_ratio + val_ratio)))
    if val_end >= n:
        val_end = n - 1

    # Advance boundaries if timestamps are identical across the cut so no single
    # instant straddles two splits.
    while (
        train_end < val_end
        and ordered.loc[train_end - 1, "timestamp"] == ordered.loc[train_end, "timestamp"]
    ):
        train_end += 1
    while (
        val_end < n and ordered.loc[val_end - 1, "timestamp"] == ordered.loc[val_end, "timestamp"]
    ):
        val_end += 1

    train_df = ordered.iloc[:train_end].reset_index(drop=True)
    val_df = ordered.iloc[train_end:val_end].reset_index(drop=True)
    test_df = ordered.iloc[val_end:].reset_index(drop=True)

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Temporal split produced an empty partition")

    return TemporalSplit(train=train_df, val=val_df, test=test_df)

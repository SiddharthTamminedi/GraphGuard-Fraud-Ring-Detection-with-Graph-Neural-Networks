"""Chronological, ring-disjoint, entity-disjoint, and rolling-origin splitters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TemporalSplit:
    """Leakage-free train, validation, and test partitions."""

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


def ring_disjoint_split(
    df: pd.DataFrame,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> TemporalSplit:
    """Split rows so no labelled ``ring_id`` appears in more than one partition.

    Benign rows (``ring_id`` is null) are assigned chronologically; each ring is
    assigned wholly to the partition matching its earliest timestamp (rebalanced
    by target ratio when needed).
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    if len(df) < 10:
        raise ValueError("Dataset must contain at least 10 rows to split")

    ordered = df.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(
        drop=True
    )
    if "ring_id" not in ordered.columns or ordered["ring_id"].dropna().empty:
        return temporal_split(ordered, train_ratio, val_ratio, test_ratio)

    t_train = ordered["timestamp"].iloc[int(len(ordered) * train_ratio)]
    t_val = ordered["timestamp"].iloc[
        min(int(len(ordered) * (train_ratio + val_ratio)), len(ordered) - 1)
    ]

    ring_first_ts = ordered.dropna(subset=["ring_id"]).groupby("ring_id")["timestamp"].min()
    ring_ids_sorted = ring_first_ts.sort_values().index.tolist()
    ring_assignment: dict[str, str] = {}

    if len(ring_ids_sorted) >= 3:
        rng = np.random.default_rng(seed)
        _ = rng  # deterministic chronological ring grouping
        n_rings = len(ring_ids_sorted)
        r_train = max(1, int(round(n_rings * train_ratio)))
        r_val = max(1, int(round(n_rings * val_ratio)))
        if r_train + r_val >= n_rings:
            r_val = max(1, n_rings - r_train - 1)
            if r_train + r_val >= n_rings:
                r_train = max(1, n_rings - 2)
                r_val = 1
        for i, rid in enumerate(ring_ids_sorted):
            if i < r_train:
                ring_assignment[str(rid)] = "train"
            elif i < r_train + r_val:
                ring_assignment[str(rid)] = "val"
            else:
                ring_assignment[str(rid)] = "test"
    else:
        for rid, ts in ring_first_ts.items():
            if ts < t_train:
                ring_assignment[str(rid)] = "train"
            elif ts < t_val:
                ring_assignment[str(rid)] = "val"
            else:
                ring_assignment[str(rid)] = "test"

    labels: list[str] = []
    for rid, ts in zip(ordered["ring_id"], ordered["timestamp"], strict=True):
        if pd.notna(rid):
            labels.append(ring_assignment[str(rid)])
        elif ts < t_train:
            labels.append("train")
        elif ts < t_val:
            labels.append("val")
        else:
            labels.append("test")

    part_series = pd.Series(labels, index=ordered.index)
    train_df = ordered.loc[part_series == "train"].reset_index(drop=True)
    val_df = ordered.loc[part_series == "val"].reset_index(drop=True)
    test_df = ordered.loc[part_series == "test"].reset_index(drop=True)

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Ring-disjoint split produced an empty partition")

    return TemporalSplit(train=train_df, val=val_df, test=test_df)


def entity_disjoint_split(
    df: pd.DataFrame,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> TemporalSplit:
    """Cold-start split assigning primary ``account_id``s to disjoint partitions.

    Any P2P transfer whose ``target_account_id`` belongs to a different partition
    is excluded so no account leaks across splits.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    accounts = sorted(df["account_id"].dropna().astype(str).unique().tolist())
    if len(accounts) < 3:
        raise ValueError("At least 3 unique accounts required for entity-disjoint split")

    rng = np.random.default_rng(seed)
    shuffled = list(accounts)
    rng.shuffle(shuffled)

    n = len(shuffled)
    tr_end = max(1, int(n * train_ratio))
    va_end = max(tr_end + 1, int(n * (train_ratio + val_ratio)))
    if va_end >= n:
        va_end = n - 1

    train_accs = set(shuffled[:tr_end])
    val_accs = set(shuffled[tr_end:va_end])
    test_accs = set(shuffled[va_end:])

    def _filter_partition(acc_set: set[str]) -> pd.DataFrame:
        src_ok = df["account_id"].astype(str).isin(acc_set)
        if "target_account_id" in df.columns:
            tgt = df["target_account_id"]
            tgt_ok = tgt.isna() | tgt.astype(str).isin(acc_set)
            mask = src_ok & tgt_ok
        else:
            mask = src_ok
        return (
            df.loc[mask]
            .sort_values(["timestamp", "transaction_id"], kind="mergesort")
            .reset_index(drop=True)
        )

    train_df = _filter_partition(train_accs)
    val_df = _filter_partition(val_accs)
    test_df = _filter_partition(test_accs)
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Entity-disjoint split produced an empty partition")
    return TemporalSplit(train=train_df, val=val_df, test=test_df)


def rolling_origin_splits(
    df: pd.DataFrame,
    n_folds: int = 3,
    min_train_ratio: float = 0.4,
    val_fraction: float = 0.1,
) -> list[TemporalSplit]:
    """Generate expanding-window chronological splits for temporal drift evaluation."""
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")
    ordered = df.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(
        drop=True
    )
    n = len(ordered)
    if n < 20:
        raise ValueError("Dataset must contain at least 20 rows for rolling-origin evaluation")

    remaining = 1.0 - min_train_ratio
    step = remaining / (n_folds + 1)
    splits: list[TemporalSplit] = []
    for fold in range(n_folds):
        train_frac = min_train_ratio + fold * step
        val_frac = max(min(val_fraction, step), 0.05)
        test_end_frac = min(train_frac + val_frac + step, 1.0)
        tr_end = max(1, int(n * train_frac))
        va_end = max(tr_end + 1, int(n * (train_frac + val_frac)))
        te_end = max(va_end + 1, int(n * test_end_frac))
        if te_end > n:
            te_end = n
        train_df = ordered.iloc[:tr_end].reset_index(drop=True)
        val_df = ordered.iloc[tr_end:va_end].reset_index(drop=True)
        test_df = ordered.iloc[va_end:te_end].reset_index(drop=True)
        if not train_df.empty and not val_df.empty and not test_df.empty:
            splits.append(TemporalSplit(train=train_df, val=val_df, test=test_df))
    if not splits:
        raise ValueError("Unable to construct non-empty rolling-origin splits")
    return splits

"""Evaluation metrics and per-ring-type fraud detection breakdowns."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = tpr[fpr <= max_fpr]
    return float(valid.max()) if len(valid) > 0 else 0.0


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute binary fraud detection metrics including PR-AUC and Recall@FPR."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    has_both_classes = len(np.unique(y_true)) > 1
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both_classes else 0.0
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both_classes else 0.0

    return {
        "roc_auc": round(roc_auc, 5),
        "pr_auc": round(pr_auc, 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "recall_at_1pct_fpr": round(_recall_at_fpr(y_true, y_prob, 0.01), 5),
        "recall_at_5pct_fpr": round(_recall_at_fpr(y_true, y_prob, 0.05), 5),
        "threshold": float(threshold),
    }


def evaluate_by_ring_type(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ring_types: list[str],
    threshold: float = 0.5,
) -> dict[str, dict[str, Any]]:
    """Measure detection recall separately for each collusive fraud ring type."""
    ring_arr = np.asarray(ring_types)
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = (np.asarray(y_prob) >= threshold).astype(np.int64)

    breakdown: dict[str, dict[str, Any]] = {}
    for rtype in sorted(set(ring_types)):
        if rtype == "none":
            mask = ring_arr == rtype
            fp = int((y_pred[mask] == 1).sum())
            breakdown[rtype] = {
                "count": int(mask.sum()),
                "false_positives": fp,
                "false_positive_rate": round(fp / max(int(mask.sum()), 1), 5),
            }
        else:
            mask = (ring_arr == rtype) & (y_true == 1)
            total = int(mask.sum())
            detected = int((y_pred[mask] == 1).sum())
            breakdown[rtype] = {
                "count": total,
                "detected": detected,
                "recall": round(detected / max(total, 1), 5),
            }
    return breakdown

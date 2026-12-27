"""Evaluation metrics, calibration, operational threshold selection, and ring bootstrap CIs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _safe_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def _recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = tpr[fpr <= max_fpr]
    return float(valid.max()) if len(valid) > 0 else 0.0


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(y_t) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_p >= lo) & (y_p <= hi) if i == n_bins - 1 else (y_p >= lo) & (y_p < hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(y_t[mask].mean()) - float(y_p[mask].mean()))
    return round(ece, 5)


def compute_calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Return Brier score and Expected Calibration Error."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(y_t) == 0:
        return {"brier_score": 0.0, "ece": 0.0}
    return {
        "brier_score": round(float(brier_score_loss(y_t, y_p)), 5),
        "ece": compute_ece(y_t, y_p),
    }


def precision_recall_at_k(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    k: int,
) -> dict[str, float]:
    """Compute Precision@K and Recall@K for fixed analyst review capacity."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    if len(y_t) == 0 or k <= 0:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "k": 0}
    k_eff = min(k, len(y_t))
    top_idx = np.argsort(y_p)[::-1][:k_eff]
    tp = int(y_t[top_idx].sum())
    total_pos = int(y_t.sum())
    return {
        "precision_at_k": round(tp / k_eff, 5),
        "recall_at_k": round(tp / max(total_pos, 1), 5),
        "k": int(k_eff),
    }


def select_threshold_for_alert_budget(
    y_prob_val: np.ndarray,
    alerts_per_1k: float = 20.0,
) -> float:
    """Choose a frozen decision threshold matching a validation alert-review budget."""
    probs = np.asarray(y_prob_val, dtype=np.float64)
    if len(probs) == 0:
        return 0.5
    budget = max(int(round(len(probs) * alerts_per_1k / 1000.0)), 1)
    if budget >= len(probs):
        return float(np.min(probs))
    sorted_desc = np.sort(probs)[::-1]
    return float(sorted_desc[budget - 1])


@dataclass
class ProbabilityCalibrator:
    """JSON-serializable Platt or isotonic probability calibrator (no pickle required)."""

    method: str  # "none", "platt", "isotonic"
    status: str
    coef: float = 1.0
    intercept: float = 0.0
    x_thresholds: list[float] | None = None
    y_thresholds: list[float] | None = None

    def transform(self, probs: np.ndarray) -> np.ndarray:
        arr = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
        if self.method == "platt":
            logits = self.coef * _safe_logit(arr) + self.intercept
            logits = np.clip(logits, -30.0, 30.0)
            return 1.0 / (1.0 + np.exp(-logits))
        if self.method == "isotonic" and self.x_thresholds and self.y_thresholds:
            return np.clip(
                np.interp(arr, np.asarray(self.x_thresholds), np.asarray(self.y_thresholds)),
                0.0,
                1.0,
            )
        return arr

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "status": self.status,
            "coef": self.coef,
            "intercept": self.intercept,
            "x_thresholds": self.x_thresholds,
            "y_thresholds": self.y_thresholds,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ProbabilityCalibrator:
        return cls(
            method=str(payload.get("method", "none")),
            status=str(payload.get("status", "uncalibrated")),
            coef=float(payload.get("coef", 1.0)),
            intercept=float(payload.get("intercept", 0.0)),
            x_thresholds=payload.get("x_thresholds"),
            y_thresholds=payload.get("y_thresholds"),
        )


def fit_calibrator(
    val_probs: np.ndarray,
    val_y: np.ndarray,
    method: str = "platt",
) -> ProbabilityCalibrator:
    """Fit probability calibration strictly on validation predictions."""
    y_t = np.asarray(val_y, dtype=np.int64)
    y_p = np.asarray(val_probs, dtype=np.float64)
    if method == "none":
        return ProbabilityCalibrator(method="none", status="uncalibrated")
    n_pos = int((y_t == 1).sum())
    n_neg = int((y_t == 0).sum())
    if n_pos < 5 or n_neg < 5:
        return ProbabilityCalibrator(
            method="none",
            status="uncalibrated_insufficient_val_samples",
        )
    if method == "platt":
        lr = LogisticRegression(C=1.0, solver="lbfgs")
        lr.fit(_safe_logit(y_p).reshape(-1, 1), y_t)
        return ProbabilityCalibrator(
            method="platt",
            status="calibrated_platt",
            coef=float(lr.coef_[0, 0]),
            intercept=float(lr.intercept_[0]),
        )
    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(y_p, y_t)
        return ProbabilityCalibrator(
            method="isotonic",
            status="calibrated_isotonic",
            x_thresholds=[float(v) for v in iso.X_thresholds_],
            y_thresholds=[float(v) for v in iso.y_thresholds_],
        )
    raise ValueError(f"Unsupported calibration method: {method}")


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute binary fraud metrics including PR-AUC, Recall@FPR, alert rate, and calibration."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    has_both_classes = len(np.unique(y_true)) > 1
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both_classes else 0.0
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both_classes else 0.0
    cal = compute_calibration_metrics(y_true, y_prob)
    alerts_per_1k = float(y_pred.sum()) * 1000.0 / max(len(y_true), 1)
    k_budget = max(int(round(len(y_true) * 0.02)), 1)
    pk = precision_recall_at_k(y_true, y_prob, k=k_budget)

    return {
        "roc_auc": round(roc_auc, 5),
        "pr_auc": round(pr_auc, 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "recall_at_1pct_fpr": round(_recall_at_fpr(y_true, y_prob, 0.01), 5),
        "recall_at_5pct_fpr": round(_recall_at_fpr(y_true, y_prob, 0.05), 5),
        "precision_at_2pct_budget": pk["precision_at_k"],
        "recall_at_2pct_budget": pk["recall_at_k"],
        "alerts_per_1k": round(alerts_per_1k, 2),
        "brier_score": cal["brier_score"],
        "ece": cal["ece"],
        "threshold": round(float(threshold), 6),
    }


def ring_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ring_ids: list[str | None],
    metric_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
    *,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Cluster-bootstrap confidence interval grouping transactions by ``ring_id``."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    fn = metric_fn or (
        lambda yt, yp: float(average_precision_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.0
    )

    pos_groups: dict[str, list[int]] = {}
    neg_indices: list[int] = []
    for i, (label, rid) in enumerate(zip(y_t, ring_ids, strict=True)):
        if rid is not None:
            pos_groups.setdefault(rid, []).append(i)
        elif label == 1:
            pos_groups.setdefault(f"singleton_pos_{i}", []).append(i)
        else:
            neg_indices.append(i)

    group_keys = list(pos_groups.keys())
    if not group_keys or not neg_indices:
        point = fn(y_t, y_p)
        return {"point": round(point, 5), "low": round(point, 5), "high": round(point, 5)}

    rng = np.random.default_rng(seed)
    neg_arr = np.asarray(neg_indices, dtype=np.int64)
    samples: list[float] = []
    for _ in range(n_boot):
        chosen_groups = rng.choice(group_keys, size=len(group_keys), replace=True)
        chosen_pos = np.concatenate([pos_groups[k] for k in chosen_groups])
        chosen_neg = rng.choice(neg_arr, size=len(neg_arr), replace=True)
        idx = np.concatenate([chosen_pos, chosen_neg])
        samples.append(float(fn(y_t[idx], y_p[idx])))

    lo = float(np.quantile(samples, alpha / 2.0))
    hi = float(np.quantile(samples, 1.0 - alpha / 2.0))
    return {
        "point": round(float(fn(y_t, y_p)), 5),
        "low": round(lo, 5),
        "high": round(hi, 5),
        "n_groups": len(group_keys),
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

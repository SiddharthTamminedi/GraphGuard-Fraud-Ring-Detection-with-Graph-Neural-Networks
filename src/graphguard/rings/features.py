"""Group-level feature engineering for candidate fraud rings."""

from __future__ import annotations

import numpy as np

from graphguard.schemas import RingCandidate

RING_FEATURE_NAMES: tuple[str, ...] = (
    "num_accounts",
    "num_devices",
    "num_merchants",
    "num_tx",
    "duration_minutes",
    "tx_per_hour",
    "directed_cycle_len",
    "amount_flow_ratio",
    "amount_cv",
    "shared_device_ratio",
    "is_shared_device_motif",
    "is_mule_cycle_motif",
    "is_merchant_collusion_motif",
    "mean_member_tx_score",
    "max_member_tx_score",
    "counter_evidence_count",
)


def extract_ring_features(
    candidate: RingCandidate,
    tx_scores: dict[str, float] | None = None,
) -> np.ndarray:
    """Compute a fixed-width group-level feature vector for a ``RingCandidate``."""
    mf = candidate.motif_features
    n_acc = float(len(candidate.member_accounts))
    n_dev = float(len(candidate.member_devices))
    n_mer = float(len(candidate.member_merchants))
    n_tx = float(len(candidate.transaction_ids))
    duration_min = max((candidate.last_seen - candidate.first_seen).total_seconds() / 60.0, 0.0)
    tx_per_hr = n_tx / max(duration_min / 60.0, 1.0 / 6.0)

    if tx_scores:
        vals = [tx_scores[tid] for tid in candidate.transaction_ids if tid in tx_scores]
        mean_sc = float(np.mean(vals)) if vals else 0.0
        max_sc = float(np.max(vals)) if vals else 0.0
    else:
        mean_sc = float(mf.get("mean_member_tx_score", 0.0))
        max_sc = float(mf.get("max_member_tx_score", 0.0))

    hyp = candidate.ring_type_hypothesis
    return np.array(
        [
            n_acc,
            n_dev,
            n_mer,
            n_tx,
            duration_min,
            tx_per_hr,
            float(mf.get("directed_cycle_len", 0.0)),
            float(mf.get("amount_flow_ratio", 0.0)),
            float(mf.get("amount_cv", 0.0)),
            float(mf.get("shared_device_ratio", 0.0)),
            1.0 if hyp == "shared_device_ato" else 0.0,
            1.0 if hyp == "mule_chain" else 0.0,
            1.0 if hyp == "merchant_collusion" else 0.0,
            mean_sc,
            max_sc,
            float(len(candidate.counter_evidence)),
        ],
        dtype=np.float32,
    )

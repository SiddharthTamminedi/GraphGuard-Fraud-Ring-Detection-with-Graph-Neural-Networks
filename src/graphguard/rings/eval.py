"""Ring-level evaluation metrics distinct from transaction classification."""

from __future__ import annotations

from typing import Any

import numpy as np

from graphguard.data.scenarios import GroundTruthRing
from graphguard.schemas import RingCandidate


def _jaccard(a: set[str] | frozenset[str], b: set[str] | frozenset[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def match_candidate_labels(
    candidates: list[RingCandidate],
    ground_truth: list[GroundTruthRing],
    *,
    min_account_jaccard: float = 0.4,
    min_tx_overlap: float = 0.25,
) -> tuple[list[int], list[str | None]]:
    """Assign binary fraud labels (1=matches fraud ring, 0=benign/hard-neg) to candidates."""
    fraud_rings = [r for r in ground_truth if r.is_fraud]
    labels: list[int] = []
    matched_ids: list[str | None] = []
    for cand in candidates:
        c_accs = set(cand.member_accounts)
        c_txs = set(cand.transaction_ids)
        best_rid: str | None = None
        best_score = 0.0
        for gt in fraud_rings:
            acc_j = _jaccard(c_accs, gt.member_accounts)
            tx_cov = len(c_txs & gt.transaction_ids) / max(len(gt.transaction_ids), 1)
            if acc_j >= min_account_jaccard or tx_cov >= min_tx_overlap:
                sc = max(acc_j, tx_cov)
                if sc > best_score:
                    best_score = sc
                    best_rid = gt.ring_id
        labels.append(1 if best_rid is not None else 0)
        matched_ids.append(best_rid)
    return labels, matched_ids


def evaluate_ring_candidates(
    candidates: list[RingCandidate],
    ground_truth: list[GroundTruthRing],
    *,
    score_threshold: float = 0.4,
    min_account_jaccard: float = 0.4,
    min_tx_overlap: float = 0.25,
) -> dict[str, Any]:
    """Compute ring recall, precision, purity, member P/R, detection delay, and duplicates."""
    raised = [c for c in candidates if c.risk_score >= score_threshold]
    fraud_rings = [r for r in ground_truth if r.is_fraud]
    hard_neg_rings = [r for r in ground_truth if not r.is_fraud]

    matched_fraud_rings: dict[str, list[RingCandidate]] = {}
    false_cands = 0
    hard_neg_false_cands = 0
    member_precisions: list[float] = []
    member_recalls: list[float] = []
    tx_coverages: list[float] = []
    ttfd_minutes: list[float] = []

    for cand in raised:
        c_accs = set(cand.member_accounts)
        c_txs = set(cand.transaction_ids)
        best_gt: GroundTruthRing | None = None
        best_score = 0.0
        for gt in fraud_rings:
            acc_j = _jaccard(c_accs, gt.member_accounts)
            tx_cov = len(c_txs & gt.transaction_ids) / max(len(gt.transaction_ids), 1)
            if acc_j >= min_account_jaccard or tx_cov >= min_tx_overlap:
                sc = max(acc_j, tx_cov)
                if sc > best_score:
                    best_score = sc
                    best_gt = gt

        if best_gt is not None:
            matched_fraud_rings.setdefault(best_gt.ring_id, []).append(cand)
            acc_inter = len(c_accs & best_gt.member_accounts)
            member_precisions.append(acc_inter / max(len(c_accs), 1))
            member_recalls.append(acc_inter / max(len(best_gt.member_accounts), 1))
            tx_coverages.append(
                len(c_txs & best_gt.transaction_ids) / max(len(best_gt.transaction_ids), 1)
            )
        else:
            false_cands += 1
            for hn in hard_neg_rings:
                if (
                    _jaccard(c_accs, hn.member_accounts) >= 0.4
                    or len(c_txs & hn.transaction_ids) >= 2
                ):
                    hard_neg_false_cands += 1
                    break

    for gt in fraud_rings:
        hits = matched_fraud_rings.get(gt.ring_id, [])
        if hits:
            earliest = min(h.discovery_time for h in hits)
            ttfd_minutes.append(max((earliest - gt.first_seen).total_seconds() / 60.0, 0.0))

    n_rings = len(fraud_rings)
    n_raised = len(raised)
    n_true_cands = n_raised - false_cands
    duplicates = sum(max(len(hits) - 1, 0) for hits in matched_fraud_rings.values())

    return {
        "ground_truth_fraud_rings": n_rings,
        "ground_truth_hard_negatives": len(hard_neg_rings),
        "candidates_generated": len(candidates),
        "candidates_raised": n_raised,
        "score_threshold": score_threshold,
        "ring_recall": round(len(matched_fraud_rings) / max(n_rings, 1), 5),
        "ring_precision": round(n_true_cands / max(n_raised, 1), 5),
        "candidate_purity": round(n_true_cands / max(n_raised, 1), 5),
        "member_entity_precision_mean": round(float(np.mean(member_precisions)), 5)
        if member_precisions
        else 0.0,
        "member_entity_recall_mean": round(float(np.mean(member_recalls)), 5)
        if member_recalls
        else 0.0,
        "tx_coverage_mean": round(float(np.mean(tx_coverages)), 5) if tx_coverages else 0.0,
        "time_to_first_detection_minutes_mean": round(float(np.mean(ttfd_minutes)), 2)
        if ttfd_minutes
        else None,
        "time_to_first_detection_minutes_median": round(float(np.median(ttfd_minutes)), 2)
        if ttfd_minutes
        else None,
        "duplicate_overlap_rate": round(duplicates / max(n_true_cands, 1), 5),
        "false_candidate_groups": false_cands,
        "false_candidates_on_hard_negatives": hard_neg_false_cands,
    }

"""Stage 2 supervised ring-candidate ranker with transparent heuristic fallback."""

from __future__ import annotations

import numpy as np
import xgboost as xgb

from graphguard.models.eval import ProbabilityCalibrator, fit_calibrator
from graphguard.rings.features import extract_ring_features
from graphguard.schemas import RingCandidate


def _heuristic_ring_score(
    candidate: RingCandidate, tx_scores: dict[str, float] | None = None
) -> float:
    """Interpretable fallback score used when too few labelled rings exist for supervised fit."""
    feat = extract_ring_features(candidate, tx_scores=tx_scores)
    n_acc, _, _, _n_tx, duration_min, tx_per_hr, cycle_len, flow_ratio, amt_cv, shared_ratio = (
        float(feat[0]),
        float(feat[1]),
        float(feat[2]),
        float(feat[3]),
        float(feat[4]),
        float(feat[5]),
        float(feat[6]),
        float(feat[7]),
        float(feat[8]),
        float(feat[9]),
    )
    is_shared = float(feat[10])
    is_mule = float(feat[11])
    is_mcol = float(feat[12])
    mean_tx = float(feat[13])
    n_counter = float(feat[15])

    score = 0.0
    if is_mcol > 0.5:
        score += 0.45 + 0.25 * min(shared_ratio, 1.0)
    elif is_mule > 0.5:
        score += 0.40 + 0.15 * (1.0 if cycle_len >= 3 else 0.0)
        # Discount symmetric fixed-amount settlement cycles
        if amt_cv < 0.01:
            score -= 0.30
        elif 0.5 <= flow_ratio <= 0.99:
            score += 0.15
    elif is_shared > 0.5:
        score += 0.30 + 0.20 * min((n_acc - 2.0) / 4.0, 1.0)
        if duration_min <= 180.0:
            score += 0.20
        elif duration_min >= 360.0:
            score -= 0.25

    score += 0.15 * min(tx_per_hr / 10.0, 1.0) + 0.15 * mean_tx
    score -= 0.12 * min(n_counter, 3.0)
    return float(min(max(score, 0.0), 1.0))


class RingCandidateRanker:
    """Ranks discovered ``RingCandidate`` objects separately from individual transaction risk."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.model: xgb.XGBClassifier | None = None
        self.calibrator: ProbabilityCalibrator = ProbabilityCalibrator(
            method="none", status="heuristic_uncalibrated"
        )
        self.is_trained = False

    def fit(
        self,
        train_candidates: list[RingCandidate],
        train_labels: np.ndarray,
        *,
        val_candidates: list[RingCandidate] | None = None,
        val_labels: np.ndarray | None = None,
        tx_scores: dict[str, float] | None = None,
    ) -> str:
        """Fit a group-level XGBoost ranker if both classes have sufficient support."""
        y = np.asarray(train_labels, dtype=np.int64)
        if len(train_candidates) < 6 or len(np.unique(y)) < 2:
            self.model = None
            self.is_trained = False
            self.calibrator = ProbabilityCalibrator(
                method="none", status="heuristic_uncalibrated_insufficient_rings"
            )
            return self.calibrator.status

        x_tr = np.vstack([extract_ring_features(c, tx_scores) for c in train_candidates])
        pos = max(int((y == 1).sum()), 1)
        neg = max(int((y == 0).sum()), 1)
        self.model = xgb.XGBClassifier(
            n_estimators=80,
            max_depth=3,
            learning_rate=0.08,
            scale_pos_weight=min(neg / pos, 15.0),
            eval_metric="aucpr",
            random_state=self.seed,
            n_jobs=2,
        )
        self.model.fit(x_tr, y)
        self.is_trained = True

        if val_candidates and val_labels is not None and len(val_candidates) >= 10:
            x_va = np.vstack([extract_ring_features(c, tx_scores) for c in val_candidates])
            raw_va = self.model.predict_proba(x_va)[:, 1]
            self.calibrator = fit_calibrator(raw_va, val_labels, method="platt")
        else:
            self.calibrator = ProbabilityCalibrator(method="none", status="supervised_uncalibrated")
        return self.calibrator.status

    def score_candidates(
        self,
        candidates: list[RingCandidate],
        tx_scores: dict[str, float] | None = None,
    ) -> list[RingCandidate]:
        """Return candidates annotated with group-level score and calibration status."""
        if not candidates:
            return []
        if not self.is_trained or self.model is None:
            scored = []
            for c in candidates:
                sc = _heuristic_ring_score(c, tx_scores=tx_scores)
                scored.append(
                    c.model_copy(
                        update={
                            "risk_score": round(sc, 6),
                            "calibration_status": self.calibrator.status,
                        }
                    )
                )
            return sorted(scored, key=lambda item: item.risk_score, reverse=True)

        x = np.vstack([extract_ring_features(c, tx_scores) for c in candidates])
        raw = self.model.predict_proba(x)[:, 1]
        probs = self.calibrator.transform(raw)
        scored = [
            c.model_copy(
                update={
                    "risk_score": round(float(min(max(p, 0.0), 1.0)), 6),
                    "calibration_status": self.calibrator.status,
                }
            )
            for c, p in zip(candidates, probs, strict=True)
        ]
        return sorted(scored, key=lambda item: item.risk_score, reverse=True)

"""Interpretable M0 rule baseline for fair comparison against ML and GNN models."""

from __future__ import annotations

import numpy as np

from graphguard.graph.features import TX_GRAPH_FEATURE_NAMES

_FEAT_IDX = {name: i for i, name in enumerate(TX_GRAPH_FEATURE_NAMES)}


class RuleBasedScorer:
    """Transparent heuristic baseline scoring graph motifs without learned weights."""

    def __init__(
        self,
        shared_dev_threshold: float = 3.0,
        burst_1h_threshold: float = 4.0,
    ) -> None:
        self.shared_dev_threshold = shared_dev_threshold
        self.burst_1h_threshold = burst_1h_threshold

    def predict_proba(self, graph_x: np.ndarray) -> np.ndarray:
        """Return bounded heuristic risk scores in ``[0, 1]`` from causal graph features."""
        dev_shared = graph_x[:, _FEAT_IDX["dev_shared_accounts"]]
        shared_2hop = graph_x[:, _FEAT_IDX["shared_device_2hop_accounts"]]
        dir_cycles = graph_x[:, _FEAT_IDX["directed_transfer_cycle_count"]]
        dir_temp_cycles = graph_x[:, _FEAT_IDX["directed_temporal_mule_cycle_count"]]
        acc_tx_1h = graph_x[:, _FEAT_IDX["acc_tx_1h"]]
        dev_tx_1h = graph_x[:, _FEAT_IDX["dev_tx_1h"]]
        pass_through = graph_x[:, _FEAT_IDX["acc_pass_through_ratio"]]

        raw = np.zeros(len(graph_x), dtype=np.float64)
        # Shared-device burst signal
        raw += 0.35 * np.clip((dev_shared - 1.0) / max(self.shared_dev_threshold, 1.0), 0.0, 1.5)
        raw += 0.20 * np.clip(shared_2hop / 4.0, 0.0, 1.0)
        # Directed transfer cycle signal
        raw += 0.45 * np.clip(dir_cycles, 0.0, 1.0)
        raw += 0.25 * np.clip(dir_temp_cycles, 0.0, 1.0)
        # Burst velocity and pass-through flow
        raw += 0.15 * np.clip((acc_tx_1h - 1.0) / self.burst_1h_threshold, 0.0, 1.0)
        raw += 0.15 * np.clip((dev_tx_1h - 1.0) / self.burst_1h_threshold, 0.0, 1.0)
        raw += 0.15 * np.clip(pass_through, 0.0, 1.0)
        return np.clip(raw, 0.0, 1.0)

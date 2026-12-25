"""Tests for GraphGuard TreeSHAP and subgraph edge explainability."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from graphguard.config import AppConfig, DataPipelineConfig, ModelConfig
from graphguard.graph.features import extract_tabular_features, extract_transaction_features
from graphguard.graph.pyg_converter import subgraph_to_pyg
from graphguard.graph.store import InMemorySlidingGraphStore
from graphguard.models.explainer import explain_transaction
from graphguard.models.pipeline import load_artifacts, train_and_evaluate
from graphguard.schemas import ChannelType, GraphConfig, TransactionEvent


def test_explain_transaction_outputs_valid_attributions(tmp_path: Path) -> None:
    cfg = AppConfig(
        data=DataPipelineConfig(
            seed=11,
            num_accounts=100,
            num_merchants=20,
            num_devices=80,
            num_benign_transactions=600,
            num_shared_device_rings=4,
            num_mule_chains=4,
            num_merchant_collusion_rings=4,
        ),
        graph=GraphConfig(window_hours=72.0, k_hops=2, max_neighbors_per_hop=20),
        model=ModelConfig(
            gnn_hidden_dim=32,
            gnn_embedding_dim=16,
            gnn_epochs=6,
            xgb_n_estimators=30,
            xgb_max_depth=4,
        ),
    )
    artifact_dir = tmp_path / "artifacts"
    train_and_evaluate(cfg, artifact_dir=artifact_dir)
    loaded = load_artifacts(artifact_dir)

    store = InMemorySlidingGraphStore(cfg.graph)
    t0 = datetime(2026, 1, 5, 12, 0, tzinfo=UTC)
    for i in range(3):
        store.add_transaction(
            TransactionEvent(
                transaction_id=f"ring_tx_{i}",
                timestamp=t0 + timedelta(minutes=i * 3),
                account_id=f"ring_acc_{i}",
                merchant_id="mer_target",
                device_id="dev_ring_shared",
                amount=150.0,
                channel=ChannelType.ECOMMERCE,
            )
        )

    probe = TransactionEvent(
        transaction_id="ring_tx_probe",
        timestamp=t0 + timedelta(minutes=10),
        account_id="ring_acc_3",
        merchant_id="mer_target",
        device_id="dev_ring_shared",
        amount=160.0,
        channel=ChannelType.ECOMMERCE,
    )
    sub = store.extract_ego_subgraph(probe, include_event_edges=True)
    tab_x = extract_tabular_features(probe)
    gx = extract_transaction_features(probe, sub)
    pyg = subgraph_to_pyg(sub)

    pyg.data.acc_idx = torch.tensor([pyg.account_idx], dtype=torch.long)
    pyg.data.dev_idx = torch.tensor([pyg.device_idx], dtype=torch.long)
    pyg.data.cp_idx = torch.tensor([pyg.counterparty_idx], dtype=torch.long)

    batch = loaded.scale_pyg_data(pyg.data)
    with torch.no_grad():
        emb = loaded.gnn_model.encode_triplets(batch).squeeze(0).numpy()
    hybrid_row = np.concatenate([gx, emb], axis=0)
    risk_score = float(loaded.xgb_model.predict_proba(hybrid_row.reshape(1, -1))[0, 1])

    explanation = explain_transaction(
        artifacts=loaded,
        subgraph=sub,
        pyg_wrapped=pyg,
        tab_x=tab_x,
        hybrid_row=hybrid_row,
        risk_score=risk_score,
    )

    assert len(explanation.top_features) == 6
    assert len(explanation.suspicious_edges) >= 2
    assert len(explanation.subgraph_nodes) >= 3
    assert all(0.0 <= e.importance <= 1.0 for e in explanation.suspicious_edges)
    assert "Risk score" in explanation.summary

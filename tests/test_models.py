"""Tests for GraphGuard GNN + XGBoost training, evaluation, and artifact reload."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from graphguard.config import AppConfig, DataPipelineConfig, ModelConfig
from graphguard.data.generator import generate_synthetic_transactions
from graphguard.data.splitter import temporal_split
from graphguard.graph.features import extract_transaction_features
from graphguard.graph.pyg_converter import subgraph_to_pyg
from graphguard.graph.store import InMemorySlidingGraphStore
from graphguard.models.pipeline import extract_gnn_embeddings, load_artifacts, train_and_evaluate
from graphguard.schemas import GraphConfig


def test_training_and_artifact_reload(tmp_path: Path) -> None:
    cfg = AppConfig(
        data=DataPipelineConfig(
            seed=7,
            num_accounts=120,
            num_merchants=20,
            num_devices=100,
            num_benign_transactions=800,
            num_shared_device_rings=4,
            num_mule_chains=4,
            num_merchant_collusion_rings=4,
        ),
        graph=GraphConfig(window_hours=72.0, k_hops=2, max_neighbors_per_hop=20),
        model=ModelConfig(
            gnn_hidden_dim=32,
            gnn_embedding_dim=16,
            gnn_epochs=8,
            xgb_n_estimators=40,
            xgb_max_depth=4,
        ),
    )
    artifact_dir = tmp_path / "artifacts"
    result = train_and_evaluate(cfg, artifact_dir=artifact_dir)

    models = result.metrics["models"]
    tab_pr = models["tabular_xgboost"]["pr_auc"]
    hybrid_pr = models["gnn_xgboost"]["pr_auc"]
    hybrid_roc = models["gnn_xgboost"]["roc_auc"]

    assert 0.0 <= tab_pr <= 1.0
    assert hybrid_pr > tab_pr
    assert hybrid_roc >= 0.85

    loaded = load_artifacts(artifact_dir)
    assert loaded.model_version == "0.2.0"
    assert loaded.verified_files is not None
    assert "gnn_model.pt" in loaded.verified_files

    # Score one test transaction via loaded artifacts
    df = generate_synthetic_transactions(cfg.data)
    test_df = temporal_split(df).test
    store = InMemorySlidingGraphStore(cfg.graph)

    from graphguard.data.generator import events_from_dataframe

    events = events_from_dataframe(test_df)
    probe = events[-1]
    sub = store.extract_ego_subgraph(probe, include_event_edges=True)
    gx = extract_transaction_features(probe, sub).reshape(1, -1)
    pyg = subgraph_to_pyg(sub)

    import torch

    pyg.data.acc_idx = torch.tensor([pyg.account_idx], dtype=torch.long)
    pyg.data.dev_idx = torch.tensor([pyg.device_idx], dtype=torch.long)
    pyg.data.cp_idx = torch.tensor([pyg.counterparty_idx], dtype=torch.long)

    batch = loaded.scale_pyg_data(pyg.data)
    with torch.no_grad():
        emb = loaded.gnn_model.encode_triplets(batch).numpy()
    hybrid_x = np.hstack([gx, emb])
    prob = float(loaded.xgb_model.predict_proba(hybrid_x)[0, 1])
    assert 0.0 <= prob <= 1.0
    assert extract_gnn_embeddings(loaded.gnn_model, [batch.to_data_list()[0]]).shape == (1, 48)

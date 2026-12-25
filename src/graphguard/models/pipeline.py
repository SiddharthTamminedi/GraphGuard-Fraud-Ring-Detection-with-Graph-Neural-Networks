"""End-to-end training, evaluation, and artifact persistence for GraphGuard models."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader

from graphguard.config import AppConfig, ModelConfig
from graphguard.data.generator import generate_synthetic_transactions
from graphguard.data.splitter import temporal_split
from graphguard.graph.features import (
    NODE_FEATURE_NAMES,
    TABULAR_FEATURE_NAMES,
    TX_GRAPH_FEATURE_NAMES,
)
from graphguard.models.dataset import PreparedSplit, prepare_causal_splits
from graphguard.models.eval import compute_classification_metrics, evaluate_by_ring_type
from graphguard.models.gnn import TransactionGNNClassifier
from graphguard.schemas import GraphConfig


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _fit_node_scaler(data_list: list[Data]) -> tuple[np.ndarray, np.ndarray]:
    stacked = np.vstack([d.x.numpy() for d in data_list])
    mean = stacked.mean(axis=0).astype(np.float32)
    std = np.where(stacked.std(axis=0) < 1e-6, 1.0, stacked.std(axis=0)).astype(np.float32)
    return mean, std


def _apply_node_scaler(data_list: list[Data], mean: np.ndarray, std: np.ndarray) -> list[Data]:
    mean_t = torch.from_numpy(mean)
    std_t = torch.from_numpy(std)
    scaled: list[Data] = []
    for d in data_list:
        clone = d.clone()
        clone.x = (clone.x - mean_t) / std_t
        scaled.append(clone)
    return scaled


def _train_gnn(
    train_data: list[Data],
    val_data: list[Data],
    val_y: np.ndarray,
    cfg: ModelConfig,
    device: torch.device,
) -> TransactionGNNClassifier:
    model = TransactionGNNClassifier(
        node_in_channels=len(NODE_FEATURE_NAMES),
        tabular_dim=len(TABULAR_FEATURE_NAMES),
        hidden_channels=cfg.gnn_hidden_dim,
        embedding_dim=cfg.gnn_embedding_dim,
        dropout=cfg.gnn_dropout,
    ).to(device)

    pos_count = max(int(sum(float(d.y.item()) for d in train_data)), 1)
    neg_count = max(len(train_data) - pos_count, 1)
    pos_weight = torch.tensor([min(neg_count / pos_count, 25.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.gnn_lr, weight_decay=1e-4)

    train_loader = DataLoader(train_data, batch_size=128, shuffle=True)

    best_val_pr = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    for _epoch in range(cfg.gnn_epochs):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch)
            loss = criterion(logits, batch.y.view(-1))
            loss.backward()
            optimizer.step()

        val_probs = predict_gnn_probs(model, val_data, device=device)
        val_pr = compute_classification_metrics(val_y, val_probs)["pr_auc"]
        if val_pr >= best_val_pr:
            best_val_pr = val_pr
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def predict_gnn_probs(
    model: TransactionGNNClassifier,
    data_list: list[Data],
    device: torch.device | None = None,
    batch_size: int = 256,
) -> np.ndarray:
    """Run batched GraphSAGE inference and return fraud probabilities."""
    dev = device or torch.device("cpu")
    model.eval()
    loader = DataLoader(data_list, batch_size=batch_size, shuffle=False)
    probs: list[np.ndarray] = []
    for batch in loader:
        batch = batch.to(dev)
        logits = model(batch)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0)


@torch.no_grad()
def extract_gnn_embeddings(
    model: TransactionGNNClassifier,
    data_list: list[Data],
    device: torch.device | None = None,
    batch_size: int = 256,
) -> np.ndarray:
    """Extract concatenated triplet GraphSAGE embeddings for downstream XGBoost."""
    dev = device or torch.device("cpu")
    model.eval()
    loader = DataLoader(data_list, batch_size=batch_size, shuffle=False)
    embs: list[np.ndarray] = []
    for batch in loader:
        batch = batch.to(dev)
        embs.append(model.encode_triplets(batch).cpu().numpy())
    return np.vstack(embs).astype(np.float32)


def _hybrid_feature_names(embedding_dim: int) -> list[str]:
    emb_names: list[str] = []
    for role in ("acc", "dev", "cp"):
        for i in range(embedding_dim):
            emb_names.append(f"gnn_{role}_{i}")
    return list(TX_GRAPH_FEATURE_NAMES) + emb_names


def _build_xgb_classifier(y_train: np.ndarray, cfg: ModelConfig, seed: int) -> xgb.XGBClassifier:
    pos = max(int((y_train == 1).sum()), 1)
    neg = max(int((y_train == 0).sum()), 1)
    scale_pos = min(neg / pos, 30.0)
    return xgb.XGBClassifier(
        n_estimators=cfg.xgb_n_estimators,
        max_depth=cfg.xgb_max_depth,
        learning_rate=cfg.xgb_learning_rate,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos,
        eval_metric="aucpr",
        random_state=seed,
        n_jobs=4,
    )


@dataclass
class LoadedArtifacts:
    """Serialized models, scalers, and metadata required for inference and explainability."""

    gnn_model: TransactionGNNClassifier
    xgb_model: xgb.XGBClassifier
    node_mean: np.ndarray
    node_std: np.ndarray
    graph_config: GraphConfig
    model_config: ModelConfig
    hybrid_feature_names: list[str]
    model_version: str
    metrics: dict[str, Any]

    def scale_pyg_data(self, data: Data) -> Batch:
        clone = data.clone()
        clone.x = (clone.x - torch.from_numpy(self.node_mean)) / torch.from_numpy(self.node_std)
        return Batch.from_data_list([clone])


@dataclass
class TrainingResult:
    """Outputs and comparative benchmarks from a full training run."""

    metrics: dict[str, Any]
    artifact_dir: Path


def save_artifacts(
    output_dir: str | Path,
    gnn_model: TransactionGNNClassifier,
    xgb_model: xgb.XGBClassifier,
    node_mean: np.ndarray,
    node_std: np.ndarray,
    app_config: AppConfig,
    metrics: dict[str, Any],
    model_version: str = "0.1.0",
) -> Path:
    """Persist trained GNN weights, XGBoost model, scaler stats, and metrics."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    torch.save(gnn_model.cpu().state_dict(), out / "gnn_model.pt")
    xgb_model.save_model(out / "xgb_model.json")

    metadata = {
        "model_version": model_version,
        "node_mean": node_mean.tolist(),
        "node_std": node_std.tolist(),
        "graph_config": app_config.graph.model_dump(mode="json"),
        "model_config": app_config.model.model_dump(mode="json"),
        "hybrid_feature_names": _hybrid_feature_names(app_config.model.gnn_embedding_dim),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return out


def load_artifacts(artifact_dir: str | Path) -> LoadedArtifacts:
    """Load trained GNN + XGBoost artifacts from disk for inference."""
    root = Path(artifact_dir)
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    graph_cfg = GraphConfig.model_validate(meta["graph_config"])
    model_cfg = ModelConfig.model_validate(meta["model_config"])

    gnn_model = TransactionGNNClassifier(
        node_in_channels=len(NODE_FEATURE_NAMES),
        tabular_dim=len(TABULAR_FEATURE_NAMES),
        hidden_channels=model_cfg.gnn_hidden_dim,
        embedding_dim=model_cfg.gnn_embedding_dim,
        dropout=model_cfg.gnn_dropout,
    )
    state = torch.load(root / "gnn_model.pt", map_location="cpu", weights_only=True)
    gnn_model.load_state_dict(state)
    gnn_model.eval()

    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(root / "xgb_model.json")

    return LoadedArtifacts(
        gnn_model=gnn_model,
        xgb_model=xgb_model,
        node_mean=np.array(meta["node_mean"], dtype=np.float32),
        node_std=np.array(meta["node_std"], dtype=np.float32),
        graph_config=graph_cfg,
        model_config=model_cfg,
        hybrid_feature_names=list(meta["hybrid_feature_names"]),
        model_version=str(meta["model_version"]),
        metrics=metrics,
    )


def _evaluate_model_bundle(
    test_prep: PreparedSplit,
    tab_probs: np.ndarray,
    gnn_probs: np.ndarray,
    hybrid_probs: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    return {
        "tabular_xgboost": {
            **compute_classification_metrics(test_prep.y, tab_probs, threshold=threshold),
            "by_ring_type": evaluate_by_ring_type(
                test_prep.y, tab_probs, test_prep.ring_types, threshold=threshold
            ),
        },
        "gnn_only": {
            **compute_classification_metrics(test_prep.y, gnn_probs, threshold=threshold),
            "by_ring_type": evaluate_by_ring_type(
                test_prep.y, gnn_probs, test_prep.ring_types, threshold=threshold
            ),
        },
        "gnn_xgboost": {
            **compute_classification_metrics(test_prep.y, hybrid_probs, threshold=threshold),
            "by_ring_type": evaluate_by_ring_type(
                test_prep.y, hybrid_probs, test_prep.ring_types, threshold=threshold
            ),
        },
    }


def train_and_evaluate(
    app_config: AppConfig,
    artifact_dir: str | Path = "artifacts/latest",
    model_version: str = "0.1.0",
) -> TrainingResult:
    """Run full deterministic training and evaluation across baseline and hybrid models."""
    _set_seed(app_config.data.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = generate_synthetic_transactions(app_config.data)
    splits = temporal_split(
        df,
        train_ratio=app_config.data.train_ratio,
        val_ratio=app_config.data.val_ratio,
        test_ratio=app_config.data.test_ratio,
    )
    train_prep, val_prep, test_prep = prepare_causal_splits(splits, app_config.graph)

    node_mean, node_std = _fit_node_scaler(train_prep.pyg_data_list)
    train_pyg = _apply_node_scaler(train_prep.pyg_data_list, node_mean, node_std)
    val_pyg = _apply_node_scaler(val_prep.pyg_data_list, node_mean, node_std)
    test_pyg = _apply_node_scaler(test_prep.pyg_data_list, node_mean, node_std)

    # 1. Baseline: Tabular-only XGBoost
    tab_clf = _build_xgb_classifier(train_prep.y, app_config.model, seed=app_config.data.seed)
    tab_clf.fit(train_prep.tabular_x, train_prep.y)
    tab_test_probs = tab_clf.predict_proba(test_prep.tabular_x)[:, 1]

    # 2. Pure Inductive GraphSAGE
    gnn_model = _train_gnn(train_pyg, val_pyg, val_prep.y, app_config.model, device=device)
    gnn_test_probs = predict_gnn_probs(gnn_model, test_pyg, device=device)

    # 3. Hybrid GraphSAGE Embeddings + Structural Features + XGBoost
    train_emb = extract_gnn_embeddings(gnn_model, train_pyg, device=device)
    val_emb = extract_gnn_embeddings(gnn_model, val_pyg, device=device)
    test_emb = extract_gnn_embeddings(gnn_model, test_pyg, device=device)

    train_hybrid_x = np.hstack([train_prep.graph_x, train_emb])
    val_hybrid_x = np.hstack([val_prep.graph_x, val_emb])
    test_hybrid_x = np.hstack([test_prep.graph_x, test_emb])

    hybrid_clf = _build_xgb_classifier(train_prep.y, app_config.model, seed=app_config.data.seed)
    fit_kwargs: dict[str, Any] = {}
    if len(np.unique(val_prep.y)) > 1:
        fit_kwargs["eval_set"] = [(val_hybrid_x, val_prep.y)]
        fit_kwargs["verbose"] = False
    hybrid_clf.fit(train_hybrid_x, train_prep.y, **fit_kwargs)
    hybrid_test_probs = hybrid_clf.predict_proba(test_hybrid_x)[:, 1]

    metrics = {
        "seed": app_config.data.seed,
        "device": str(device),
        "split_sizes": {
            "train": int(len(train_prep.y)),
            "val": int(len(val_prep.y)),
            "test": int(len(test_prep.y)),
            "train_fraud": int(train_prep.y.sum()),
            "val_fraud": int(val_prep.y.sum()),
            "test_fraud": int(test_prep.y.sum()),
        },
        "models": _evaluate_model_bundle(
            test_prep=test_prep,
            tab_probs=tab_test_probs,
            gnn_probs=gnn_test_probs,
            hybrid_probs=hybrid_test_probs,
            threshold=app_config.model.risk_threshold,
        ),
    }

    saved_path = save_artifacts(
        output_dir=artifact_dir,
        gnn_model=gnn_model,
        xgb_model=hybrid_clf,
        node_mean=node_mean,
        node_std=node_std,
        app_config=app_config,
        metrics=metrics,
        model_version=model_version,
    )
    return TrainingResult(metrics=metrics, artifact_dir=saved_path)

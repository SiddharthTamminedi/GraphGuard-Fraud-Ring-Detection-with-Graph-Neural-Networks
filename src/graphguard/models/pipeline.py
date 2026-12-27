"""End-to-end training, OOF stacking, calibration, provenance, and artifact persistence."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch_geometric.data import Batch, Data, HeteroData
from torch_geometric.loader import DataLoader

from graphguard.config import AppConfig, ModelConfig
from graphguard.data.generator import generate_synthetic_transactions
from graphguard.data.splitter import TemporalSplit, temporal_split
from graphguard.graph.features import (
    GRAPH_STRUCTURAL_FEATURE_NAMES,
    NODE_FEATURE_NAMES,
    TABULAR_FEATURE_NAMES,
    TX_GRAPH_FEATURE_NAMES,
)
from graphguard.graph.pyg_converter import HETERO_NODE_TYPES
from graphguard.models.baselines import RuleBasedScorer
from graphguard.models.dataset import PreparedSplit, prepare_causal_splits
from graphguard.models.eval import (
    ProbabilityCalibrator,
    compute_classification_metrics,
    evaluate_by_ring_type,
    fit_calibrator,
    ring_bootstrap_ci,
    select_threshold_for_alert_budget,
)
from graphguard.models.gnn import (
    HeteroTransactionGNN,
    PureGraphSAGEClassifier,
    RGCNTransactionGNN,
    TransactionGNNClassifier,
)
from graphguard.models.provenance import (
    build_run_manifest,
    sha256_text,
    verify_artifact_checksums,
)
from graphguard.schemas import GraphConfig

AnyGNNModel = (
    TransactionGNNClassifier | PureGraphSAGEClassifier | RGCNTransactionGNN | HeteroTransactionGNN
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _fit_node_scaler(data_list: list[Data] | list[HeteroData]) -> tuple[np.ndarray, np.ndarray]:
    chunks: list[np.ndarray] = []
    for d in data_list:
        if isinstance(d, HeteroData):
            for nt in HETERO_NODE_TYPES:
                x = d[nt].x
                if x.numel() > 0:
                    chunks.append(x.numpy())
        else:
            if d.x.numel() > 0:
                chunks.append(d.x.numpy())
    if not chunks:
        dim = len(NODE_FEATURE_NAMES)
        return np.zeros(dim, dtype=np.float32), np.ones(dim, dtype=np.float32)
    stacked = np.vstack(chunks)
    mean = stacked.mean(axis=0).astype(np.float32)
    raw_std = stacked.std(axis=0).astype(np.float32)
    std = np.where(raw_std < 1e-6, 1.0, raw_std).astype(np.float32)
    return mean, std


def _scale_single_pyg(
    data: Data | HeteroData,
    mean: np.ndarray,
    std: np.ndarray,
) -> Data | HeteroData:
    mean_t = torch.from_numpy(mean)
    std_t = torch.from_numpy(std)
    clone = data.clone()
    if isinstance(clone, HeteroData):
        for nt in HETERO_NODE_TYPES:
            if clone[nt].x.numel() > 0:
                clone[nt].x = (clone[nt].x - mean_t) / std_t
    else:
        clone.x = (clone.x - mean_t) / std_t
    return clone


def _apply_node_scaler(
    data_list: list[Data] | list[HeteroData],
    mean: np.ndarray,
    std: np.ndarray,
) -> list[Any]:
    return [_scale_single_pyg(d, mean, std) for d in data_list]


def _build_gnn_model(arch: str, cfg: ModelConfig) -> AnyGNNModel:
    in_ch = len(NODE_FEATURE_NAMES)
    if arch == "graphsage_legacy":
        return TransactionGNNClassifier(
            node_in_channels=in_ch,
            tabular_dim=len(TABULAR_FEATURE_NAMES),
            hidden_channels=cfg.gnn_hidden_dim,
            embedding_dim=cfg.gnn_embedding_dim,
            dropout=cfg.gnn_dropout,
        )
    if arch == "graphsage_graph_only":
        return PureGraphSAGEClassifier(
            node_in_channels=in_ch,
            hidden_channels=cfg.gnn_hidden_dim,
            embedding_dim=cfg.gnn_embedding_dim,
            dropout=cfg.gnn_dropout,
        )
    if arch == "rgcn":
        return RGCNTransactionGNN(
            node_in_channels=in_ch,
            hidden_channels=cfg.gnn_hidden_dim,
            embedding_dim=cfg.gnn_embedding_dim,
            dropout=cfg.gnn_dropout,
        )
    if arch == "hetero_sage":
        return HeteroTransactionGNN(
            node_in_channels=in_ch,
            hidden_channels=cfg.gnn_hidden_dim,
            embedding_dim=cfg.gnn_embedding_dim,
            dropout=cfg.gnn_dropout,
            use_tabular=False,
        )
    raise ValueError(f"Unsupported gnn_arch: {arch}")


def _train_gnn(
    train_data: list[Any],
    val_data: list[Any],
    val_y: np.ndarray,
    cfg: ModelConfig,
    device: torch.device,
    *,
    arch: str | None = None,
    epochs: int | None = None,
) -> AnyGNNModel:
    chosen_arch = arch or cfg.gnn_arch
    n_epochs = epochs if epochs is not None else cfg.gnn_epochs
    model = _build_gnn_model(chosen_arch, cfg).to(device)

    pos_count = max(int(sum(float(d.y.item()) for d in train_data)), 1)
    neg_count = max(len(train_data) - pos_count, 1)
    pos_weight = torch.tensor([min(neg_count / pos_count, 25.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.gnn_lr, weight_decay=1e-4)

    train_loader = DataLoader(train_data, batch_size=128, shuffle=True)

    best_val_pr = -1.0
    best_state: dict[str, torch.Tensor] | None = None

    for _epoch in range(n_epochs):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch)
            loss = criterion(logits, batch.y.view(-1))
            loss.backward()
            optimizer.step()

        if len(val_data) > 0 and len(np.unique(val_y)) > 1:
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
    model: AnyGNNModel,
    data_list: list[Any],
    device: torch.device | None = None,
    batch_size: int = 256,
) -> np.ndarray:
    """Run batched GNN inference and return sigmoid fraud scores."""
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
    model: AnyGNNModel,
    data_list: list[Any],
    device: torch.device | None = None,
    batch_size: int = 256,
) -> np.ndarray:
    """Extract concatenated triplet embeddings for downstream XGBoost."""
    dev = device or torch.device("cpu")
    model.eval()
    loader = DataLoader(data_list, batch_size=batch_size, shuffle=False)
    embs: list[np.ndarray] = []
    for batch in loader:
        batch = batch.to(dev)
        embs.append(model.encode_triplets(batch).cpu().numpy())
    return np.vstack(embs).astype(np.float32)


def _compute_oof_embeddings(
    train_data: list[Any],
    train_y: np.ndarray,
    ring_ids: list[str | None],
    cfg: ModelConfig,
    device: torch.device,
    seed: int,
    arch: str,
) -> np.ndarray:
    """Compute cross-fitted out-of-fold GNN embeddings to prevent in-sample stacking bias."""
    n = len(train_data)
    emb_dim = cfg.gnn_embedding_dim * 3
    oof_emb = np.zeros((n, emb_dim), dtype=np.float32)
    n_pos = int((train_y == 1).sum())
    n_neg = int((train_y == 0).sum())
    n_splits = min(cfg.oof_folds, n_pos, n_neg)
    if n_splits < 2:
        # Degenerate tiny split: fall back to full train model explicitly
        model = _train_gnn(train_data, [], np.empty(0), cfg, device=device, arch=arch)
        return extract_gnn_embeddings(model, train_data, device=device)

    groups = np.array(
        [rid if rid is not None else f"neg_{i}" for i, rid in enumerate(ring_ids)],
        dtype=object,
    )
    pos_rings = {groups[i] for i in range(n) if train_y[i] == 1}

    if len(pos_rings) >= n_splits:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits_iter = list(splitter.split(np.zeros(n), train_y, groups=groups))
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits_iter = list(splitter.split(np.zeros(n), train_y))

    fold_epochs = max(cfg.gnn_epochs // 2, 4)
    for fold_idx, (tr_idx, ho_idx) in enumerate(splits_iter):
        _set_seed(seed + 100 + fold_idx)
        inner_tr = [train_data[i] for i in tr_idx]
        inner_ho = [train_data[i] for i in ho_idx]
        inner_ho_y = train_y[ho_idx]
        fold_model = _train_gnn(
            inner_tr,
            inner_ho,
            inner_ho_y,
            cfg,
            device=device,
            arch=arch,
            epochs=fold_epochs,
        )
        oof_emb[ho_idx] = extract_gnn_embeddings(fold_model, inner_ho, device=device)

    _set_seed(seed)
    return oof_emb


def _hybrid_feature_names(embedding_dim: int) -> list[str]:
    emb_names: list[str] = []
    for role in ("acc", "dev", "cp"):
        for i in range(embedding_dim):
            emb_names.append(f"gnn_{role}_{i}")
    return list(TX_GRAPH_FEATURE_NAMES) + emb_names


def _build_xgb_classifier(
    y_train: np.ndarray,
    cfg: ModelConfig,
    seed: int,
    *,
    use_early_stopping: bool = False,
) -> xgb.XGBClassifier:
    pos = max(int((y_train == 1).sum()), 1)
    neg = max(int((y_train == 0).sum()), 1)
    scale_pos = min(neg / pos, 30.0)
    kwargs: dict[str, Any] = {
        "n_estimators": cfg.xgb_n_estimators,
        "max_depth": cfg.xgb_max_depth,
        "learning_rate": cfg.xgb_learning_rate,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "scale_pos_weight": scale_pos,
        "eval_metric": "aucpr",
        "random_state": seed,
        "n_jobs": 4,
    }
    if use_early_stopping and cfg.xgb_early_stopping_rounds > 0:
        kwargs["early_stopping_rounds"] = cfg.xgb_early_stopping_rounds
    return xgb.XGBClassifier(**kwargs)


def _fit_xgb_with_val(
    clf: xgb.XGBClassifier,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> int | None:
    has_val_both = len(y_val) > 0 and len(np.unique(y_val)) > 1
    if has_val_both and clf.early_stopping_rounds:
        clf.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
        best_it = getattr(clf, "best_iteration", None)
        return int(best_it) if best_it is not None else None
    clf.set_params(early_stopping_rounds=None)
    clf.fit(x_train, y_train)
    return None


@dataclass
class LoadedArtifacts:
    """Serialized models, scalers, calibrator, and verified provenance metadata."""

    gnn_model: AnyGNNModel
    xgb_model: xgb.XGBClassifier
    node_mean: np.ndarray
    node_std: np.ndarray
    graph_config: GraphConfig
    model_config: ModelConfig
    hybrid_feature_names: list[str]
    model_version: str
    metrics: dict[str, Any]
    gnn_arch: str = "graphsage_legacy"
    calibrator: ProbabilityCalibrator | None = None
    frozen_threshold: float | None = None
    verified_files: list[str] | None = None

    def scale_pyg_data(self, data: Data | HeteroData) -> Batch:
        scaled = _scale_single_pyg(data, self.node_mean, self.node_std)
        return Batch.from_data_list([scaled])

    def calibrate_score(self, raw_prob: float) -> tuple[float, str]:
        """Apply fitted calibration if available and return ``(score, status)``."""
        if self.calibrator is None or self.calibrator.method == "none":
            status = self.calibrator.status if self.calibrator else "uncalibrated"
            return min(max(float(raw_prob), 0.0), 1.0), status
        calibrated = float(self.calibrator.transform(np.array([raw_prob]))[0])
        return min(max(calibrated, 0.0), 1.0), self.calibrator.status


@dataclass
class TrainingResult:
    """Outputs and comparative benchmarks from a full training run."""

    metrics: dict[str, Any]
    artifact_dir: Path


def save_artifacts(
    output_dir: str | Path,
    gnn_model: AnyGNNModel,
    xgb_model: xgb.XGBClassifier,
    node_mean: np.ndarray,
    node_std: np.ndarray,
    app_config: AppConfig,
    metrics: dict[str, Any],
    *,
    model_version: str = "0.2.0",
    gnn_arch: str | None = None,
    calibrator: ProbabilityCalibrator | None = None,
    frozen_threshold: float | None = None,
    data_source: str = "synthetic_generator",
    data_sha256: str | None = None,
) -> Path:
    """Persist trained model weights, XGBoost model, calibrator, metrics, and SHA-256 manifest."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    chosen_arch = gnn_arch or app_config.model.gnn_arch
    threshold = (
        float(frozen_threshold)
        if frozen_threshold is not None
        else float(app_config.model.risk_threshold)
    )

    torch.save(gnn_model.cpu().state_dict(), out / "gnn_model.pt")
    xgb_model.save_model(out / "xgb_model.json")

    cal_obj = calibrator or ProbabilityCalibrator(method="none", status="uncalibrated")
    (out / "calibrator.json").write_text(json.dumps(cal_obj.to_dict(), indent=2), encoding="utf-8")

    metadata = {
        "model_version": model_version,
        "gnn_arch": chosen_arch,
        "node_mean": node_mean.tolist(),
        "node_std": node_std.tolist(),
        "graph_config": app_config.graph.model_dump(mode="json"),
        "model_config": app_config.model.model_dump(mode="json"),
        "hybrid_feature_names": _hybrid_feature_names(app_config.model.gnn_embedding_dim),
        "calibration_status": cal_obj.status,
        "frozen_threshold": threshold,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    manifest = build_run_manifest(
        out,
        model_version=model_version,
        gnn_arch=chosen_arch,
        seed=app_config.data.seed,
        config_dict=app_config.model_dump(mode="json"),
        data_source=data_source,
        split_sizes=metrics.get("split_sizes", {}),
        calibration_status=cal_obj.status,
        threshold=threshold,
        artifact_files=[
            "gnn_model.pt",
            "xgb_model.json",
            "calibrator.json",
            "metadata.json",
            "metrics.json",
        ],
        data_sha256=data_sha256,
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


def load_artifacts(
    artifact_dir: str | Path,
    *,
    verify_checksums: bool = True,
) -> LoadedArtifacts:
    """Load trained artifacts from disk, verifying SHA-256 manifest checksums if present."""
    root = Path(artifact_dir)
    verified = verify_artifact_checksums(root) if verify_checksums else []

    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    graph_cfg = GraphConfig.model_validate(meta["graph_config"])
    model_cfg = ModelConfig.model_validate(meta["model_config"])
    gnn_arch = str(meta.get("gnn_arch", model_cfg.gnn_arch))

    gnn_model = _build_gnn_model(gnn_arch, model_cfg)
    state = torch.load(root / "gnn_model.pt", map_location="cpu", weights_only=True)
    gnn_model.load_state_dict(state)
    gnn_model.eval()

    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(root / "xgb_model.json")

    cal_path = root / "calibrator.json"
    calibrator = (
        ProbabilityCalibrator.from_dict(json.loads(cal_path.read_text(encoding="utf-8")))
        if cal_path.exists()
        else ProbabilityCalibrator(method="none", status="uncalibrated")
    )
    frozen_thr = float(meta.get("frozen_threshold", model_cfg.risk_threshold))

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
        gnn_arch=gnn_arch,
        calibrator=calibrator,
        frozen_threshold=frozen_thr,
        verified_files=verified,
    )


def _known_slice(prep: PreparedSplit) -> tuple[np.ndarray, np.ndarray, list[str], list[str | None]]:
    mask = prep.has_known_label if len(prep.has_known_label) == len(prep.y) else (prep.y >= 0)
    idx = np.flatnonzero(mask)
    return (
        idx,
        prep.y[idx],
        [prep.ring_types[i] for i in idx],
        [prep.ring_ids[i] for i in idx] if prep.ring_ids else [None] * len(idx),
    )


def _evaluate_entry(
    y_true: np.ndarray,
    probs: np.ndarray,
    ring_types: list[str],
    ring_ids: list[str | None],
    threshold: float,
    *,
    compute_bootstrap: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        **compute_classification_metrics(y_true, probs, threshold=threshold),
        "by_ring_type": evaluate_by_ring_type(y_true, probs, ring_types, threshold=threshold),
    }
    if compute_bootstrap:
        out["pr_auc_bootstrap_95ci"] = ring_bootstrap_ci(y_true, probs, ring_ids, n_boot=150)
    return out


def _select_data_list(prep: PreparedSplit, arch: str) -> list[Any]:
    if arch == "hetero_sage":
        return prep.hetero_pyg_data_list
    if arch == "rgcn":
        return prep.directed_pyg_data_list
    return prep.pyg_data_list


def train_and_evaluate(
    app_config: AppConfig,
    artifact_dir: str | Path = "artifacts/latest",
    model_version: str = "0.2.0",
    *,
    dataset_df: pd.DataFrame | None = None,
    splits_override: TemporalSplit | None = None,
    data_source: str = "synthetic_generator",
    use_oof_stacking: bool = True,
    compute_bootstrap: bool = False,
) -> TrainingResult:
    """Train and fairly evaluate M0..M5 baselines + cross-fitted calibrated hybrid model."""
    _set_seed(app_config.data.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gnn_arch = app_config.model.gnn_arch

    if splits_override is not None:
        splits = splits_override
        data_sha = sha256_text(
            f"{len(splits.train)}:{len(splits.val)}:{len(splits.test)}:{data_source}"
        )
    else:
        df = (
            dataset_df
            if dataset_df is not None
            else generate_synthetic_transactions(app_config.data)
        )
        data_sha = sha256_text(
            "|".join(df["transaction_id"].astype(str).tolist()) if "transaction_id" in df else ""
        )
        splits = temporal_split(
            df,
            train_ratio=app_config.data.train_ratio,
            val_ratio=app_config.data.val_ratio,
            test_ratio=app_config.data.test_ratio,
        )

    need_dir = gnn_arch == "rgcn"
    need_het = gnn_arch == "hetero_sage"
    train_prep, val_prep, test_prep = prepare_causal_splits(
        splits,
        app_config.graph,
        build_directed_pyg=need_dir,
        build_hetero_pyg=need_het,
    )

    tr_idx, tr_y, _, tr_ring_ids = _known_slice(train_prep)
    va_idx, va_y, _, _ = _known_slice(val_prep)
    te_idx, te_y, te_ring_types, te_ring_ids = _known_slice(test_prep)

    struct_start = len(TABULAR_FEATURE_NAMES)
    assert len(GRAPH_STRUCTURAL_FEATURE_NAMES) == train_prep.graph_x.shape[1] - struct_start

    # M0: Transparent rule baseline
    rule_scorer = RuleBasedScorer()
    rule_test_probs = rule_scorer.predict_proba(test_prep.graph_x[te_idx])

    # M1: Tabular-only XGBoost
    tab_clf = _build_xgb_classifier(
        tr_y, app_config.model, seed=app_config.data.seed, use_early_stopping=True
    )
    tab_best_it = _fit_xgb_with_val(
        tab_clf,
        train_prep.tabular_x[tr_idx],
        tr_y,
        val_prep.tabular_x[va_idx],
        va_y,
    )
    tab_test_probs = tab_clf.predict_proba(test_prep.tabular_x[te_idx])[:, 1]

    # M2: Graph-engineered features ONLY (no tabular transaction attrs, no GNN)
    gf_clf = _build_xgb_classifier(
        tr_y, app_config.model, seed=app_config.data.seed, use_early_stopping=True
    )
    gf_best_it = _fit_xgb_with_val(
        gf_clf,
        train_prep.graph_x[tr_idx, struct_start:],
        tr_y,
        val_prep.graph_x[va_idx, struct_start:],
        va_y,
    )
    gf_test_probs = gf_clf.predict_proba(test_prep.graph_x[te_idx, struct_start:])[:, 1]

    # M2b: Tabular + graph-engineered features XGBoost
    tgb_clf = _build_xgb_classifier(
        tr_y, app_config.model, seed=app_config.data.seed, use_early_stopping=True
    )
    _fit_xgb_with_val(
        tgb_clf,
        train_prep.graph_x[tr_idx],
        tr_y,
        val_prep.graph_x[va_idx],
        va_y,
    )
    tgb_test_probs = tgb_clf.predict_proba(test_prep.graph_x[te_idx])[:, 1]

    # Scale selected GNN representation using train partition stats only
    tr_raw_pyg = [_select_data_list(train_prep, gnn_arch)[i] for i in tr_idx]
    va_raw_pyg = [_select_data_list(val_prep, gnn_arch)[i] for i in va_idx]
    te_raw_pyg = [_select_data_list(test_prep, gnn_arch)[i] for i in te_idx]

    node_mean, node_std = _fit_node_scaler(tr_raw_pyg)
    train_pyg = _apply_node_scaler(tr_raw_pyg, node_mean, node_std)
    val_pyg = _apply_node_scaler(va_raw_pyg, node_mean, node_std)
    test_pyg = _apply_node_scaler(te_raw_pyg, node_mean, node_std)

    # M3/M4: Selected GNN model (truthfully labelled based on whether head uses tab_x)
    gnn_model = _train_gnn(train_pyg, val_pyg, va_y, app_config.model, device=device, arch=gnn_arch)
    gnn_test_probs = predict_gnn_probs(gnn_model, test_pyg, device=device)

    # M3 true graph-only baseline when primary arch is legacy graphsage_plus_tabular
    true_graph_only_metrics: dict[str, Any] | None = None
    if gnn_arch == "graphsage_legacy":
        pure_gnn = _train_gnn(
            train_pyg,
            val_pyg,
            va_y,
            app_config.model,
            device=device,
            arch="graphsage_graph_only",
        )
        pure_probs = predict_gnn_probs(pure_gnn, test_pyg, device=device)
        true_graph_only_metrics = _evaluate_entry(
            te_y,
            pure_probs,
            te_ring_types,
            te_ring_ids,
            threshold=app_config.model.risk_threshold,
            compute_bootstrap=compute_bootstrap,
        )

    # M5: Hybrid XGBoost using cross-fitted OOF GNN embeddings + early stopping
    if use_oof_stacking:
        train_emb = _compute_oof_embeddings(
            train_pyg, tr_y, tr_ring_ids, app_config.model, device, app_config.data.seed, gnn_arch
        )
    else:
        train_emb = extract_gnn_embeddings(gnn_model, train_pyg, device=device)
    val_emb = extract_gnn_embeddings(gnn_model, val_pyg, device=device)
    test_emb = extract_gnn_embeddings(gnn_model, test_pyg, device=device)

    train_hybrid_x = np.hstack([train_prep.graph_x[tr_idx], train_emb])
    val_hybrid_x = np.hstack([val_prep.graph_x[va_idx], val_emb])
    test_hybrid_x = np.hstack([test_prep.graph_x[te_idx], test_emb])

    hybrid_clf = _build_xgb_classifier(
        tr_y, app_config.model, seed=app_config.data.seed, use_early_stopping=True
    )
    hybrid_best_it = _fit_xgb_with_val(hybrid_clf, train_hybrid_x, tr_y, val_hybrid_x, va_y)

    hybrid_val_raw = hybrid_clf.predict_proba(val_hybrid_x)[:, 1]
    hybrid_test_raw = hybrid_clf.predict_proba(test_hybrid_x)[:, 1]

    # Calibration strictly on validation split; freeze threshold before touching test
    calibrator = fit_calibrator(hybrid_val_raw, va_y, method=app_config.model.calibration_method)
    hybrid_val_cal = calibrator.transform(hybrid_val_raw)
    hybrid_test_cal = calibrator.transform(hybrid_test_raw)

    if app_config.model.alert_budget_per_1k is not None:
        frozen_threshold = select_threshold_for_alert_budget(
            hybrid_val_cal, alerts_per_1k=app_config.model.alert_budget_per_1k
        )
        threshold_source = f"val_budget_{app_config.model.alert_budget_per_1k}_per_1k"
    else:
        frozen_threshold = float(app_config.model.risk_threshold)
        threshold_source = "configured_fixed"

    gnn_report_key = (
        "graphsage_plus_tabular" if gnn_arch == "graphsage_legacy" else f"{gnn_arch}_graph_only"
    )
    models_report: dict[str, Any] = {
        "rule_baseline": _evaluate_entry(
            te_y,
            rule_test_probs,
            te_ring_types,
            te_ring_ids,
            threshold=0.5,
            compute_bootstrap=compute_bootstrap,
        ),
        "tabular_xgboost": _evaluate_entry(
            te_y,
            tab_test_probs,
            te_ring_types,
            te_ring_ids,
            threshold=app_config.model.risk_threshold,
            compute_bootstrap=compute_bootstrap,
        ),
        "graph_features_xgboost": _evaluate_entry(
            te_y,
            gf_test_probs,
            te_ring_types,
            te_ring_ids,
            threshold=app_config.model.risk_threshold,
            compute_bootstrap=compute_bootstrap,
        ),
        "tabular_plus_graph_features_xgboost": _evaluate_entry(
            te_y,
            tgb_test_probs,
            te_ring_types,
            te_ring_ids,
            threshold=app_config.model.risk_threshold,
            compute_bootstrap=compute_bootstrap,
        ),
        gnn_report_key: _evaluate_entry(
            te_y,
            gnn_test_probs,
            te_ring_types,
            te_ring_ids,
            threshold=app_config.model.risk_threshold,
            compute_bootstrap=compute_bootstrap,
        ),
        "gnn_xgboost": _evaluate_entry(
            te_y,
            hybrid_test_cal,
            te_ring_types,
            te_ring_ids,
            threshold=frozen_threshold,
            compute_bootstrap=compute_bootstrap,
        ),
        "gnn_xgboost_uncalibrated": _evaluate_entry(
            te_y,
            hybrid_test_raw,
            te_ring_types,
            te_ring_ids,
            threshold=app_config.model.risk_threshold,
            compute_bootstrap=False,
        ),
    }
    if true_graph_only_metrics is not None:
        models_report["graphsage_graph_only"] = true_graph_only_metrics

    metrics: dict[str, Any] = {
        "seed": app_config.data.seed,
        "data_source": data_source,
        "gnn_arch": gnn_arch,
        "oof_stacking": use_oof_stacking,
        "calibration_status": calibrator.status,
        "threshold_source": threshold_source,
        "frozen_threshold": round(frozen_threshold, 6),
        "best_iterations": {
            "tabular_xgboost": tab_best_it,
            "graph_features_xgboost": gf_best_it,
            "gnn_xgboost": hybrid_best_it,
        },
        "device": str(device),
        "split_sizes": {
            "train": int(len(tr_y)),
            "val": int(len(va_y)),
            "test": int(len(te_y)),
            "train_fraud": int(tr_y.sum()),
            "val_fraud": int(va_y.sum()),
            "test_fraud": int(te_y.sum()),
            "excluded_unknown_labels": int(
                (~train_prep.has_known_label).sum()
                + (~val_prep.has_known_label).sum()
                + (~test_prep.has_known_label).sum()
            ),
        },
        "models": models_report,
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
        gnn_arch=gnn_arch,
        calibrator=calibrator,
        frozen_threshold=frozen_threshold,
        data_source=data_source,
        data_sha256=data_sha,
    )
    return TrainingResult(metrics=metrics, artifact_dir=saved_path)

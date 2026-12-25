"""Causal subgraph preparation, GraphSAGE + XGBoost models, and evaluation."""

from graphguard.models.dataset import PreparedSplit, prepare_causal_splits
from graphguard.models.eval import compute_classification_metrics, evaluate_by_ring_type
from graphguard.models.explainer import explain_transaction
from graphguard.models.gnn import GraphSAGEEncoder, TransactionGNNClassifier
from graphguard.models.pipeline import (
    LoadedArtifacts,
    TrainingResult,
    load_artifacts,
    train_and_evaluate,
)

__all__ = [
    "GraphSAGEEncoder",
    "LoadedArtifacts",
    "PreparedSplit",
    "TrainingResult",
    "TransactionGNNClassifier",
    "compute_classification_metrics",
    "evaluate_by_ring_type",
    "explain_transaction",
    "load_artifacts",
    "prepare_causal_splits",
    "train_and_evaluate",
]

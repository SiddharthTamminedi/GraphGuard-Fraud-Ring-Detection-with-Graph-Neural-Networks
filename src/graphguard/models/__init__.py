"""Causal subgraph preparation, baselines, GNN/XGBoost models, calibration, and provenance."""

from graphguard.models.baselines import RuleBasedScorer
from graphguard.models.dataset import PreparedSplit, prepare_causal_splits
from graphguard.models.eval import (
    ProbabilityCalibrator,
    compute_calibration_metrics,
    compute_classification_metrics,
    compute_ece,
    evaluate_by_ring_type,
    fit_calibrator,
    precision_recall_at_k,
    ring_bootstrap_ci,
    select_threshold_for_alert_budget,
)
from graphguard.models.explainer import (
    compute_hybrid_perturbation_impact,
    explain_transaction,
)
from graphguard.models.gnn import (
    GraphSAGEEncoder,
    HeteroTransactionGNN,
    PureGraphSAGEClassifier,
    RGCNTransactionGNN,
    TransactionGNNClassifier,
)
from graphguard.models.pipeline import (
    LoadedArtifacts,
    TrainingResult,
    extract_gnn_embeddings,
    load_artifacts,
    train_and_evaluate,
)
from graphguard.models.provenance import (
    FEATURE_SCHEMA_VERSION,
    verify_artifact_checksums,
)

__all__ = [
    "FEATURE_SCHEMA_VERSION",
    "GraphSAGEEncoder",
    "HeteroTransactionGNN",
    "LoadedArtifacts",
    "PreparedSplit",
    "ProbabilityCalibrator",
    "PureGraphSAGEClassifier",
    "RGCNTransactionGNN",
    "RuleBasedScorer",
    "TrainingResult",
    "TransactionGNNClassifier",
    "compute_calibration_metrics",
    "compute_classification_metrics",
    "compute_ece",
    "compute_hybrid_perturbation_impact",
    "evaluate_by_ring_type",
    "explain_transaction",
    "extract_gnn_embeddings",
    "fit_calibrator",
    "load_artifacts",
    "precision_recall_at_k",
    "prepare_causal_splits",
    "ring_bootstrap_ci",
    "select_threshold_for_alert_budget",
    "train_and_evaluate",
    "verify_artifact_checksums",
]

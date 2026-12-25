"""Dynamic sliding-window graph store, structural features, and PyG conversion."""

from graphguard.graph.features import (
    NODE_FEATURE_NAMES,
    TABULAR_FEATURE_NAMES,
    TX_GRAPH_FEATURE_NAMES,
    build_node_feature_matrix,
    extract_transaction_features,
)
from graphguard.graph.pyg_converter import EgoPyGData, subgraph_to_pyg
from graphguard.graph.store import EgoSubgraph, GraphStore, InMemorySlidingGraphStore

__all__ = [
    "EgoPyGData",
    "EgoSubgraph",
    "GraphStore",
    "InMemorySlidingGraphStore",
    "NODE_FEATURE_NAMES",
    "TABULAR_FEATURE_NAMES",
    "TX_GRAPH_FEATURE_NAMES",
    "build_node_feature_matrix",
    "extract_transaction_features",
    "subgraph_to_pyg",
]

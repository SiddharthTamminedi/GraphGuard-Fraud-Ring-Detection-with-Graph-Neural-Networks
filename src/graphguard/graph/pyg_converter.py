"""Conversion from bounded EgoSubgraph objects into PyTorch Geometric Data tensors."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch_geometric.data import Data

from graphguard.graph.features import build_node_feature_matrix
from graphguard.graph.store import EgoSubgraph


@dataclass
class EgoPyGData:
    """PyG Data wrapper preserving node ID mappings for scoring and explainability."""

    data: Data
    node_order: list[str]
    node_to_idx: dict[str, int]
    edge_pairs: list[tuple[str, str, str]]
    account_idx: int
    device_idx: int
    counterparty_idx: int


def subgraph_to_pyg(subgraph: EgoSubgraph) -> EgoPyGData:
    """Convert an ``EgoSubgraph`` into a bidirectional PyG ``Data`` object."""
    node_order = list(subgraph.graph.nodes())
    for seed in subgraph.seed_nodes:
        if seed not in subgraph.graph:
            node_order.append(seed)
    node_to_idx = {nid: idx for idx, nid in enumerate(node_order)}

    x_np = build_node_feature_matrix(subgraph, node_order)
    x = torch.from_numpy(x_np)

    src_indices: list[int] = []
    dst_indices: list[int] = []
    edge_pairs: list[tuple[str, str, str]] = []

    for u, v, data in subgraph.graph.edges(data=True):
        ui = node_to_idx[u]
        vi = node_to_idx[v]
        etype = str(data.get("edge_type", "unknown"))
        # Bidirectional edges enable GraphSAGE aggregation across entity types
        src_indices.extend([ui, vi])
        dst_indices.extend([vi, ui])
        edge_pairs.append((u, v, etype))
        edge_pairs.append((v, u, etype))

    if src_indices:
        edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    acc_idx = node_to_idx[subgraph.seed_nodes[0]]
    dev_idx = node_to_idx[subgraph.seed_nodes[1]]
    cp_idx = node_to_idx[subgraph.seed_nodes[2]]

    pyg_data = Data(x=x, edge_index=edge_index)
    return EgoPyGData(
        data=pyg_data,
        node_order=node_order,
        node_to_idx=node_to_idx,
        edge_pairs=edge_pairs,
        account_idx=acc_idx,
        device_idx=dev_idx,
        counterparty_idx=cp_idx,
    )

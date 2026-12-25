"""Subgraph edge saliency and TreeSHAP feature attribution for GraphGuard."""

from __future__ import annotations

import numpy as np
import torch
import xgboost as xgb
from torch_geometric.data import Batch

from graphguard.graph.pyg_converter import EgoPyGData
from graphguard.graph.store import EgoSubgraph
from graphguard.models.pipeline import LoadedArtifacts
from graphguard.schemas import (
    EdgeType,
    EntityType,
    FeatureContribution,
    RingExplanation,
    SubgraphEdge,
    SubgraphNode,
)


def compute_xgb_contributions(
    artifacts: LoadedArtifacts,
    hybrid_row: np.ndarray,
    top_k: int = 6,
) -> list[FeatureContribution]:
    """Compute exact TreeSHAP feature contributions using XGBoost native pred_contribs."""
    row_2d = hybrid_row.reshape(1, -1).astype(np.float32)
    booster = artifacts.xgb_model.get_booster()
    dmat = xgb.DMatrix(row_2d)
    # Shape: (1, num_features + 1); last column is bias term
    contribs = booster.predict(dmat, pred_contribs=True)[0, :-1]

    ranked_indices = np.argsort(np.abs(contribs))[::-1][:top_k]
    results: list[FeatureContribution] = []
    for idx in ranked_indices:
        name = (
            artifacts.hybrid_feature_names[idx]
            if idx < len(artifacts.hybrid_feature_names)
            else f"f_{idx}"
        )
        results.append(
            FeatureContribution(
                feature=name,
                value=round(float(row_2d[0, idx]), 4),
                contribution=round(float(contribs[idx]), 4),
            )
        )
    return results


def compute_subgraph_edge_importance(
    artifacts: LoadedArtifacts,
    pyg_wrapped: EgoPyGData,
    tab_x: np.ndarray,
) -> dict[tuple[str, str, str], float]:
    """Rank subgraph edges by gradient-based GNN node saliency."""
    clone = pyg_wrapped.data.clone()
    mean_t = torch.from_numpy(artifacts.node_mean)
    std_t = torch.from_numpy(artifacts.node_std)
    x_scaled = ((clone.x - mean_t) / std_t).detach().requires_grad_(True)
    clone.x = x_scaled
    clone.acc_idx = torch.tensor([pyg_wrapped.account_idx], dtype=torch.long)
    clone.dev_idx = torch.tensor([pyg_wrapped.device_idx], dtype=torch.long)
    clone.cp_idx = torch.tensor([pyg_wrapped.counterparty_idx], dtype=torch.long)
    clone.tab_x = torch.from_numpy(tab_x).unsqueeze(0)

    batch = Batch.from_data_list([clone])
    artifacts.gnn_model.eval()
    artifacts.gnn_model.zero_grad(set_to_none=True)
    logit = artifacts.gnn_model(batch).sum()
    logit.backward()

    if x_scaled.grad is None:
        node_scores = np.ones(len(pyg_wrapped.node_order), dtype=np.float32)
    else:
        node_scores = (x_scaled.grad.detach() * x_scaled.detach()).abs().sum(dim=-1).numpy()

    max_node = float(node_scores.max()) if len(node_scores) > 0 and node_scores.max() > 0 else 1.0
    norm_nodes = node_scores / max_node

    edge_scores: dict[tuple[str, str, str], float] = {}
    for u, v, etype in pyg_wrapped.edge_pairs:
        ui = pyg_wrapped.node_to_idx[u]
        vi = pyg_wrapped.node_to_idx[v]
        score = float(0.5 * (norm_nodes[ui] + norm_nodes[vi]))
        key = (u, v, etype)
        if key not in edge_scores or score > edge_scores[key]:
            edge_scores[key] = min(max(score, 0.0), 1.0)
    return edge_scores


def explain_transaction(
    artifacts: LoadedArtifacts,
    subgraph: EgoSubgraph,
    pyg_wrapped: EgoPyGData,
    tab_x: np.ndarray,
    hybrid_row: np.ndarray,
    risk_score: float,
    top_k_features: int = 6,
    top_k_edges: int = 12,
) -> RingExplanation:
    """Build a structured explanation combining TreeSHAP features and salient subgraph edges."""
    top_features = compute_xgb_contributions(artifacts, hybrid_row, top_k=top_k_features)
    edge_importance = compute_subgraph_edge_importance(artifacts, pyg_wrapped, tab_x)

    seed_set = set(subgraph.seed_nodes)
    nodes: list[SubgraphNode] = []
    for nid in pyg_wrapped.node_order:
        etype = subgraph.node_types.get(nid, EntityType.ACCOUNT)
        act = subgraph.node_activity.get(nid)
        deg = subgraph.graph.degree(nid) if nid in subgraph.graph else 0
        nodes.append(
            SubgraphNode(
                node_id=nid,
                entity_type=etype,
                degree=deg,
                recent_tx_count=len(act.timestamps) if act else 0,
                is_target=nid in seed_set,
            )
        )

    dedup_edges: dict[tuple[str, str, str], SubgraphEdge] = {}
    for u, v, data in subgraph.graph.edges(data=True):
        etype_str = str(data.get("edge_type", EdgeType.TRANSACTED_AT.value))
        etype = (
            EdgeType(etype_str)
            if etype_str in {e.value for e in EdgeType}
            else EdgeType.TRANSACTED_AT
        )
        imp = edge_importance.get((u, v, etype_str), edge_importance.get((v, u, etype_str), 0.25))
        ts = data.get("timestamp")
        sig = (u, v, etype_str)
        existing = dedup_edges.get(sig)
        if existing is None:
            dedup_edges[sig] = SubgraphEdge(
                source=u,
                target=v,
                edge_type=etype,
                weight=1.0,
                importance=round(float(imp), 4),
                last_seen=ts,
            )
        else:
            existing.weight += 1.0
            if ts is not None and (existing.last_seen is None or ts > existing.last_seen):
                existing.last_seen = ts

    sorted_edges = sorted(
        dedup_edges.values(),
        key=lambda e: (e.importance, e.weight),
        reverse=True,
    )[:top_k_edges]

    top_feat_text = ", ".join(
        f"{fc.feature}={fc.value:g} ({fc.contribution:+.2f})" for fc in top_features[:3]
    )
    top_edge_text = (
        f"; key link {sorted_edges[0].source} -[{sorted_edges[0].edge_type.value}]-> "
        f"{sorted_edges[0].target} (imp={sorted_edges[0].importance:.2f})"
        if sorted_edges
        else ""
    )
    summary = f"Risk score {risk_score:.3f}; top drivers: {top_feat_text}{top_edge_text}"

    return RingExplanation(
        top_features=top_features,
        suspicious_edges=sorted_edges,
        subgraph_nodes=nodes,
        summary=summary,
    )

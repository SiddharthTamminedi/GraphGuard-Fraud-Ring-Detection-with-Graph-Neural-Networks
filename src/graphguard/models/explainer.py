"""Faithful explanations separating final-score TreeSHAP, auxiliary GNN saliency, and facts."""

from __future__ import annotations

import numpy as np
import torch
import xgboost as xgb
from torch_geometric.data import Batch

from graphguard.graph.features import TX_GRAPH_FEATURE_NAMES
from graphguard.graph.pyg_converter import HETERO_NODE_TYPES, EgoHeteroPyGData, EgoPyGData
from graphguard.graph.store import EgoSubgraph
from graphguard.models.pipeline import LoadedArtifacts
from graphguard.schemas import (
    CounterEvidenceItem,
    EdgeType,
    EntityType,
    EvidenceItem,
    FeatureContribution,
    RingExplanation,
    SubgraphEdge,
    SubgraphNode,
    TransactionEvent,
)

_ENGINEERED_COUNT = len(TX_GRAPH_FEATURE_NAMES)


def compute_xgb_contributions(
    artifacts: LoadedArtifacts,
    hybrid_row: np.ndarray,
    top_k: int = 6,
) -> list[FeatureContribution]:
    """Compute exact TreeSHAP feature contributions for the final deployed XGBoost score."""
    row_2d = hybrid_row.reshape(1, -1).astype(np.float32)
    booster = artifacts.xgb_model.get_booster()
    dmat = xgb.DMatrix(row_2d)
    contribs = booster.predict(dmat, pred_contribs=True)[0, :-1]

    ranked_indices = np.argsort(np.abs(contribs))[::-1][:top_k]
    results: list[FeatureContribution] = []
    for idx in ranked_indices:
        name = (
            artifacts.hybrid_feature_names[idx]
            if idx < len(artifacts.hybrid_feature_names)
            else f"f_{idx}"
        )
        source = (
            "final_xgb_shap_engineered" if idx < _ENGINEERED_COUNT else "final_xgb_shap_gnn_emb"
        )
        results.append(
            FeatureContribution(
                feature=name,
                value=round(float(row_2d[0, idx]), 4),
                contribution=round(float(contribs[idx]), 4),
                source=source,
            )
        )
    return results


def compute_hybrid_perturbation_impact(
    artifacts: LoadedArtifacts,
    hybrid_row: np.ndarray,
    features_to_zero: tuple[str, ...] = (
        "dev_shared_accounts",
        "shared_device_2hop_accounts",
        "directed_transfer_cycle_count",
        "acc_tx_1h",
        "dev_tx_1h",
    ),
) -> dict[str, float]:
    """Measure actual probability delta on the final XGBoost model when ablating a feature."""
    base_prob = float(artifacts.xgb_model.predict_proba(hybrid_row.reshape(1, -1))[0, 1])
    name_to_idx = {n: i for i, n in enumerate(artifacts.hybrid_feature_names)}
    impacts: dict[str, float] = {}
    for fname in features_to_zero:
        idx = name_to_idx.get(fname)
        if idx is None or idx >= len(hybrid_row):
            continue
        perturbed = hybrid_row.copy()
        perturbed[idx] = 0.0
        new_prob = float(artifacts.xgb_model.predict_proba(perturbed.reshape(1, -1))[0, 1])
        impacts[fname] = round(base_prob - new_prob, 5)
    return impacts


def compute_subgraph_edge_importance(
    artifacts: LoadedArtifacts,
    pyg_wrapped: EgoPyGData,
    tab_x: np.ndarray,
) -> dict[tuple[str, str, str], float]:
    """Rank subgraph edges using auxiliary GNN encoder saliency.

    NOTE: This explains the auxiliary GNN classifier, NOT the exact deployed XGBoost stack.
    """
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


def compute_hetero_edge_importance(
    artifacts: LoadedArtifacts,
    hetero_wrapped: EgoHeteroPyGData,
    tab_x: np.ndarray,
) -> dict[tuple[str, str, str], float]:
    """Rank heterogeneous edges via auxiliary HeteroGNN input-gradient saliency."""
    clone = hetero_wrapped.data.clone()
    mean_t = torch.from_numpy(artifacts.node_mean)
    std_t = torch.from_numpy(artifacts.node_std)
    tracked: dict[str, torch.Tensor] = {}
    for nt in HETERO_NODE_TYPES:
        if clone[nt].x.numel() > 0:
            x_s = ((clone[nt].x - mean_t) / std_t).detach().requires_grad_(True)
            clone[nt].x = x_s
            tracked[nt] = x_s
    clone.acc_idx = torch.tensor([hetero_wrapped.account_idx], dtype=torch.long)
    clone.dev_idx = torch.tensor([hetero_wrapped.device_idx], dtype=torch.long)
    clone.cp_idx = torch.tensor([hetero_wrapped.counterparty_idx], dtype=torch.long)
    clone.cp_is_account = torch.tensor([1 if hetero_wrapped.cp_is_account else 0], dtype=torch.long)
    clone.tab_x = torch.from_numpy(tab_x).unsqueeze(0)

    batch = Batch.from_data_list([clone])
    artifacts.gnn_model.eval()
    artifacts.gnn_model.zero_grad(set_to_none=True)
    logit = artifacts.gnn_model(batch).sum()
    logit.backward()

    node_score_by_id: dict[str, float] = {}
    raw_max = 0.0
    for nt, tensor in tracked.items():
        if tensor.grad is not None:
            sc = (tensor.grad.detach() * tensor.detach()).abs().sum(dim=-1).numpy()
            for i, nid in enumerate(hetero_wrapped.node_order_by_type[nt]):
                val = float(sc[i])
                node_score_by_id[nid] = val
                raw_max = max(raw_max, val)
    denom = raw_max if raw_max > 0 else 1.0
    norm_scores = {nid: val / denom for nid, val in node_score_by_id.items()}

    edge_map = {
        "uses_device": EdgeType.USED_DEVICE.value,
        "used_by": EdgeType.USED_DEVICE.value,
        "transfers_to": EdgeType.TRANSFERRED_TO.value,
        "receives_from": EdgeType.TRANSFERRED_TO.value,
        "transacts_at": EdgeType.TRANSACTED_AT.value,
        "transacted_by": EdgeType.TRANSACTED_AT.value,
    }
    edge_scores: dict[tuple[str, str, str], float] = {}
    for (_src_t, rel, _dst_t), pairs in hetero_wrapped.edge_pairs_by_type.items():
        etype = edge_map.get(rel, EdgeType.TRANSACTED_AT.value)
        for u, v in pairs:
            score = min(max(0.5 * (norm_scores.get(u, 0.0) + norm_scores.get(v, 0.0)), 0.0), 1.0)
            key = (u, v, etype)
            if key not in edge_scores or score > edge_scores[key]:
                edge_scores[key] = score
    return edge_scores


def _build_evidence_and_counter_evidence(
    subgraph: EgoSubgraph,
    event: TransactionEvent | None,
    max_evidence: int = 12,
) -> tuple[list[EvidenceItem], list[CounterEvidenceItem], list[str]]:
    evidence: list[EvidenceItem] = []
    edges_sorted = sorted(
        subgraph.graph.edges(data=True),
        key=lambda item: item[2].get("timestamp") or subgraph.reference_time,
        reverse=True,
    )
    for u, v, data in edges_sorted[:max_evidence]:
        ts = data.get("timestamp") or subgraph.reference_time
        evidence.append(
            EvidenceItem(
                transaction_id=str(data.get("transaction_id", "unknown")),
                timestamp=ts,
                relation=str(data.get("edge_type", "unknown")),
                source_id=u,
                target_id=v,
                amount=float(data.get("amount", 0.0)),
                currency=str(data.get("currency", "UNK")),
                event_type=str(data.get("event_type", "unknown")),
            )
        )

    counter: list[CounterEvidenceItem] = []
    missing_fields = event.missing_identity_fields() if event is not None else []
    if subgraph.device_node is None:
        if "device_id" not in missing_fields:
            missing_fields.append("device_id")
        counter.append(
            CounterEvidenceItem(
                code="missing_device_id",
                description="Device identifier is absent; shared-device evidence unavailable.",
                severity="warning",
            )
        )
    if subgraph.truncated_neighbor_count > 0:
        counter.append(
            CounterEvidenceItem(
                code="truncated_graph_context",
                description=(
                    f"{subgraph.truncated_neighbor_count} incident edges were omitted due to "
                    "max_neighbors_per_hop cap; relevant links may be hidden."
                ),
                severity="warning",
            )
        )
    cp_node = subgraph.counterparty_node
    if cp_node is not None and cp_node in subgraph.graph and subgraph.graph.degree(cp_node) >= 15:
        counter.append(
            CounterEvidenceItem(
                code="high_degree_counterparty",
                description=(
                    f"Counterparty {cp_node} has degree {subgraph.graph.degree(cp_node)}; "
                    "may represent a legitimate hub merchant or processor."
                ),
                severity="info",
            )
        )
    for nid, act in subgraph.node_activity.items():
        if nid in subgraph.seed_nodes and act.has_mixed_currency:
            counter.append(
                CounterEvidenceItem(
                    code="mixed_currency_history",
                    description=f"{nid} has mixed/unknown currencies; raw amount totals withheld.",
                    severity="warning",
                )
            )
            break
    if subgraph.cold_start_entities:
        counter.append(
            CounterEvidenceItem(
                code="cold_start_entities",
                description=(
                    f"{len(subgraph.cold_start_entities)} entities had no prior history "
                    "in the active window."
                ),
                severity="info",
            )
        )
    return evidence, counter, missing_fields


def explain_transaction(
    artifacts: LoadedArtifacts,
    subgraph: EgoSubgraph,
    pyg_wrapped: EgoPyGData | EgoHeteroPyGData,
    tab_x: np.ndarray,
    hybrid_row: np.ndarray,
    risk_score: float,
    top_k_features: int = 6,
    top_k_edges: int = 12,
    event: TransactionEvent | None = None,
) -> RingExplanation:
    """Build a faithful structured explanation distinguishing final-score SHAP and aux saliency."""
    top_features = compute_xgb_contributions(artifacts, hybrid_row, top_k=top_k_features)

    if isinstance(pyg_wrapped, EgoHeteroPyGData):
        edge_importance = compute_hetero_edge_importance(artifacts, pyg_wrapped, tab_x)
        node_order = [
            nid for nt in HETERO_NODE_TYPES for nid in pyg_wrapped.node_order_by_type.get(nt, [])
        ]
    else:
        edge_importance = compute_subgraph_edge_importance(artifacts, pyg_wrapped, tab_x)
        node_order = pyg_wrapped.node_order

    seed_set = set(subgraph.seed_nodes)
    nodes: list[SubgraphNode] = []
    for nid in node_order:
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

    evidence, counter_evidence, missing_fields = _build_evidence_and_counter_evidence(
        subgraph, event
    )

    top_feat_text = ", ".join(
        f"{fc.feature}={fc.value:g} ({fc.contribution:+.2f})" for fc in top_features[:3]
    )
    top_edge_text = (
        f"; auxiliary GNN salient link {sorted_edges[0].source} "
        f"-[{sorted_edges[0].edge_type.value}]-> {sorted_edges[0].target} "
        f"(imp={sorted_edges[0].importance:.2f})"
        if sorted_edges
        else ""
    )
    summary = (
        f"Risk score {risk_score:.3f} (contributions to final model score, not causal proof): "
        f"{top_feat_text}{top_edge_text}"
    )

    return RingExplanation(
        top_features=top_features,
        suspicious_edges=sorted_edges,
        subgraph_nodes=nodes,
        edge_saliency_source=f"auxiliary_{artifacts.gnn_arch}",
        evidence_records=evidence,
        counter_evidence=counter_evidence,
        missing_fields=missing_fields,
        truncated_neighbors=subgraph.truncated_neighbor_count,
        summary=summary,
    )

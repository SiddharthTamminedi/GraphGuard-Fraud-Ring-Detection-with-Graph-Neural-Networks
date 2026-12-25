"""Inductive node features and structural transaction graph features."""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import networkx as nx
import numpy as np

from graphguard.graph.store import EgoSubgraph, NodeActivity
from graphguard.schemas import ChannelType, EdgeType, EntityType, TransactionEvent

NODE_FEATURE_NAMES: tuple[str, ...] = (
    "is_account",
    "is_merchant",
    "is_device",
    "log_degree",
    "log_unique_neighbors",
    "log_tx_count_window",
    "log_total_amount_window",
    "log_tx_count_1h",
    "mean_log_amount",
)

TABULAR_FEATURE_NAMES: tuple[str, ...] = (
    "log_amount",
    "hour_sin",
    "hour_cos",
    "is_p2p",
    "is_ecommerce",
    "is_card_present",
    "is_mobile_app",
)

GRAPH_STRUCTURAL_FEATURE_NAMES: tuple[str, ...] = (
    "acc_degree",
    "acc_unique_devices",
    "acc_unique_counterparties",
    "acc_tx_1h",
    "acc_tx_24h",
    "acc_amount_ratio",
    "dev_degree",
    "dev_shared_accounts",
    "dev_tx_1h",
    "cp_degree",
    "cp_unique_accounts",
    "cp_tx_1h",
    "shared_device_2hop_accounts",
    "local_cycle_3_4_count",
    "subgraph_nodes",
    "subgraph_edges",
    "subgraph_density",
)

TX_GRAPH_FEATURE_NAMES: tuple[str, ...] = TABULAR_FEATURE_NAMES + GRAPH_STRUCTURAL_FEATURE_NAMES


def _count_since(
    timestamps: list[datetime] | tuple[datetime, ...] | object, cutoff: datetime
) -> int:
    count = 0
    for ts in reversed(list(timestamps)):  # type: ignore[arg-type]
        if ts >= cutoff:
            count += 1
        else:
            break
    return count


def build_node_feature_matrix(
    subgraph: EgoSubgraph,
    node_order: list[str],
) -> np.ndarray:
    """Compute inductive feature vectors for each node in ``node_order``."""
    g = subgraph.graph
    one_hour_ago = subgraph.reference_time - timedelta(hours=1)
    feats = np.zeros((len(node_order), len(NODE_FEATURE_NAMES)), dtype=np.float32)

    for idx, node_id in enumerate(node_order):
        etype = subgraph.node_types.get(node_id, EntityType.ACCOUNT)
        act: NodeActivity | None = subgraph.node_activity.get(node_id)

        degree = g.degree(node_id) if node_id in g else 0
        neighbors = (
            set(g.successors(node_id)) | set(g.predecessors(node_id)) if node_id in g else set()
        )
        tx_count = len(act.timestamps) if act else 0
        total_amt = act.total_amount if act else 0.0
        tx_1h = _count_since(act.timestamps, one_hour_ago) if act else 0
        mean_amt = (total_amt / tx_count) if tx_count > 0 else 0.0

        feats[idx, 0] = 1.0 if etype == EntityType.ACCOUNT else 0.0
        feats[idx, 1] = 1.0 if etype == EntityType.MERCHANT else 0.0
        feats[idx, 2] = 1.0 if etype == EntityType.DEVICE else 0.0
        feats[idx, 3] = math.log1p(degree)
        feats[idx, 4] = math.log1p(len(neighbors))
        feats[idx, 5] = math.log1p(tx_count)
        feats[idx, 6] = math.log1p(total_amt)
        feats[idx, 7] = math.log1p(tx_1h)
        feats[idx, 8] = math.log1p(mean_amt)

    return feats


def _neighbors_by_type(
    subgraph: EgoSubgraph,
    node_id: str,
    target_type: EntityType,
) -> set[str]:
    if node_id not in subgraph.graph:
        return set()
    neighbors = set(subgraph.graph.successors(node_id)) | set(subgraph.graph.predecessors(node_id))
    return {n for n in neighbors if subgraph.node_types.get(n) == target_type}


def _count_short_cycles(
    g: nx.MultiDiGraph,
    src: str,
    dst: str,
) -> int:
    """Count triangles and 4-cycles involving ``src`` and ``dst`` in the undirected view."""
    if src not in g or dst not in g:
        return 0
    ug = nx.Graph(g)
    src_nbrs = set(ug.neighbors(src)) - {dst}
    dst_nbrs = set(ug.neighbors(dst)) - {src}
    triangles = len(src_nbrs & dst_nbrs)

    # 4-cycles: paths src - u - v - dst where u in src_nbrs, v in dst_nbrs
    four_cycles = 0
    for u in src_nbrs:
        u_nbrs = set(ug.neighbors(u))
        four_cycles += len((u_nbrs & dst_nbrs) - {src, dst, u})
    return triangles + four_cycles


def extract_tabular_features(event: TransactionEvent) -> np.ndarray:
    """Extract single-transaction tabular features (for baseline comparison and fusion)."""
    hour = event.timestamp.hour + event.timestamp.minute / 60.0
    angle = 2.0 * math.pi * hour / 24.0
    return np.array(
        [
            math.log1p(event.amount),
            math.sin(angle),
            math.cos(angle),
            1.0 if event.channel == ChannelType.P2P_TRANSFER else 0.0,
            1.0 if event.channel == ChannelType.ECOMMERCE else 0.0,
            1.0 if event.channel == ChannelType.CARD_PRESENT else 0.0,
            1.0 if event.channel == ChannelType.MOBILE_APP else 0.0,
        ],
        dtype=np.float32,
    )


def extract_transaction_features(
    event: TransactionEvent,
    subgraph: EgoSubgraph,
) -> np.ndarray:
    """Extract combined tabular + structural graph features for a transaction."""
    tabular = extract_tabular_features(event)
    acc_node, dev_node, cp_node = subgraph.seed_nodes[:3]
    g = subgraph.graph
    one_h = subgraph.reference_time - timedelta(hours=1)
    one_d = subgraph.reference_time - timedelta(hours=24)

    acc_act = subgraph.node_activity.get(acc_node)
    dev_act = subgraph.node_activity.get(dev_node)
    cp_act = subgraph.node_activity.get(cp_node)

    acc_tx_count = len(acc_act.timestamps) if acc_act else 0
    acc_mean_amt = (acc_act.total_amount / acc_tx_count) if acc_tx_count > 0 else event.amount
    acc_amount_ratio = event.amount / max(acc_mean_amt, 1.0)

    acc_devices = _neighbors_by_type(subgraph, acc_node, EntityType.DEVICE)
    acc_merchants = _neighbors_by_type(subgraph, acc_node, EntityType.MERCHANT)
    acc_accounts = _neighbors_by_type(subgraph, acc_node, EntityType.ACCOUNT)
    dev_accounts = _neighbors_by_type(subgraph, dev_node, EntityType.ACCOUNT)
    cp_accounts = _neighbors_by_type(subgraph, cp_node, EntityType.ACCOUNT)

    # 2-hop accounts sharing any device with this account
    shared_2hop: set[str] = set()
    for d in acc_devices | {dev_node}:
        shared_2hop |= _neighbors_by_type(subgraph, d, EntityType.ACCOUNT)
    shared_2hop.discard(acc_node)

    # Count explicit account-to-account P2P cycles + bipartite device/merchant cycles
    cycle_count = _count_short_cycles(g, acc_node, cp_node)
    # Add account-to-account directed cycle indicator for mule chains
    if cp_node in acc_accounts and any(
        d.get("edge_type") == EdgeType.TRANSFERRED_TO.value
        for _, _, d in g.edges(keys=False, data=True)
    ):
        cycle_count += len(shared_2hop & acc_accounts)

    n_nodes = g.number_of_nodes()
    n_edges = g.number_of_edges()
    max_possible = max(n_nodes * (n_nodes - 1), 1)
    density = n_edges / max_possible

    structural = np.array(
        [
            float(g.degree(acc_node) if acc_node in g else 0),
            float(len(acc_devices)),
            float(len(acc_merchants) + len(acc_accounts)),
            float(_count_since(acc_act.timestamps, one_h) if acc_act else 0),
            float(_count_since(acc_act.timestamps, one_d) if acc_act else 0),
            float(min(acc_amount_ratio, 20.0)),
            float(g.degree(dev_node) if dev_node in g else 0),
            float(len(dev_accounts)),
            float(_count_since(dev_act.timestamps, one_h) if dev_act else 0),
            float(g.degree(cp_node) if cp_node in g else 0),
            float(len(cp_accounts)),
            float(_count_since(cp_act.timestamps, one_h) if cp_act else 0),
            float(len(shared_2hop)),
            float(cycle_count),
            float(n_nodes),
            float(n_edges),
            float(density),
        ],
        dtype=np.float32,
    )
    return np.concatenate([tabular, structural], axis=0)

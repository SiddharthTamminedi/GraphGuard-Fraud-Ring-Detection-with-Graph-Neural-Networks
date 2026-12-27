"""Inductive node features, role/currency-aware stats, and directed temporal motif features."""

from __future__ import annotations

import bisect
import math
from datetime import datetime, timedelta

import networkx as nx
import numpy as np

from graphguard.graph.store import EgoSubgraph, NodeActivity
from graphguard.schemas import ChannelType, EdgeType, EntityType, EventType, TransactionEvent

_REVERSAL_EVENTS = frozenset({EventType.REFUND, EventType.REVERSAL, EventType.CHARGEBACK})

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
    "log_in_degree",
    "log_out_degree",
)

TABULAR_FEATURE_NAMES: tuple[str, ...] = (
    "log_amount",
    "hour_sin",
    "hour_cos",
    "is_p2p",
    "is_ecommerce",
    "is_card_present",
    "is_mobile_app",
    "is_channel_unknown",
    "is_refund_or_reversal",
)

CHANNEL_FEATURE_INDICES: tuple[int, ...] = (3, 4, 5, 6, 7)
TEMPORAL_TABULAR_INDICES: tuple[int, ...] = (1, 2)

GRAPH_STRUCTURAL_FEATURE_NAMES: tuple[str, ...] = (
    "acc_degree",
    "acc_unique_devices",
    "acc_unique_counterparties",
    "acc_tx_1h",
    "acc_tx_24h",
    "acc_amount_ratio",
    "acc_outflow_24h_log",
    "acc_inflow_24h_log",
    "acc_pass_through_ratio",
    "dev_degree",
    "dev_shared_accounts",
    "dev_tx_1h",
    "cp_degree",
    "cp_unique_accounts",
    "cp_tx_1h",
    "shared_device_2hop_accounts",
    "undirected_short_cycle_count",
    "directed_transfer_cycle_count",
    "directed_temporal_mule_cycle_count",
    "subgraph_nodes",
    "subgraph_edges",
    "simple_directed_density",
    "parallel_edge_ratio",
    "has_device_id",
    "is_mixed_currency",
    "truncated_neighbors",
)

DEVICE_STRUCTURAL_FEATURE_NAMES: frozenset[str] = frozenset(
    {
        "acc_unique_devices",
        "dev_degree",
        "dev_shared_accounts",
        "dev_tx_1h",
        "shared_device_2hop_accounts",
        "has_device_id",
    }
)

TX_GRAPH_FEATURE_NAMES: tuple[str, ...] = TABULAR_FEATURE_NAMES + GRAPH_STRUCTURAL_FEATURE_NAMES


def _count_since(timestamps: list[datetime], cutoff: datetime) -> int:
    """Count events with ``timestamp >= cutoff`` using binary search on sorted list."""
    if not timestamps:
        return 0
    pos = bisect.bisect_left(timestamps, cutoff)
    return len(timestamps) - pos


def _role_sum_since(
    act: NodeActivity | None,
    cutoff: datetime,
    role: str,
) -> tuple[float, bool]:
    """Return ``(magnitude_sum, mixed_currency_flag)`` for a specific role since cutoff."""
    if act is None or not act.timestamps:
        return 0.0, False
    pos = bisect.bisect_left(act.timestamps, cutoff)
    total = 0.0
    currencies: set[str] = set()
    for i in range(pos, len(act.timestamps)):
        if act.roles[i] == role:
            total += abs(act.amounts[i])
            currencies.add(act.currencies[i])
    return total, len(currencies) > 1


def build_node_feature_matrix(
    subgraph: EgoSubgraph,
    node_order: list[str],
) -> np.ndarray:
    """Compute inductive role- and direction-aware feature vectors for ``node_order``."""
    g = subgraph.graph
    one_hour_ago = subgraph.reference_time - timedelta(hours=1)
    feats = np.zeros((len(node_order), len(NODE_FEATURE_NAMES)), dtype=np.float32)

    for idx, node_id in enumerate(node_order):
        etype = subgraph.node_types.get(node_id, EntityType.ACCOUNT)
        act: NodeActivity | None = subgraph.node_activity.get(node_id)

        degree = g.degree(node_id) if node_id in g else 0
        in_deg = g.in_degree(node_id) if node_id in g else 0
        out_deg = g.out_degree(node_id) if node_id in g else 0
        neighbors = (
            set(g.successors(node_id)) | set(g.predecessors(node_id)) if node_id in g else set()
        )
        tx_count = len(act.timestamps) if act else 0
        # Avoid mixing incompatible currencies into a raw magnitude feature
        if act is None or act.has_mixed_currency:
            total_amt = 0.0
            mean_amt = 0.0
        else:
            total_amt = act.total_amount
            mean_amt = (total_amt / tx_count) if tx_count > 0 else 0.0
        tx_1h = _count_since(act.timestamps, one_hour_ago) if act else 0

        feats[idx, 0] = 1.0 if etype == EntityType.ACCOUNT else 0.0
        feats[idx, 1] = 1.0 if etype == EntityType.MERCHANT else 0.0
        feats[idx, 2] = 1.0 if etype == EntityType.DEVICE else 0.0
        feats[idx, 3] = math.log1p(degree)
        feats[idx, 4] = math.log1p(len(neighbors))
        feats[idx, 5] = math.log1p(tx_count)
        feats[idx, 6] = math.log1p(total_amt)
        feats[idx, 7] = math.log1p(tx_1h)
        feats[idx, 8] = math.log1p(mean_amt)
        feats[idx, 9] = math.log1p(in_deg)
        feats[idx, 10] = math.log1p(out_deg)

    return feats


def _neighbors_by_type(
    subgraph: EgoSubgraph,
    node_id: str | None,
    target_type: EntityType,
) -> set[str]:
    if node_id is None or node_id not in subgraph.graph:
        return set()
    neighbors = set(subgraph.graph.successors(node_id)) | set(subgraph.graph.predecessors(node_id))
    return {n for n in neighbors if subgraph.node_types.get(n) == target_type}


def count_undirected_short_cycles(
    g: nx.MultiDiGraph,
    src: str,
    dst: str,
) -> int:
    """Count undirected triangles and 4-cycles involving ``src`` and ``dst``.

    NOTE: This is an undirected topological feature only, NOT a directed mule cycle.
    """
    if src not in g or dst not in g:
        return 0
    ug = nx.Graph(g)
    src_nbrs = set(ug.neighbors(src)) - {dst}
    dst_nbrs = set(ug.neighbors(dst)) - {src}
    triangles = len(src_nbrs & dst_nbrs)

    four_cycles = 0
    for u in src_nbrs:
        u_nbrs = set(ug.neighbors(u))
        four_cycles += len((u_nbrs & dst_nbrs) - {src, dst, u})
    return triangles + four_cycles


def count_directed_transfer_cycles(
    g: nx.MultiDiGraph,
    src: str,
    dst: str,
    *,
    max_path_len: int = 5,
    strict_time_order: bool = False,
    reference_time: datetime | None = None,
) -> int:
    """Count true directed ``TRANSFERRED_TO`` cycles closing ``src -> dst -> ... -> src``.

    When ``strict_time_order=True``, requires non-decreasing transfer timestamps along
    the path from ``dst`` back to ``src`` (and ``<= reference_time`` if supplied).
    """
    if src not in g or dst not in g or src == dst:
        return 0

    adj: dict[str, list[tuple[str, datetime | None]]] = {}
    for u, v, data in g.edges(data=True):
        if data.get("edge_type") == EdgeType.TRANSFERRED_TO.value and u != v:
            ts = data.get("timestamp")
            if (
                strict_time_order
                and reference_time is not None
                and ts is not None
                and ts > reference_time
            ):
                continue
            adj.setdefault(u, []).append((v, ts))

    if dst not in adj:
        return 0

    cycles = 0
    seen_paths: set[tuple[str, ...]] = set()
    # Iterative bounded DFS avoiding recursion depth issues (max_path_len <= 5)
    path_stack: list[tuple[tuple[str, ...], datetime | None]] = [((src, dst), None)]
    max_nodes = max_path_len + 1

    while path_stack:
        path, prev_ts = path_stack.pop()
        curr = path[-1]
        if len(path) > max_nodes:
            continue
        for nxt, edge_ts in adj.get(curr, []):
            if (
                strict_time_order
                and prev_ts is not None
                and edge_ts is not None
                and edge_ts < prev_ts
            ):
                continue
            if nxt == src and len(path) >= 2:
                # Found directed cycle path -> src
                sig = path + (src,)
                if sig not in seen_paths:
                    seen_paths.add(sig)
                    cycles += 1
                    if cycles >= 50:
                        return cycles
            elif nxt not in path and len(path) < max_nodes:
                path_stack.append((path + (nxt,), edge_ts))

    return cycles


def extract_tabular_features(event: TransactionEvent) -> np.ndarray:
    """Extract single-transaction tabular attributes (baseline comparison and fusion)."""
    hour = event.timestamp.hour + event.timestamp.minute / 60.0
    angle = 2.0 * math.pi * hour / 24.0
    return np.array(
        [
            math.log1p(abs(event.amount)),
            math.sin(angle),
            math.cos(angle),
            1.0 if event.channel == ChannelType.P2P_TRANSFER else 0.0,
            1.0 if event.channel == ChannelType.ECOMMERCE else 0.0,
            1.0 if event.channel == ChannelType.CARD_PRESENT else 0.0,
            1.0 if event.channel == ChannelType.MOBILE_APP else 0.0,
            1.0 if event.channel == ChannelType.UNKNOWN else 0.0,
            1.0 if event.event_type in _REVERSAL_EVENTS else 0.0,
        ],
        dtype=np.float32,
    )


def extract_transaction_features(
    event: TransactionEvent,
    subgraph: EgoSubgraph,
) -> np.ndarray:
    """Extract combined tabular + role-aware, directed-motif structural graph features."""
    tabular = extract_tabular_features(event)
    acc_node = subgraph.account_node or subgraph.seed_nodes[0]
    dev_node = subgraph.device_node
    cp_node = subgraph.counterparty_node
    g = subgraph.graph
    one_h = subgraph.reference_time - timedelta(hours=1)
    one_d = subgraph.reference_time - timedelta(hours=24)

    acc_act = subgraph.node_activity.get(acc_node)
    dev_act = subgraph.node_activity.get(dev_node) if dev_node is not None else None
    cp_act = subgraph.node_activity.get(cp_node) if cp_node is not None else None

    acc_tx_count = len(acc_act.timestamps) if acc_act else 0
    is_mixed_currency = bool(
        (acc_act and acc_act.has_mixed_currency)
        or (cp_act and cp_act.has_mixed_currency)
        or event.currency == "UNK"
    )
    if acc_act and acc_tx_count > 0 and not acc_act.has_mixed_currency:
        acc_mean_amt = acc_act.total_amount / acc_tx_count
        acc_amount_ratio = abs(event.amount) / max(acc_mean_amt, 1.0)
    else:
        acc_amount_ratio = 1.0

    outflow_24h, out_mixed = _role_sum_since(acc_act, one_d, "sender")
    inflow_24h, in_mixed = _role_sum_since(acc_act, one_d, "receiver")
    if out_mixed or in_mixed or (acc_act and acc_act.has_mixed_currency):
        pass_through_ratio = 0.0
        outflow_24h_feat = 0.0
        inflow_24h_feat = 0.0
    else:
        pass_through_ratio = (
            min(inflow_24h, outflow_24h) / max(inflow_24h, outflow_24h, 1.0)
            if (inflow_24h > 0.0 and outflow_24h > 0.0)
            else 0.0
        )
        outflow_24h_feat = math.log1p(outflow_24h)
        inflow_24h_feat = math.log1p(inflow_24h)

    acc_devices = _neighbors_by_type(subgraph, acc_node, EntityType.DEVICE)
    acc_merchants = _neighbors_by_type(subgraph, acc_node, EntityType.MERCHANT)
    acc_accounts = _neighbors_by_type(subgraph, acc_node, EntityType.ACCOUNT)
    dev_accounts = _neighbors_by_type(subgraph, dev_node, EntityType.ACCOUNT)
    cp_accounts = _neighbors_by_type(subgraph, cp_node, EntityType.ACCOUNT)

    # 2-hop accounts sharing any observed device with this account
    shared_2hop: set[str] = set()
    device_seeds = set(acc_devices)
    if dev_node is not None:
        device_seeds.add(dev_node)
    for d in device_seeds:
        shared_2hop |= _neighbors_by_type(subgraph, d, EntityType.ACCOUNT)
    shared_2hop.discard(acc_node)

    undir_cycles = count_undirected_short_cycles(g, acc_node, cp_node) if cp_node is not None else 0
    if cp_node is not None and event.target_account_id is not None:
        dir_cycles = count_directed_transfer_cycles(
            g, acc_node, cp_node, max_path_len=5, strict_time_order=False
        )
        # Note: for a closing edge A(k-1)->A0 occurring at reference_time, earlier hops
        # along A0->A1->...->A(k-1) must be non-decreasing in event time.
        dir_temp_cycles = count_directed_transfer_cycles(
            g,
            acc_node,
            cp_node,
            max_path_len=5,
            strict_time_order=True,
            reference_time=subgraph.reference_time,
        )
    else:
        dir_cycles = 0
        dir_temp_cycles = 0

    n_nodes = g.number_of_nodes()
    n_edges = g.number_of_edges()
    simple_edges = nx.DiGraph(g).number_of_edges() if n_nodes > 0 else 0
    max_simple_directed = max(n_nodes * (n_nodes - 1), 1)
    simple_directed_density = min(simple_edges / max_simple_directed, 1.0)
    parallel_edge_ratio = max(n_edges - simple_edges, 0) / max(n_edges, 1)

    structural = np.array(
        [
            float(g.degree(acc_node) if acc_node in g else 0),
            float(len(acc_devices)),
            float(len(acc_merchants) + len(acc_accounts)),
            float(_count_since(acc_act.timestamps, one_h) if acc_act else 0),
            float(_count_since(acc_act.timestamps, one_d) if acc_act else 0),
            float(min(acc_amount_ratio, 20.0)),
            float(outflow_24h_feat),
            float(inflow_24h_feat),
            float(pass_through_ratio),
            float(g.degree(dev_node) if (dev_node is not None and dev_node in g) else 0),
            float(len(dev_accounts)),
            float(_count_since(dev_act.timestamps, one_h) if dev_act else 0),
            float(g.degree(cp_node) if (cp_node is not None and cp_node in g) else 0),
            float(len(cp_accounts)),
            float(_count_since(cp_act.timestamps, one_h) if cp_act else 0),
            float(len(shared_2hop)),
            float(undir_cycles),
            float(dir_cycles),
            float(dir_temp_cycles),
            float(n_nodes),
            float(n_edges),
            float(simple_directed_density),
            float(parallel_edge_ratio),
            1.0 if dev_node is not None else 0.0,
            1.0 if is_mixed_currency else 0.0,
            float(subgraph.truncated_neighbor_count),
        ],
        dtype=np.float32,
    )
    return np.concatenate([tabular, structural], axis=0)

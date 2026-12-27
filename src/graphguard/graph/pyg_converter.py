"""Converters from EgoSubgraph to homogeneous, directed-typed, and HeteroData PyG tensors."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import torch
from torch_geometric.data import Data, HeteroData

from graphguard.graph.features import NODE_FEATURE_NAMES, build_node_feature_matrix
from graphguard.graph.store import EgoSubgraph
from graphguard.schemas import EdgeType, EntityType

EDGE_TYPE_TO_ID: dict[str, int] = {
    EdgeType.USED_DEVICE.value: 0,
    EdgeType.TRANSACTED_AT.value: 1,
    EdgeType.TRANSFERRED_TO.value: 2,
}
NUM_DIRECTED_RELATIONS = len(EDGE_TYPE_TO_ID)
EDGE_ATTR_DIM = 4  # [log1p(|amount|), delta_hours_norm, is_negative_amount, is_current_event]

HETERO_NODE_TYPES: tuple[str, ...] = (
    EntityType.ACCOUNT.value,
    EntityType.DEVICE.value,
    EntityType.MERCHANT.value,
)
HETERO_EDGE_TYPES: tuple[tuple[str, str, str], ...] = (
    ("account", "uses_device", "device"),
    ("device", "used_by", "account"),
    ("account", "transfers_to", "account"),
    ("account", "receives_from", "account"),
    ("account", "transacts_at", "merchant"),
    ("merchant", "transacted_by", "account"),
)


def _edge_attr_vec(data: dict, ref_time: datetime) -> list[float]:
    amt = float(data.get("amount", 0.0))
    ts = data.get("timestamp")
    if ts is not None:
        delta_h = max((ref_time - ts).total_seconds() / 3600.0, 0.0)
        delta_norm = min(delta_h / 72.0, 2.0)
    else:
        delta_norm = 0.0
    return [
        math.log1p(abs(amt)),
        delta_norm,
        1.0 if amt < 0.0 else 0.0,
        1.0 if bool(data.get("is_current", False)) else 0.0,
    ]


@dataclass
class EgoPyGData:
    """PyG Data wrapper preserving node ID mappings for scoring and explainability."""

    data: Data
    node_order: list[str]
    node_to_idx: dict[str, int]
    edge_pairs: list[tuple[str, str, str]]
    account_idx: int
    device_idx: int  # -1 when device_id is genuinely missing
    counterparty_idx: int  # -1 when counterparty is genuinely absent


@dataclass
class EgoHeteroPyGData:
    """Typed, directed PyG ``HeteroData`` wrapper preserving entity and relation semantics."""

    data: HeteroData
    node_order_by_type: dict[str, list[str]]
    node_to_idx_by_type: dict[str, dict[str, int]]
    edge_pairs_by_type: dict[tuple[str, str, str], list[tuple[str, str]]]
    account_idx: int
    device_idx: int  # -1 when missing
    counterparty_idx: int  # -1 when missing
    cp_is_account: bool


def subgraph_to_pyg(subgraph: EgoSubgraph) -> EgoPyGData:
    """Legacy baseline converter: homogeneous bidirectional PyG ``Data``.

    NOTE: Discards edge direction and relation type; retained as an explicit ablation
    baseline against ``subgraph_to_directed_typed_pyg`` and ``subgraph_to_hetero_pyg``.
    """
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
        src_indices.extend([ui, vi])
        dst_indices.extend([vi, ui])
        edge_pairs.append((u, v, etype))
        edge_pairs.append((v, u, etype))

    if src_indices:
        edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    acc_node = subgraph.account_node or subgraph.seed_nodes[0]
    acc_idx = node_to_idx[acc_node]
    dev_idx = (
        node_to_idx[subgraph.device_node]
        if subgraph.device_node is not None and subgraph.device_node in node_to_idx
        else -1
    )
    cp_idx = (
        node_to_idx[subgraph.counterparty_node]
        if subgraph.counterparty_node is not None and subgraph.counterparty_node in node_to_idx
        else -1
    )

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


def subgraph_to_directed_typed_pyg(subgraph: EgoSubgraph) -> EgoPyGData:
    """Directed multi-relational PyG ``Data`` preserving edge direction, type ID, and edge_attr."""
    node_order = list(subgraph.graph.nodes())
    for seed in subgraph.seed_nodes:
        if seed not in subgraph.graph:
            node_order.append(seed)
    node_to_idx = {nid: idx for idx, nid in enumerate(node_order)}

    x = torch.from_numpy(build_node_feature_matrix(subgraph, node_order))
    src_indices: list[int] = []
    dst_indices: list[int] = []
    edge_types: list[int] = []
    edge_attrs: list[list[float]] = []
    edge_pairs: list[tuple[str, str, str]] = []

    for u, v, data in subgraph.graph.edges(data=True):
        ui = node_to_idx[u]
        vi = node_to_idx[v]
        etype_str = str(data.get("edge_type", EdgeType.TRANSACTED_AT.value))
        etype_id = EDGE_TYPE_TO_ID.get(etype_str, 1)
        src_indices.append(ui)
        dst_indices.append(vi)
        edge_types.append(etype_id)
        edge_attrs.append(_edge_attr_vec(data, subgraph.reference_time))
        edge_pairs.append((u, v, etype_str))

    if src_indices:
        edge_index = torch.tensor([src_indices, dst_indices], dtype=torch.long)
        edge_type = torch.tensor(edge_types, dtype=torch.long)
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_type = torch.empty((0,), dtype=torch.long)
        edge_attr = torch.empty((0, EDGE_ATTR_DIM), dtype=torch.float32)

    acc_node = subgraph.account_node or subgraph.seed_nodes[0]
    acc_idx = node_to_idx[acc_node]
    dev_idx = (
        node_to_idx[subgraph.device_node]
        if subgraph.device_node is not None and subgraph.device_node in node_to_idx
        else -1
    )
    cp_idx = (
        node_to_idx[subgraph.counterparty_node]
        if subgraph.counterparty_node is not None and subgraph.counterparty_node in node_to_idx
        else -1
    )

    pyg_data = Data(x=x, edge_index=edge_index, edge_type=edge_type, edge_attr=edge_attr)
    return EgoPyGData(
        data=pyg_data,
        node_order=node_order,
        node_to_idx=node_to_idx,
        edge_pairs=edge_pairs,
        account_idx=acc_idx,
        device_idx=dev_idx,
        counterparty_idx=cp_idx,
    )


def subgraph_to_hetero_pyg(subgraph: EgoSubgraph) -> EgoHeteroPyGData:
    """Convert ``EgoSubgraph`` into a typed, directed PyG ``HeteroData`` object."""
    node_order_by_type: dict[str, list[str]] = {nt: [] for nt in HETERO_NODE_TYPES}
    all_nodes = list(subgraph.graph.nodes())
    for seed in subgraph.seed_nodes:
        if seed not in subgraph.graph:
            all_nodes.append(seed)

    for nid in all_nodes:
        etype = subgraph.node_types.get(nid, EntityType.ACCOUNT).value
        if etype not in node_order_by_type:
            etype = EntityType.ACCOUNT.value
        node_order_by_type[etype].append(nid)

    node_to_idx_by_type: dict[str, dict[str, int]] = {
        nt: {nid: i for i, nid in enumerate(nlist)} for nt, nlist in node_order_by_type.items()
    }

    hdata = HeteroData()
    feat_dim = len(NODE_FEATURE_NAMES)
    for nt in HETERO_NODE_TYPES:
        nlist = node_order_by_type[nt]
        if nlist:
            hdata[nt].x = torch.from_numpy(build_node_feature_matrix(subgraph, nlist))
        else:
            hdata[nt].x = torch.from_numpy(np.zeros((0, feat_dim), dtype=np.float32))

    edge_src: dict[tuple[str, str, str], list[int]] = {et: [] for et in HETERO_EDGE_TYPES}
    edge_dst: dict[tuple[str, str, str], list[int]] = {et: [] for et in HETERO_EDGE_TYPES}
    edge_attr: dict[tuple[str, str, str], list[list[float]]] = {et: [] for et in HETERO_EDGE_TYPES}
    edge_pairs: dict[tuple[str, str, str], list[tuple[str, str]]] = {
        et: [] for et in HETERO_EDGE_TYPES
    }

    for u, v, data in subgraph.graph.edges(data=True):
        u_type = subgraph.node_types.get(u, EntityType.ACCOUNT).value
        v_type = subgraph.node_types.get(v, EntityType.ACCOUNT).value
        etype_str = str(data.get("edge_type", ""))
        attr = _edge_attr_vec(data, subgraph.reference_time)

        if etype_str == EdgeType.USED_DEVICE.value and u_type == "account" and v_type == "device":
            fwd = ("account", "uses_device", "device")
            rev = ("device", "used_by", "account")
        elif (
            etype_str == EdgeType.TRANSFERRED_TO.value
            and u_type == "account"
            and v_type == "account"
        ):
            fwd = ("account", "transfers_to", "account")
            rev = ("account", "receives_from", "account")
        elif (
            etype_str == EdgeType.TRANSACTED_AT.value
            and u_type == "account"
            and v_type == "merchant"
        ):
            fwd = ("account", "transacts_at", "merchant")
            rev = ("merchant", "transacted_by", "account")
        else:
            continue

        ui = node_to_idx_by_type[u_type][u]
        vi = node_to_idx_by_type[v_type][v]
        edge_src[fwd].append(ui)
        edge_dst[fwd].append(vi)
        edge_attr[fwd].append(attr)
        edge_pairs[fwd].append((u, v))

        edge_src[rev].append(vi)
        edge_dst[rev].append(ui)
        edge_attr[rev].append(attr)
        edge_pairs[rev].append((v, u))

    for et in HETERO_EDGE_TYPES:
        if edge_src[et]:
            hdata[et].edge_index = torch.tensor([edge_src[et], edge_dst[et]], dtype=torch.long)
            hdata[et].edge_attr = torch.tensor(edge_attr[et], dtype=torch.float32)
        else:
            hdata[et].edge_index = torch.empty((2, 0), dtype=torch.long)
            hdata[et].edge_attr = torch.empty((0, EDGE_ATTR_DIM), dtype=torch.float32)

    acc_node = subgraph.account_node or subgraph.seed_nodes[0]
    acc_idx = node_to_idx_by_type["account"][acc_node]

    dev_idx = (
        node_to_idx_by_type["device"][subgraph.device_node]
        if subgraph.device_node is not None
        and subgraph.device_node in node_to_idx_by_type["device"]
        else -1
    )

    cp_node = subgraph.counterparty_node
    if cp_node is not None and cp_node in node_to_idx_by_type["account"]:
        cp_idx = node_to_idx_by_type["account"][cp_node]
        cp_is_account = True
    elif cp_node is not None and cp_node in node_to_idx_by_type["merchant"]:
        cp_idx = node_to_idx_by_type["merchant"][cp_node]
        cp_is_account = False
    else:
        cp_idx = -1
        cp_is_account = False

    return EgoHeteroPyGData(
        data=hdata,
        node_order_by_type=node_order_by_type,
        node_to_idx_by_type=node_to_idx_by_type,
        edge_pairs_by_type=edge_pairs,
        account_idx=acc_idx,
        device_idx=dev_idx,
        counterparty_idx=cp_idx,
        cp_is_account=cp_is_account,
    )

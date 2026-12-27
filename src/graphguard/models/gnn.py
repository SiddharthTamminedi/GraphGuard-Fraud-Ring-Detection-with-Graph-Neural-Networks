"""Inductive homogeneous, pure graph-only, directed R-GCN, and heterogeneous GNN models."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import HeteroConv, RGCNConv, SAGEConv

from graphguard.graph.pyg_converter import (
    HETERO_EDGE_TYPES,
    HETERO_NODE_TYPES,
    NUM_DIRECTED_RELATIONS,
)


def _safe_gather_indexed(
    node_emb: torch.Tensor,
    offsets: torch.Tensor,
    idx: torch.Tensor,
) -> torch.Tensor:
    """Gather node embeddings while mapping ``-1`` (genuinely missing entity) to zeros."""
    valid = idx >= 0
    if node_emb.size(0) == 0:
        return torch.zeros(
            (idx.size(0), node_emb.size(-1)), device=node_emb.device, dtype=node_emb.dtype
        )
    safe_idx = (offsets + idx.clamp(min=0)).clamp(max=node_emb.size(0) - 1)
    gathered = node_emb[safe_idx]
    return gathered * valid.unsqueeze(-1).to(gathered.dtype)


class GraphSAGEEncoder(nn.Module):
    """Two-layer inductive GraphSAGE encoder over entity interaction subgraphs."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        out_channels: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.norm1 = nn.LayerNorm(hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)
        self.norm2 = nn.LayerNorm(out_channels)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = self.norm1(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index)
        h = self.norm2(h)
        return F.normalize(h, p=2, dim=-1)


class TransactionGNNClassifier(nn.Module):
    """Legacy ``graphsage_plus_tabular`` classifier (concatenates ``tab_x`` in head).

    NOTE: This is NOT a graph-only model because ``tab_x`` is fused into the MLP head.
    Use ``PureGraphSAGEClassifier``, ``RGCNTransactionGNN``, or ``HeteroTransactionGNN``
    (with ``use_tabular=False``) for true graph-only ablations.
    """

    def __init__(
        self,
        node_in_channels: int,
        tabular_dim: int,
        hidden_channels: int = 64,
        embedding_dim: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.uses_tabular = True
        self.encoder = GraphSAGEEncoder(
            in_channels=node_in_channels,
            hidden_channels=hidden_channels,
            out_channels=embedding_dim,
            dropout=dropout,
        )
        triplet_dim = embedding_dim * 3
        self.head = nn.Sequential(
            nn.Linear(triplet_dim + tabular_dim, hidden_channels),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_channels, 1),
        )

    def encode_triplets(self, batch: Batch) -> torch.Tensor:
        """Return ``[batch_size, 3 * embedding_dim]`` embeddings (zeros for missing entities)."""
        node_emb = self.encoder(batch.x, batch.edge_index)
        if hasattr(batch, "ptr") and batch.ptr is not None:
            offsets = batch.ptr[:-1]
        else:
            offsets = torch.zeros(1, dtype=torch.long, device=node_emb.device)
        acc_emb = _safe_gather_indexed(node_emb, offsets, batch.acc_idx.view(-1))
        dev_emb = _safe_gather_indexed(node_emb, offsets, batch.dev_idx.view(-1))
        cp_emb = _safe_gather_indexed(node_emb, offsets, batch.cp_idx.view(-1))
        return torch.cat([acc_emb, dev_emb, cp_emb], dim=-1)

    def forward(self, batch: Batch) -> torch.Tensor:
        triplets = self.encode_triplets(batch)
        combined = torch.cat([triplets, batch.tab_x], dim=-1)
        return self.head(combined).squeeze(-1)


class PureGraphSAGEClassifier(nn.Module):
    """True graph-only GraphSAGE classifier with NO tabular transaction features in head."""

    def __init__(
        self,
        node_in_channels: int,
        hidden_channels: int = 64,
        embedding_dim: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.uses_tabular = False
        self.encoder = GraphSAGEEncoder(
            in_channels=node_in_channels,
            hidden_channels=hidden_channels,
            out_channels=embedding_dim,
            dropout=dropout,
        )
        triplet_dim = embedding_dim * 3
        self.head = nn.Sequential(
            nn.Linear(triplet_dim, hidden_channels),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_channels, 1),
        )

    def encode_triplets(self, batch: Batch) -> torch.Tensor:
        node_emb = self.encoder(batch.x, batch.edge_index)
        if hasattr(batch, "ptr") and batch.ptr is not None:
            offsets = batch.ptr[:-1]
        else:
            offsets = torch.zeros(1, dtype=torch.long, device=node_emb.device)
        acc_emb = _safe_gather_indexed(node_emb, offsets, batch.acc_idx.view(-1))
        dev_emb = _safe_gather_indexed(node_emb, offsets, batch.dev_idx.view(-1))
        cp_emb = _safe_gather_indexed(node_emb, offsets, batch.cp_idx.view(-1))
        return torch.cat([acc_emb, dev_emb, cp_emb], dim=-1)

    def forward(self, batch: Batch) -> torch.Tensor:
        return self.head(self.encode_triplets(batch)).squeeze(-1)


class RGCNTransactionGNN(nn.Module):
    """Directed multi-relational R-GCN preserving edge direction and relation type (graph-only)."""

    def __init__(
        self,
        node_in_channels: int,
        num_relations: int = NUM_DIRECTED_RELATIONS,
        hidden_channels: int = 64,
        embedding_dim: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.uses_tabular = False
        self.conv1 = RGCNConv(node_in_channels, hidden_channels, num_relations=num_relations)
        self.norm1 = nn.LayerNorm(hidden_channels)
        self.conv2 = RGCNConv(hidden_channels, embedding_dim, num_relations=num_relations)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.dropout = dropout
        self.head = nn.Sequential(
            nn.Linear(embedding_dim * 3, hidden_channels),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_channels, 1),
        )

    def encode_triplets(self, batch: Batch) -> torch.Tensor:
        h = self.conv1(batch.x, batch.edge_index, batch.edge_type)
        h = self.norm1(h)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, batch.edge_index, batch.edge_type)
        h = self.norm2(h)
        node_emb = F.normalize(h, p=2, dim=-1)

        if hasattr(batch, "ptr") and batch.ptr is not None:
            offsets = batch.ptr[:-1]
        else:
            offsets = torch.zeros(1, dtype=torch.long, device=node_emb.device)
        acc_emb = _safe_gather_indexed(node_emb, offsets, batch.acc_idx.view(-1))
        dev_emb = _safe_gather_indexed(node_emb, offsets, batch.dev_idx.view(-1))
        cp_emb = _safe_gather_indexed(node_emb, offsets, batch.cp_idx.view(-1))
        return torch.cat([acc_emb, dev_emb, cp_emb], dim=-1)

    def forward(self, batch: Batch) -> torch.Tensor:
        return self.head(self.encode_triplets(batch)).squeeze(-1)


class HeteroTransactionGNN(nn.Module):
    """Relation-aware heterogeneous GraphSAGE (``HeteroConv``) preserving entity & edge types.

    Safely handles missing ``device_id`` (``dev_idx == -1``) and empty node/edge types
    within any mini-batch (e.g., PaySim or AMLSim batches without devices or merchants).
    """

    def __init__(
        self,
        node_in_channels: int,
        hidden_channels: int = 64,
        embedding_dim: int = 32,
        dropout: float = 0.2,
        tabular_dim: int = 0,
        use_tabular: bool = False,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.dropout = dropout
        self.uses_tabular = use_tabular

        self.in_proj = nn.ModuleDict(
            {nt: nn.Linear(node_in_channels, hidden_channels) for nt in HETERO_NODE_TYPES}
        )
        self.conv1 = HeteroConv(
            {et: SAGEConv((-1, -1), hidden_channels) for et in HETERO_EDGE_TYPES},
            aggr="mean",
        )
        self.norm1 = nn.ModuleDict({nt: nn.LayerNorm(hidden_channels) for nt in HETERO_NODE_TYPES})
        self.conv2 = HeteroConv(
            {et: SAGEConv((-1, -1), embedding_dim) for et in HETERO_EDGE_TYPES},
            aggr="mean",
        )
        self.skip2 = nn.ModuleDict(
            {nt: nn.Linear(hidden_channels, embedding_dim) for nt in HETERO_NODE_TYPES}
        )
        self.norm2 = nn.ModuleDict({nt: nn.LayerNorm(embedding_dim) for nt in HETERO_NODE_TYPES})

        head_in = embedding_dim * 3 + (tabular_dim if use_tabular else 0)
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden_channels),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_channels, 1),
        )

    def _apply_hetero_layer(
        self,
        conv: HeteroConv,
        h_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        fallback: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        active_edges = {et: ei for et, ei in edge_index_dict.items() if ei.numel() > 0}
        updated: dict[str, torch.Tensor] = {}
        conv_out = conv(h_dict, active_edges) if active_edges else {}
        for nt in HETERO_NODE_TYPES:
            base = fallback[nt]
            if nt in conv_out and conv_out[nt].size(0) == base.size(0):
                updated[nt] = conv_out[nt] + base
            else:
                updated[nt] = base
        return updated

    def encode_triplets(self, batch: Batch) -> torch.Tensor:
        x_dict = {nt: batch[nt].x for nt in HETERO_NODE_TYPES}
        edge_index_dict = {
            et: batch[et].edge_index for et in HETERO_EDGE_TYPES if et in batch.edge_types
        }

        h0 = {nt: F.relu(self.in_proj[nt](x_dict[nt])) for nt in HETERO_NODE_TYPES}
        h1_raw = self._apply_hetero_layer(self.conv1, h0, edge_index_dict, h0)
        h1: dict[str, torch.Tensor] = {}
        for nt in HETERO_NODE_TYPES:
            if h1_raw[nt].size(0) > 0:
                t = F.relu(self.norm1[nt](h1_raw[nt]))
                h1[nt] = F.dropout(t, p=self.dropout, training=self.training)
            else:
                h1[nt] = h1_raw[nt]

        skip = {nt: self.skip2[nt](h1[nt]) for nt in HETERO_NODE_TYPES}
        h2_raw = self._apply_hetero_layer(self.conv2, h1, edge_index_dict, skip)
        h_out: dict[str, torch.Tensor] = {}
        for nt in HETERO_NODE_TYPES:
            if h2_raw[nt].size(0) > 0:
                h_out[nt] = F.normalize(self.norm2[nt](h2_raw[nt]), p=2, dim=-1)
            else:
                h_out[nt] = h2_raw[nt]

        def _offsets(nt: str) -> torch.Tensor:
            store = batch[nt]
            if hasattr(store, "ptr") and store.ptr is not None:
                return store.ptr[:-1]
            return torch.zeros(
                batch.acc_idx.view(-1).size(0), dtype=torch.long, device=h_out["account"].device
            )

        acc_off = _offsets("account")
        dev_off = _offsets("device")
        mer_off = _offsets("merchant")

        acc_emb = _safe_gather_indexed(h_out["account"], acc_off, batch.acc_idx.view(-1))
        dev_emb = _safe_gather_indexed(h_out["device"], dev_off, batch.dev_idx.view(-1))

        cp_idx = batch.cp_idx.view(-1)
        cp_is_acc = batch.cp_is_account.view(-1).bool()
        cp_acc_emb = _safe_gather_indexed(
            h_out["account"], acc_off, torch.where(cp_is_acc, cp_idx, torch.full_like(cp_idx, -1))
        )
        cp_mer_emb = _safe_gather_indexed(
            h_out["merchant"], mer_off, torch.where(~cp_is_acc, cp_idx, torch.full_like(cp_idx, -1))
        )
        cp_emb = torch.where(cp_is_acc.unsqueeze(-1), cp_acc_emb, cp_mer_emb)

        return torch.cat([acc_emb, dev_emb, cp_emb], dim=-1)

    def forward(self, batch: Batch) -> torch.Tensor:
        triplets = self.encode_triplets(batch)
        if self.uses_tabular:
            return self.head(torch.cat([triplets, batch.tab_x], dim=-1)).squeeze(-1)
        return self.head(triplets).squeeze(-1)

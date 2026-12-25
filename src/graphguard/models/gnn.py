"""Inductive PyTorch Geometric GraphSAGE encoder and transaction classifier."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import SAGEConv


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
    """Combines GraphSAGE triplet embeddings (account, device, counterparty) with an MLP head."""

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
        """Return ``[batch_size, 3 * embedding_dim]`` embeddings for each transaction triplet."""
        node_emb = self.encoder(batch.x, batch.edge_index)
        if hasattr(batch, "ptr") and batch.ptr is not None:
            offsets = batch.ptr[:-1]
        else:
            offsets = torch.zeros(1, dtype=torch.long, device=node_emb.device)
        acc_emb = node_emb[offsets + batch.acc_idx]
        dev_emb = node_emb[offsets + batch.dev_idx]
        cp_emb = node_emb[offsets + batch.cp_idx]
        return torch.cat([acc_emb, dev_emb, cp_emb], dim=-1)

    def forward(self, batch: Batch) -> torch.Tensor:
        triplets = self.encode_triplets(batch)
        combined = torch.cat([triplets, batch.tab_x], dim=-1)
        return self.head(combined).squeeze(-1)

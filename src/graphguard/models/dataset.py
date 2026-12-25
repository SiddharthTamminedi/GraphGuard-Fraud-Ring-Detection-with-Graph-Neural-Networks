"""Leakage-free causal subgraph and feature preparation across temporal splits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from graphguard.data.generator import events_from_dataframe
from graphguard.data.splitter import TemporalSplit
from graphguard.graph.features import extract_tabular_features, extract_transaction_features
from graphguard.graph.pyg_converter import subgraph_to_pyg
from graphguard.graph.store import InMemorySlidingGraphStore
from graphguard.schemas import GraphConfig, TransactionEvent


@dataclass
class PreparedSplit:
    """Materialized causal features and ego-subgraphs for a temporal partition."""

    events: list[TransactionEvent]
    tabular_x: np.ndarray
    graph_x: np.ndarray
    pyg_data_list: list[Data]
    y: np.ndarray
    ring_types: list[str]


def _prepare_partition(
    df: pd.DataFrame,
    store: InMemorySlidingGraphStore,
) -> PreparedSplit:
    events = events_from_dataframe(df)
    tab_rows: list[np.ndarray] = []
    graph_rows: list[np.ndarray] = []
    pyg_list: list[Data] = []
    labels: list[int] = []
    ring_types: list[str] = []

    for event in events:
        sub = store.extract_ego_subgraph(event, include_event_edges=True)
        tab_feats = extract_tabular_features(event)
        full_feats = extract_transaction_features(event, sub)
        pyg_wrapped = subgraph_to_pyg(sub)

        data = pyg_wrapped.data
        data.acc_idx = torch.tensor([pyg_wrapped.account_idx], dtype=torch.long)
        data.dev_idx = torch.tensor([pyg_wrapped.device_idx], dtype=torch.long)
        data.cp_idx = torch.tensor([pyg_wrapped.counterparty_idx], dtype=torch.long)
        data.tab_x = torch.from_numpy(tab_feats).unsqueeze(0)
        label = 1 if event.is_fraud else 0
        data.y = torch.tensor([float(label)], dtype=torch.float32)

        tab_rows.append(tab_feats)
        graph_rows.append(full_feats)
        pyg_list.append(data)
        labels.append(label)
        ring_types.append(event.ring_type.value)

        # Advance the causal graph only AFTER extracting features for this transaction
        store.add_transaction(event)

    return PreparedSplit(
        events=events,
        tabular_x=np.vstack(tab_rows).astype(np.float32),
        graph_x=np.vstack(graph_rows).astype(np.float32),
        pyg_data_list=pyg_list,
        y=np.array(labels, dtype=np.int64),
        ring_types=ring_types,
    )


def prepare_causal_splits(
    split: TemporalSplit,
    graph_config: GraphConfig | None = None,
) -> tuple[PreparedSplit, PreparedSplit, PreparedSplit]:
    """Build train, val, and test splits strictly respecting chronological causality."""
    store = InMemorySlidingGraphStore(graph_config or GraphConfig())
    train_prep = _prepare_partition(split.train, store)
    val_prep = _prepare_partition(split.val, store)
    test_prep = _prepare_partition(split.test, store)
    return train_prep, val_prep, test_prep

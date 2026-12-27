"""Leakage-free causal subgraph and feature preparation across temporal/group splits."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data, HeteroData

from graphguard.data.generator import events_from_dataframe
from graphguard.data.splitter import TemporalSplit
from graphguard.graph.features import extract_tabular_features, extract_transaction_features
from graphguard.graph.pyg_converter import (
    subgraph_to_directed_typed_pyg,
    subgraph_to_hetero_pyg,
    subgraph_to_pyg,
)
from graphguard.graph.store import InMemorySlidingGraphStore
from graphguard.schemas import GraphConfig, TransactionEvent


@dataclass
class PreparedSplit:
    """Materialized causal features and multi-representation subgraphs for one partition.

    Unknown labels (``is_fraud is None``) remain marked ``-1`` in ``y`` with
    ``has_known_label == False``; they advance the graph causally but are excluded
    from supervised loss and evaluation metrics.
    """

    events: list[TransactionEvent]
    tabular_x: np.ndarray
    graph_x: np.ndarray
    pyg_data_list: list[Data]
    y: np.ndarray
    ring_types: list[str]
    has_known_label: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    ring_ids: list[str | None] = field(default_factory=list)
    scenario_ids: list[str | None] = field(default_factory=list)
    directed_pyg_data_list: list[Data] = field(default_factory=list)
    hetero_pyg_data_list: list[HeteroData] = field(default_factory=list)


def _attach_target_fields(
    data: Data | HeteroData,
    acc_idx: int,
    dev_idx: int,
    cp_idx: int,
    tab_feats: np.ndarray,
    label: int,
    cp_is_account: bool | None = None,
) -> None:
    data.acc_idx = torch.tensor([acc_idx], dtype=torch.long)
    data.dev_idx = torch.tensor([dev_idx], dtype=torch.long)
    data.cp_idx = torch.tensor([cp_idx], dtype=torch.long)
    if cp_is_account is not None:
        data.cp_is_account = torch.tensor([1 if cp_is_account else 0], dtype=torch.long)
    data.tab_x = torch.from_numpy(tab_feats).unsqueeze(0)
    data.y = torch.tensor([float(max(label, 0))], dtype=torch.float32)


def _prepare_partition(
    df: pd.DataFrame,
    store: InMemorySlidingGraphStore,
    *,
    build_directed_pyg: bool = True,
    build_hetero_pyg: bool = True,
) -> PreparedSplit:
    events = events_from_dataframe(df)
    tab_rows: list[np.ndarray] = []
    graph_rows: list[np.ndarray] = []
    pyg_list: list[Data] = []
    dir_pyg_list: list[Data] = []
    hetero_pyg_list: list[HeteroData] = []
    labels: list[int] = []
    known_flags: list[bool] = []
    ring_types: list[str] = []
    ring_ids: list[str | None] = []
    scenario_ids: list[str | None] = []

    for event in events:
        sub = store.extract_ego_subgraph(event, include_event_edges=True)
        tab_feats = extract_tabular_features(event)
        full_feats = extract_transaction_features(event, sub)

        if event.is_fraud is None:
            label = -1
            known = False
        else:
            label = 1 if event.is_fraud else 0
            known = True

        pyg_wrapped = subgraph_to_pyg(sub)
        _attach_target_fields(
            pyg_wrapped.data,
            pyg_wrapped.account_idx,
            pyg_wrapped.device_idx,
            pyg_wrapped.counterparty_idx,
            tab_feats,
            label,
        )
        pyg_list.append(pyg_wrapped.data)

        if build_directed_pyg:
            dir_wrapped = subgraph_to_directed_typed_pyg(sub)
            _attach_target_fields(
                dir_wrapped.data,
                dir_wrapped.account_idx,
                dir_wrapped.device_idx,
                dir_wrapped.counterparty_idx,
                tab_feats,
                label,
            )
            dir_pyg_list.append(dir_wrapped.data)

        if build_hetero_pyg:
            het_wrapped = subgraph_to_hetero_pyg(sub)
            _attach_target_fields(
                het_wrapped.data,
                het_wrapped.account_idx,
                het_wrapped.device_idx,
                het_wrapped.counterparty_idx,
                tab_feats,
                label,
                cp_is_account=het_wrapped.cp_is_account,
            )
            hetero_pyg_list.append(het_wrapped.data)

        tab_rows.append(tab_feats)
        graph_rows.append(full_feats)
        labels.append(label)
        known_flags.append(known)
        ring_types.append(event.ring_type.value)
        ring_ids.append(event.ring_id)
        scenario_ids.append(event.scenario_id)

        # Advance causal graph strictly AFTER extracting features for this transaction
        store.add_transaction(event)

    return PreparedSplit(
        events=events,
        tabular_x=np.vstack(tab_rows).astype(np.float32),
        graph_x=np.vstack(graph_rows).astype(np.float32),
        pyg_data_list=pyg_list,
        y=np.array(labels, dtype=np.int64),
        ring_types=ring_types,
        has_known_label=np.array(known_flags, dtype=bool),
        ring_ids=ring_ids,
        scenario_ids=scenario_ids,
        directed_pyg_data_list=dir_pyg_list,
        hetero_pyg_data_list=hetero_pyg_list,
    )


def prepare_causal_splits(
    split: TemporalSplit,
    graph_config: GraphConfig | None = None,
    *,
    build_directed_pyg: bool = False,
    build_hetero_pyg: bool = False,
) -> tuple[PreparedSplit, PreparedSplit, PreparedSplit]:
    """Build train, val, and test splits strictly respecting chronological causality."""
    store = InMemorySlidingGraphStore(graph_config or GraphConfig())
    train_prep = _prepare_partition(
        split.train,
        store,
        build_directed_pyg=build_directed_pyg,
        build_hetero_pyg=build_hetero_pyg,
    )
    val_prep = _prepare_partition(
        split.val,
        store,
        build_directed_pyg=build_directed_pyg,
        build_hetero_pyg=build_hetero_pyg,
    )
    test_prep = _prepare_partition(
        split.test,
        store,
        build_directed_pyg=build_directed_pyg,
        build_hetero_pyg=build_hetero_pyg,
    )
    return train_prep, val_prep, test_prep

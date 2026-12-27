"""Unit tests for sliding-window graph store, structural features, and PyG conversion."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from graphguard.graph.features import (
    NODE_FEATURE_NAMES,
    TX_GRAPH_FEATURE_NAMES,
    extract_transaction_features,
)
from graphguard.graph.pyg_converter import subgraph_to_pyg
from graphguard.graph.store import InMemorySlidingGraphStore
from graphguard.schemas import ChannelType, GraphConfig, TransactionEvent


def _make_tx(
    tx_id: str,
    ts: datetime,
    acc: str = "acc_1",
    mer: str | None = "mer_1",
    target_acc: str | None = None,
    dev: str = "dev_1",
    amount: float = 50.0,
) -> TransactionEvent:
    channel = ChannelType.P2P_TRANSFER if target_acc is not None else ChannelType.ECOMMERCE
    return TransactionEvent(
        transaction_id=tx_id,
        timestamp=ts,
        account_id=acc,
        merchant_id=mer,
        target_account_id=target_acc,
        device_id=dev,
        amount=amount,
        channel=channel,
    )


def test_sliding_window_evicts_expired_edges_and_isolated_nodes() -> None:
    store = InMemorySlidingGraphStore(GraphConfig(window_hours=24.0, k_hops=2))
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)

    store.add_transaction(_make_tx("tx_1", t0, acc="acc_old", mer="mer_old", dev="dev_old"))
    assert store.stats()["nodes"] == 3
    assert store.stats()["edges"] == 2

    # 30 hours later -> tx_1 falls outside 24h window and should be evicted
    t1 = t0 + timedelta(hours=30)
    store.add_transaction(_make_tx("tx_2", t1, acc="acc_new", mer="mer_new", dev="dev_new"))
    stats = store.stats()
    assert stats["nodes"] == 3
    assert stats["edges"] == 2
    assert "account:acc_old" not in store.graph


def test_super_node_neighbor_cap_limits_subgraph_size() -> None:
    store = InMemorySlidingGraphStore(
        GraphConfig(window_hours=72.0, k_hops=1, max_neighbors_per_hop=5)
    )
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    for i in range(30):
        store.add_transaction(
            _make_tx(
                f"tx_{i}",
                t0 + timedelta(minutes=i),
                acc=f"acc_{i}",
                mer="mer_hub",
                dev=f"dev_{i}",
            )
        )

    probe = _make_tx(
        "tx_probe", t0 + timedelta(minutes=35), acc="acc_probe", mer="mer_hub", dev="dev_probe"
    )
    sub = store.extract_ego_subgraph(probe)
    # 1-hop around hub merchant should be capped to 5 incident edges instead of all 30
    assert sub.graph.number_of_nodes() <= 10
    assert "account:acc_probe" in sub.cold_start_entities


def test_shared_device_and_cycle_features_plus_pyg_conversion() -> None:
    store = InMemorySlidingGraphStore(GraphConfig(window_hours=72.0, k_hops=2))
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)

    # Create a 3-account mule cycle sharing a controller device
    store.add_transaction(
        _make_tx("tx_1", t0, acc="a1", mer=None, target_acc="a2", dev="dev_shared")
    )
    store.add_transaction(
        _make_tx(
            "tx_2",
            t0 + timedelta(minutes=5),
            acc="a2",
            mer=None,
            target_acc="a3",
            dev="dev_shared",
        )
    )
    probe = _make_tx(
        "tx_3",
        t0 + timedelta(minutes=10),
        acc="a3",
        mer=None,
        target_acc="a1",
        dev="dev_shared",
    )

    sub = store.extract_ego_subgraph(probe, include_event_edges=True)
    feats = extract_transaction_features(probe, sub)
    assert feats.shape == (len(TX_GRAPH_FEATURE_NAMES),)

    feat_map = dict(zip(TX_GRAPH_FEATURE_NAMES, feats.tolist(), strict=True))
    assert feat_map["dev_shared_accounts"] >= 3.0
    assert feat_map["shared_device_2hop_accounts"] >= 2.0
    assert feat_map["undirected_short_cycle_count"] >= 1.0
    assert feat_map["directed_transfer_cycle_count"] >= 1.0
    assert feat_map["directed_temporal_mule_cycle_count"] >= 1.0
    assert 0.0 <= feat_map["simple_directed_density"] <= 1.0

    pyg = subgraph_to_pyg(sub)
    assert pyg.data.x.shape[1] == len(NODE_FEATURE_NAMES)
    assert pyg.data.edge_index.shape[0] == 2
    assert pyg.data.edge_index.shape[1] == len(pyg.edge_pairs)
    assert pyg.account_idx != pyg.counterparty_idx

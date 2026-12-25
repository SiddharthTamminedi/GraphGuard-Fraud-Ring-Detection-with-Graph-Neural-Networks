"""Sliding-window transaction graph store with bounded k-hop ego-subgraph extraction."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Protocol

import networkx as nx

from graphguard.logging_utils import hash_entity_id
from graphguard.schemas import EdgeType, EntityType, GraphConfig, TransactionEvent


@dataclass(frozen=True)
class EdgeRecord:
    """Metadata for a single timestamped edge inside the active window."""

    timestamp: datetime
    u: str
    v: str
    key: int
    edge_type: EdgeType
    amount: float
    transaction_id: str


@dataclass
class NodeActivity:
    """Rolling entity activity maintained within the active time window."""

    entity_type: EntityType
    timestamps: deque[datetime] = field(default_factory=deque)
    amounts: deque[float] = field(default_factory=deque)
    total_amount: float = 0.0

    def record(self, ts: datetime, amount: float) -> None:
        self.timestamps.append(ts)
        self.amounts.append(amount)
        self.total_amount += amount

    def prune_before(self, cutoff: datetime) -> None:
        while self.timestamps and self.timestamps[0] < cutoff:
            self.timestamps.popleft()
            amt = self.amounts.popleft()
            self.total_amount = max(0.0, self.total_amount - amt)


@dataclass
class EgoSubgraph:
    """Bounded k-hop subgraph centered around a transaction's entities."""

    graph: nx.MultiDiGraph
    seed_nodes: list[str]
    cold_start_entities: list[str]
    reference_time: datetime
    node_types: dict[str, EntityType]
    node_activity: dict[str, NodeActivity]


class GraphStore(Protocol):
    """Protocol abstracting in-memory or external graph databases (e.g., Neo4j)."""

    def add_transaction(self, event: TransactionEvent) -> None: ...

    def prune_window(self, reference_time: datetime) -> int: ...

    def extract_ego_subgraph(
        self,
        event: TransactionEvent,
        include_event_edges: bool = True,
    ) -> EgoSubgraph: ...

    def stats(self) -> dict[str, int]: ...


class InMemorySlidingGraphStore:
    """NetworkX-backed sliding-window transaction graph with super-node neighbor caps."""

    def __init__(self, config: GraphConfig | None = None, hash_salt: str = "graphguard") -> None:
        self.config = config or GraphConfig()
        self.hash_salt = hash_salt
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._edge_queue: deque[EdgeRecord] = deque()
        self._node_types: dict[str, EntityType] = {}
        self._node_activity: dict[str, NodeActivity] = {}
        self._seen_tx_ids: deque[str] = deque()
        self._seen_tx_set: set[str] = set()
        self._max_seen_tx_cache = 200_000
        self._latest_time: datetime | None = None

    def normalize_entity(self, raw_id: str, entity_type: EntityType) -> str:
        """Return canonical graph node ID, optionally pseudonymized."""
        if self.config.hash_entities:
            return hash_entity_id(raw_id, salt=self.hash_salt, prefix=f"{entity_type.value}:")
        return f"{entity_type.value}:{raw_id}"

    def has_transaction(self, transaction_id: str) -> bool:
        """Return whether a transaction_id was already ingested."""
        return transaction_id in self._seen_tx_set

    def _ensure_node(self, node_id: str, entity_type: EntityType) -> None:
        if node_id not in self.graph:
            self.graph.add_node(node_id, entity_type=entity_type.value)
            self._node_types[node_id] = entity_type
            self._node_activity[node_id] = NodeActivity(entity_type=entity_type)

    def _add_edge(
        self,
        u: str,
        v: str,
        edge_type: EdgeType,
        event: TransactionEvent,
    ) -> None:
        key = self.graph.add_edge(
            u,
            v,
            edge_type=edge_type.value,
            timestamp=event.timestamp,
            amount=event.amount,
            transaction_id=event.transaction_id,
        )
        self._edge_queue.append(
            EdgeRecord(
                timestamp=event.timestamp,
                u=u,
                v=v,
                key=key,
                edge_type=edge_type,
                amount=event.amount,
                transaction_id=event.transaction_id,
            )
        )

    def event_node_ids(self, event: TransactionEvent) -> tuple[str, str, str]:
        """Resolve canonical `(account_node, device_node, counterparty_node)` IDs."""
        acc_node = self.normalize_entity(event.account_id, EntityType.ACCOUNT)
        dev_node = self.normalize_entity(event.device_id, EntityType.DEVICE)
        if event.target_account_id is not None:
            cp_node = self.normalize_entity(event.target_account_id, EntityType.ACCOUNT)
        else:
            assert event.merchant_id is not None
            cp_node = self.normalize_entity(event.merchant_id, EntityType.MERCHANT)
        return acc_node, dev_node, cp_node

    def add_transaction(self, event: TransactionEvent) -> None:
        """Ingest a validated transaction into the sliding graph and prune expired edges."""
        if event.transaction_id in self._seen_tx_set:
            return

        self._seen_tx_set.add(event.transaction_id)
        self._seen_tx_ids.append(event.transaction_id)
        if len(self._seen_tx_ids) > self._max_seen_tx_cache:
            evicted_tx = self._seen_tx_ids.popleft()
            self._seen_tx_set.discard(evicted_tx)

        acc_node, dev_node, cp_node = self.event_node_ids(event)
        cp_type = EntityType.ACCOUNT if event.target_account_id is not None else EntityType.MERCHANT

        self._ensure_node(acc_node, EntityType.ACCOUNT)
        self._ensure_node(dev_node, EntityType.DEVICE)
        self._ensure_node(cp_node, cp_type)

        self._node_activity[acc_node].record(event.timestamp, event.amount)
        self._node_activity[dev_node].record(event.timestamp, event.amount)
        self._node_activity[cp_node].record(event.timestamp, event.amount)

        self._add_edge(acc_node, dev_node, EdgeType.USED_DEVICE, event)
        cp_edge_type = (
            EdgeType.TRANSFERRED_TO
            if event.target_account_id is not None
            else EdgeType.TRANSACTED_AT
        )
        self._add_edge(acc_node, cp_node, cp_edge_type, event)

        if self._latest_time is None or event.timestamp > self._latest_time:
            self._latest_time = event.timestamp
        self.prune_window(self._latest_time)

    def prune_window(self, reference_time: datetime) -> int:
        """Remove edges older than ``window_hours`` before ``reference_time``."""
        cutoff = reference_time - timedelta(hours=self.config.window_hours)
        removed = 0
        touched_nodes: set[str] = set()

        while self._edge_queue and self._edge_queue[0].timestamp < cutoff:
            rec = self._edge_queue.popleft()
            if self.graph.has_edge(rec.u, rec.v, key=rec.key):
                self.graph.remove_edge(rec.u, rec.v, key=rec.key)
                removed += 1
            touched_nodes.add(rec.u)
            touched_nodes.add(rec.v)

        for node_id in touched_nodes:
            act = self._node_activity.get(node_id)
            if act is not None:
                act.prune_before(cutoff)
            if node_id in self.graph and self.graph.degree(node_id) == 0:
                self.graph.remove_node(node_id)
                self._node_types.pop(node_id, None)
                self._node_activity.pop(node_id, None)

        return removed

    def _incident_edges_capped(self, node_id: str) -> list[tuple[str, str, int, dict]]:
        if node_id not in self.graph:
            return []
        incident: list[tuple[str, str, int, dict]] = []
        for u, v, k, data in self.graph.out_edges(node_id, keys=True, data=True):
            incident.append((u, v, k, data))
        for u, v, k, data in self.graph.in_edges(node_id, keys=True, data=True):
            incident.append((u, v, k, data))
        incident.sort(key=lambda item: item[3]["timestamp"], reverse=True)
        return incident[: self.config.max_neighbors_per_hop]

    def extract_ego_subgraph(
        self,
        event: TransactionEvent,
        include_event_edges: bool = True,
    ) -> EgoSubgraph:
        """Extract a bounded k-hop ego-subgraph around an event's entities."""
        acc_node, dev_node, cp_node = self.event_node_ids(event)
        cp_type = EntityType.ACCOUNT if event.target_account_id is not None else EntityType.MERCHANT
        seed_nodes = [acc_node, dev_node, cp_node]

        cold_start_entities = [n for n in seed_nodes if n not in self.graph]

        visited: set[str] = set(seed_nodes)
        frontier: list[str] = list(seed_nodes)
        sub = nx.MultiDiGraph()

        local_types: dict[str, EntityType] = {}
        local_activity: dict[str, NodeActivity] = {}

        def _register_local_node(nid: str, default_type: EntityType) -> None:
            etype = self._node_types.get(nid, default_type)
            local_types[nid] = etype
            if nid in self._node_activity:
                local_activity[nid] = self._node_activity[nid]
            elif nid not in local_activity:
                local_activity[nid] = NodeActivity(entity_type=etype)
            if nid not in sub:
                sub.add_node(nid, entity_type=etype.value)

        _register_local_node(acc_node, EntityType.ACCOUNT)
        _register_local_node(dev_node, EntityType.DEVICE)
        _register_local_node(cp_node, cp_type)

        seen_edges: set[tuple[str, str, int]] = set()
        for _hop in range(self.config.k_hops):
            next_frontier: list[str] = []
            for nid in frontier:
                for u, v, k, data in self._incident_edges_capped(nid):
                    _register_local_node(u, self._node_types.get(u, EntityType.ACCOUNT))
                    _register_local_node(v, self._node_types.get(v, EntityType.ACCOUNT))
                    edge_sig = (u, v, k)
                    if edge_sig not in seen_edges:
                        sub.add_edge(u, v, key=k, **data)
                        seen_edges.add(edge_sig)
                    other = v if u == nid else u
                    if other not in visited:
                        visited.add(other)
                        next_frontier.append(other)
            frontier = next_frontier
            if not frontier:
                break

        if include_event_edges:
            cp_edge_type = (
                EdgeType.TRANSFERRED_TO
                if event.target_account_id is not None
                else EdgeType.TRANSACTED_AT
            )
            sub.add_edge(
                acc_node,
                dev_node,
                edge_type=EdgeType.USED_DEVICE.value,
                timestamp=event.timestamp,
                amount=event.amount,
                transaction_id=event.transaction_id,
            )
            sub.add_edge(
                acc_node,
                cp_node,
                edge_type=cp_edge_type.value,
                timestamp=event.timestamp,
                amount=event.amount,
                transaction_id=event.transaction_id,
            )

        return EgoSubgraph(
            graph=sub,
            seed_nodes=seed_nodes,
            cold_start_entities=cold_start_entities,
            reference_time=event.timestamp,
            node_types=local_types,
            node_activity=local_activity,
        )

    def get_entity_neighborhood(self, entity_node_id: str) -> EgoSubgraph | None:
        """Inspect the active k-hop neighborhood for a known entity node ID."""
        if entity_node_id not in self.graph:
            return None
        etype = self._node_types[entity_node_id]
        ref_time = self._latest_time or datetime.now(tz=self._edge_queue[-1].timestamp.tzinfo)
        visited: set[str] = {entity_node_id}
        frontier: list[str] = [entity_node_id]
        sub = nx.MultiDiGraph()
        sub.add_node(entity_node_id, entity_type=etype.value)
        local_types = {entity_node_id: etype}
        local_activity = {entity_node_id: self._node_activity[entity_node_id]}
        seen_edges: set[tuple[str, str, int]] = set()

        for _hop in range(self.config.k_hops):
            next_frontier: list[str] = []
            for nid in frontier:
                for u, v, k, data in self._incident_edges_capped(nid):
                    for endpoint in (u, v):
                        if endpoint not in sub:
                            ep_type = self._node_types[endpoint]
                            sub.add_node(endpoint, entity_type=ep_type.value)
                            local_types[endpoint] = ep_type
                            local_activity[endpoint] = self._node_activity[endpoint]
                    if (u, v, k) not in seen_edges:
                        sub.add_edge(u, v, key=k, **data)
                        seen_edges.add((u, v, k))
                    other = v if u == nid else u
                    if other not in visited:
                        visited.add(other)
                        next_frontier.append(other)
            frontier = next_frontier
            if not frontier:
                break

        return EgoSubgraph(
            graph=sub,
            seed_nodes=[entity_node_id],
            cold_start_entities=[],
            reference_time=ref_time,
            node_types=local_types,
            node_activity=local_activity,
        )

    def stats(self) -> dict[str, int]:
        """Return active graph node and edge counts grouped by entity type."""
        counts: dict[str, int] = defaultdict(int)
        for etype in self._node_types.values():
            counts[etype.value] += 1
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "accounts": counts[EntityType.ACCOUNT.value],
            "merchants": counts[EntityType.MERCHANT.value],
            "devices": counts[EntityType.DEVICE.value],
        }

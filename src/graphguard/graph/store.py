"""Event-time safe sliding-window transaction graph store with bounded k-hop extraction."""

from __future__ import annotations

import bisect
import heapq
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Protocol

import networkx as nx

from graphguard.logging_utils import hash_entity_id
from graphguard.schemas import EdgeType, EntityType, EventType, GraphConfig, TransactionEvent

_REVERSAL_EVENTS = frozenset({EventType.REFUND, EventType.REVERSAL, EventType.CHARGEBACK})


@dataclass(frozen=True)
class EdgeRecord:
    """Metadata for a single timestamped edge inside the active window."""

    timestamp: datetime
    u: str
    v: str
    key: int
    edge_type: EdgeType
    amount: float
    currency: str
    transaction_id: str


@dataclass
class NodeActivity:
    """Sorted event-time entity activity with role- and currency-aware tracking."""

    entity_type: EntityType
    timestamps: list[datetime] = field(default_factory=list)
    amounts: list[float] = field(default_factory=list)
    currencies: list[str] = field(default_factory=list)
    roles: list[str] = field(default_factory=list)
    event_types: list[EventType] = field(default_factory=list)
    total_amount: float = 0.0
    inflow_by_currency: dict[str, float] = field(default_factory=dict)
    outflow_by_currency: dict[str, float] = field(default_factory=dict)
    activity_by_currency: dict[str, float] = field(default_factory=dict)
    currencies_seen: set[str] = field(default_factory=set)
    refund_count: int = 0

    def _recompute_aggregates(self) -> None:
        inflow: dict[str, float] = defaultdict(float)
        outflow: dict[str, float] = defaultdict(float)
        act_curr: dict[str, float] = defaultdict(float)
        refunds = 0
        total = 0.0
        for amt, curr, role, ev_type in zip(
            self.amounts, self.currencies, self.roles, self.event_types, strict=True
        ):
            mag = abs(amt)
            act_curr[curr] += mag
            total += mag
            if role == "sender":
                outflow[curr] += mag
            elif role in {"receiver", "merchant"}:
                inflow[curr] += mag
            if ev_type in _REVERSAL_EVENTS:
                refunds += 1
        self.inflow_by_currency = dict(inflow)
        self.outflow_by_currency = dict(outflow)
        self.activity_by_currency = dict(act_curr)
        self.currencies_seen = set(act_curr.keys())
        self.refund_count = refunds
        self.total_amount = total

    def record(
        self,
        ts: datetime,
        amount: float,
        currency: str = "USD",
        role: str = "sender",
        event_type: EventType = EventType.PURCHASE,
    ) -> None:
        mag = abs(amount)
        if not self.timestamps or ts >= self.timestamps[-1]:
            self.timestamps.append(ts)
            self.amounts.append(amount)
            self.currencies.append(currency)
            self.roles.append(role)
            self.event_types.append(event_type)
        else:
            pos = bisect.bisect_right(self.timestamps, ts)
            self.timestamps.insert(pos, ts)
            self.amounts.insert(pos, amount)
            self.currencies.insert(pos, currency)
            self.roles.insert(pos, role)
            self.event_types.insert(pos, event_type)

        self.total_amount += mag
        self.currencies_seen.add(currency)
        self.activity_by_currency[currency] = self.activity_by_currency.get(currency, 0.0) + mag
        if role == "sender":
            self.outflow_by_currency[currency] = self.outflow_by_currency.get(currency, 0.0) + mag
        elif role in {"receiver", "merchant"}:
            self.inflow_by_currency[currency] = self.inflow_by_currency.get(currency, 0.0) + mag
        if event_type in _REVERSAL_EVENTS:
            self.refund_count += 1

    def prune_before(self, cutoff: datetime) -> None:
        if not self.timestamps or self.timestamps[0] >= cutoff:
            return
        idx = bisect.bisect_left(self.timestamps, cutoff)
        if idx <= 0:
            return
        self.timestamps = self.timestamps[idx:]
        self.amounts = self.amounts[idx:]
        self.currencies = self.currencies[idx:]
        self.roles = self.roles[idx:]
        self.event_types = self.event_types[idx:]
        self._recompute_aggregates()

    @property
    def has_mixed_currency(self) -> bool:
        """Whether more than one currency (or unknown alongside ISO) is present."""
        return len(self.currencies_seen) > 1


@dataclass
class EgoSubgraph:
    """Bounded k-hop subgraph centered around a transaction's observed entities."""

    graph: nx.MultiDiGraph
    seed_nodes: list[str]
    cold_start_entities: list[str]
    reference_time: datetime
    node_types: dict[str, EntityType]
    node_activity: dict[str, NodeActivity]
    account_node: str | None = None
    device_node: str | None = None
    counterparty_node: str | None = None
    truncated_neighbor_count: int = 0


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
    """NetworkX-backed event-time sliding-window graph with neighbor caps and replay."""

    def __init__(self, config: GraphConfig | None = None, hash_salt: str = "graphguard") -> None:
        self.config = config or GraphConfig()
        self.hash_salt = hash_salt
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._edge_heap: list[tuple[datetime, int, EdgeRecord]] = []
        self._edge_seq = 0
        self._node_types: dict[str, EntityType] = {}
        self._node_activity: dict[str, NodeActivity] = {}
        self._seen_tx_ids: deque[str] = deque()
        self._seen_tx_set: set[str] = set()
        self._max_seen_tx_cache = 200_000
        self._latest_time: datetime | None = None
        self._out_of_order_events = 0
        self._late_events_dropped = 0

    def normalize_entity(self, raw_id: str, entity_type: EntityType) -> str:
        """Return canonical graph node ID, optionally HMAC-pseudonymized."""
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
            currency=event.currency,
            event_type=event.event_type.value,
            channel=event.channel.value,
            transaction_id=event.transaction_id,
            is_current=False,
        )
        rec = EdgeRecord(
            timestamp=event.timestamp,
            u=u,
            v=v,
            key=key,
            edge_type=edge_type,
            amount=event.amount,
            currency=event.currency,
            transaction_id=event.transaction_id,
        )
        self._edge_seq += 1
        heapq.heappush(self._edge_heap, (event.timestamp, self._edge_seq, rec))

    def event_node_ids(self, event: TransactionEvent) -> tuple[str, str | None, str | None]:
        """Resolve canonical ``(account_node, device_node | None, counterparty_node | None)``."""
        acc_node = self.normalize_entity(event.account_id, EntityType.ACCOUNT)
        dev_node = (
            self.normalize_entity(event.device_id, EntityType.DEVICE)
            if event.device_id is not None
            else None
        )
        if event.target_account_id is not None:
            cp_node: str | None = self.normalize_entity(event.target_account_id, EntityType.ACCOUNT)
        elif event.merchant_id is not None:
            cp_node = self.normalize_entity(event.merchant_id, EntityType.MERCHANT)
        else:
            cp_node = None
        return acc_node, dev_node, cp_node

    def _mark_seen(self, transaction_id: str) -> None:
        self._seen_tx_set.add(transaction_id)
        self._seen_tx_ids.append(transaction_id)
        if len(self._seen_tx_ids) > self._max_seen_tx_cache:
            evicted_tx = self._seen_tx_ids.popleft()
            self._seen_tx_set.discard(evicted_tx)

    def add_transaction(self, event: TransactionEvent) -> None:
        """Ingest a validated transaction using event-time ordering and min-heap pruning.

        Missing ``device_id`` or counterparty fields never create synthetic nodes or edges.
        Events strictly older than ``latest_time - window_hours`` are dropped cleanly and
        counted in ``stats()['late_events_dropped']``.
        """
        if event.transaction_id in self._seen_tx_set:
            return
        self._mark_seen(event.transaction_id)

        if self._latest_time is not None:
            cutoff = self._latest_time - timedelta(hours=self.config.window_hours)
            if event.timestamp < cutoff:
                self._late_events_dropped += 1
                return
            if event.timestamp < self._latest_time:
                self._out_of_order_events += 1

        acc_node, dev_node, cp_node = self.event_node_ids(event)
        self._ensure_node(acc_node, EntityType.ACCOUNT)
        self._node_activity[acc_node].record(
            event.timestamp,
            event.amount,
            currency=event.currency,
            role="sender",
            event_type=event.event_type,
        )

        if dev_node is not None:
            self._ensure_node(dev_node, EntityType.DEVICE)
            self._node_activity[dev_node].record(
                event.timestamp,
                event.amount,
                currency=event.currency,
                role="device",
                event_type=event.event_type,
            )
            self._add_edge(acc_node, dev_node, EdgeType.USED_DEVICE, event)

        if cp_node is not None:
            is_transfer = event.target_account_id is not None
            cp_type = EntityType.ACCOUNT if is_transfer else EntityType.MERCHANT
            cp_role = "receiver" if is_transfer else "merchant"
            self._ensure_node(cp_node, cp_type)
            self._node_activity[cp_node].record(
                event.timestamp,
                event.amount,
                currency=event.currency,
                role=cp_role,
                event_type=event.event_type,
            )
            cp_edge_type = EdgeType.TRANSFERRED_TO if is_transfer else EdgeType.TRANSACTED_AT
            self._add_edge(acc_node, cp_node, cp_edge_type, event)

        if self._latest_time is None or event.timestamp > self._latest_time:
            self._latest_time = event.timestamp
        self.prune_window(self._latest_time)

    def replay_transactions(self, events: Iterable[TransactionEvent]) -> int:
        """Deterministically replay events sorted by ``(timestamp, transaction_id)``."""
        ordered = sorted(events, key=lambda e: (e.timestamp, e.transaction_id))
        for ev in ordered:
            self.add_transaction(ev)
        return len(ordered)

    def prune_window(self, reference_time: datetime) -> int:
        """Remove edges with event timestamp older than ``window_hours`` before cutoff."""
        cutoff = reference_time - timedelta(hours=self.config.window_hours)
        removed = 0
        touched_nodes: set[str] = set()

        while self._edge_heap and self._edge_heap[0][0] < cutoff:
            _, _, rec = heapq.heappop(self._edge_heap)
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

    def _incident_edges_capped(self, node_id: str) -> tuple[list[tuple[str, str, int, dict]], int]:
        if node_id not in self.graph:
            return [], 0
        incident: list[tuple[str, str, int, dict]] = []
        for u, v, k, data in self.graph.out_edges(node_id, keys=True, data=True):
            incident.append((u, v, k, data))
        for u, v, k, data in self.graph.in_edges(node_id, keys=True, data=True):
            if u != v:
                incident.append((u, v, k, data))
        incident.sort(key=lambda item: item[3]["timestamp"], reverse=True)
        cap = self.config.max_neighbors_per_hop
        dropped = max(0, len(incident) - cap)
        return incident[:cap], dropped

    def extract_ego_subgraph(
        self,
        event: TransactionEvent,
        include_event_edges: bool = True,
    ) -> EgoSubgraph:
        """Extract a bounded k-hop ego-subgraph around an event's observed entities."""
        acc_node, dev_node, cp_node = self.event_node_ids(event)
        cp_type = EntityType.ACCOUNT if event.target_account_id is not None else EntityType.MERCHANT

        seed_nodes = [acc_node]
        if dev_node is not None:
            seed_nodes.append(dev_node)
        if cp_node is not None:
            seed_nodes.append(cp_node)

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
        if dev_node is not None:
            _register_local_node(dev_node, EntityType.DEVICE)
        if cp_node is not None:
            _register_local_node(cp_node, cp_type)

        seen_edges: set[tuple[str, str, int]] = set()
        truncated_total = 0

        for _hop in range(self.config.k_hops):
            next_frontier: list[str] = []
            for nid in frontier:
                capped_edges, dropped = self._incident_edges_capped(nid)
                truncated_total += dropped
                for u, v, k, data in capped_edges:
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
            if dev_node is not None:
                sub.add_edge(
                    acc_node,
                    dev_node,
                    edge_type=EdgeType.USED_DEVICE.value,
                    timestamp=event.timestamp,
                    amount=event.amount,
                    currency=event.currency,
                    event_type=event.event_type.value,
                    channel=event.channel.value,
                    transaction_id=event.transaction_id,
                    is_current=True,
                )
            if cp_node is not None:
                cp_edge_type = (
                    EdgeType.TRANSFERRED_TO
                    if event.target_account_id is not None
                    else EdgeType.TRANSACTED_AT
                )
                sub.add_edge(
                    acc_node,
                    cp_node,
                    edge_type=cp_edge_type.value,
                    timestamp=event.timestamp,
                    amount=event.amount,
                    currency=event.currency,
                    event_type=event.event_type.value,
                    channel=event.channel.value,
                    transaction_id=event.transaction_id,
                    is_current=True,
                )

        return EgoSubgraph(
            graph=sub,
            seed_nodes=seed_nodes,
            cold_start_entities=cold_start_entities,
            reference_time=event.timestamp,
            node_types=local_types,
            node_activity=local_activity,
            account_node=acc_node,
            device_node=dev_node,
            counterparty_node=cp_node,
            truncated_neighbor_count=truncated_total,
        )

    def get_entity_neighborhood(self, entity_node_id: str) -> EgoSubgraph | None:
        """Inspect the active k-hop neighborhood for a known entity node ID."""
        if entity_node_id not in self.graph:
            return None
        etype = self._node_types[entity_node_id]
        ref_time = self._latest_time or (
            self._edge_heap[0][0] if self._edge_heap else datetime.now()
        )
        visited: set[str] = {entity_node_id}
        frontier: list[str] = [entity_node_id]
        sub = nx.MultiDiGraph()
        sub.add_node(entity_node_id, entity_type=etype.value)
        local_types = {entity_node_id: etype}
        local_activity = {entity_node_id: self._node_activity[entity_node_id]}
        seen_edges: set[tuple[str, str, int]] = set()
        truncated_total = 0

        for _hop in range(self.config.k_hops):
            next_frontier: list[str] = []
            for nid in frontier:
                capped_edges, dropped = self._incident_edges_capped(nid)
                truncated_total += dropped
                for u, v, k, data in capped_edges:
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
            account_node=entity_node_id if etype == EntityType.ACCOUNT else None,
            device_node=entity_node_id if etype == EntityType.DEVICE else None,
            counterparty_node=entity_node_id if etype == EntityType.MERCHANT else None,
            truncated_neighbor_count=truncated_total,
        )

    def stats(self) -> dict[str, int]:
        """Return active graph counts and event-time ordering diagnostics."""
        counts: dict[str, int] = defaultdict(int)
        for etype in self._node_types.values():
            counts[etype.value] += 1
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "accounts": counts[EntityType.ACCOUNT.value],
            "merchants": counts[EntityType.MERCHANT.value],
            "devices": counts[EntityType.DEVICE.value],
            "out_of_order_events": self._out_of_order_events,
            "late_events_dropped": self._late_events_dropped,
        }

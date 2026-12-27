"""Stage 1 high-recall, interpretable typed temporal motif ring candidate generator."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from datetime import datetime

import numpy as np

from graphguard.graph.store import InMemorySlidingGraphStore
from graphguard.schemas import (
    CounterEvidenceItem,
    EdgeType,
    EntityType,
    EvidenceItem,
    RingCandidate,
)


def _strip_prefix(node_id: str) -> str:
    return node_id.split(":", 1)[1] if ":" in node_id else node_id


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _stable_candidate_id(
    hypothesis: str, accounts: list[str], devices: list[str], merchants: list[str]
) -> str:
    key = (
        f"{hypothesis}|{'|'.join(sorted(accounts))}|"
        f"{'|'.join(sorted(devices))}|{'|'.join(sorted(merchants))}"
    )
    return f"rc_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]}"


class RingCandidateGenerator:
    """Discovers candidate coordinated groups from typed temporal graph motifs.

    Strictly separates candidate discovery from fraud confirmation: every candidate
    includes supporting event evidence, counter-evidence, and missing-field warnings.
    """

    def __init__(
        self,
        *,
        min_shared_accounts: int = 3,
        max_shared_device_accounts: int = 40,
        min_cycle_len: int = 3,
        max_cycle_len: int = 6,
        max_merchant_hub_degree: int = 60,
        dedup_jaccard: float = 0.5,
        household_span_hours: float = 6.0,
    ) -> None:
        self.min_shared_accounts = min_shared_accounts
        self.max_shared_device_accounts = max_shared_device_accounts
        self.min_cycle_len = min_cycle_len
        self.max_cycle_len = max_cycle_len
        self.max_merchant_hub_degree = max_merchant_hub_degree
        self.dedup_jaccard = dedup_jaccard
        self.household_span_hours = household_span_hours

    def discover(
        self,
        store: InMemorySlidingGraphStore,
        *,
        discovery_time: datetime | None = None,
        tx_scores: dict[str, float] | None = None,
    ) -> list[RingCandidate]:
        """Scan the active sliding-window graph and return deduplicated ring candidates."""
        g = store.graph
        if g.number_of_nodes() == 0:
            return []

        disc_ts = discovery_time or store._latest_time
        if disc_ts is None:
            return []

        # Index edges by transaction_id and by node for fast motif scanning
        tx_edges: dict[str, list[tuple[str, str, dict]]] = defaultdict(list)
        device_accounts: dict[str, set[str]] = defaultdict(set)
        device_txs: dict[str, set[str]] = defaultdict(set)
        transfer_adj: dict[str, list[tuple[str, dict]]] = defaultdict(list)
        merchant_accounts: dict[str, set[str]] = defaultdict(set)
        merchant_txs: dict[str, set[str]] = defaultdict(set)

        for u, v, data in g.edges(data=True):
            tx_id = str(data.get("transaction_id", ""))
            if tx_id:
                tx_edges[tx_id].append((u, v, data))
            etype = str(data.get("edge_type", ""))
            if etype == EdgeType.USED_DEVICE.value:
                device_accounts[v].add(u)
                if tx_id:
                    device_txs[v].add(tx_id)
            elif etype == EdgeType.TRANSFERRED_TO.value and u != v:
                transfer_adj[u].append((v, data))
            elif etype == EdgeType.TRANSACTED_AT.value:
                merchant_accounts[v].add(u)
                if tx_id:
                    merchant_txs[v].add(tx_id)

        raw_candidates: list[RingCandidate] = []
        raw_candidates.extend(
            self._discover_shared_device_clusters(
                store, device_accounts, device_txs, tx_edges, disc_ts, tx_scores
            )
        )
        raw_candidates.extend(
            self._discover_directed_transfer_cycles(transfer_adj, tx_edges, disc_ts, tx_scores)
        )
        raw_candidates.extend(
            self._discover_merchant_collusion(
                store, merchant_accounts, merchant_txs, tx_edges, disc_ts, tx_scores
            )
        )

        return self._deduplicate(raw_candidates)

    def _build_evidence_for_txs(
        self,
        tx_ids: set[str],
        tx_edges: dict[str, list[tuple[str, str, dict]]],
        max_items: int = 20,
    ) -> tuple[
        list[EvidenceItem], list[datetime], list[float], set[str], set[str], set[str], set[str]
    ]:
        evidence: list[EvidenceItem] = []
        timestamps: list[datetime] = []
        amounts: list[float] = []
        accounts: set[str] = set()
        devices: set[str] = set()
        merchants: set[str] = set()
        currencies: set[str] = set()

        for tid in sorted(tx_ids):
            edges = tx_edges.get(tid, [])
            if not edges:
                continue
            for u, v, data in edges:
                ts = data.get("timestamp")
                if ts is not None:
                    timestamps.append(ts)
                currencies.add(str(data.get("currency", "UNK")))
                etype = str(data.get("edge_type", ""))
                if u.startswith(f"{EntityType.ACCOUNT.value}:"):
                    accounts.add(_strip_prefix(u))
                if v.startswith(f"{EntityType.ACCOUNT.value}:"):
                    accounts.add(_strip_prefix(v))
                elif v.startswith(f"{EntityType.DEVICE.value}:"):
                    devices.add(_strip_prefix(v))
                elif v.startswith(f"{EntityType.MERCHANT.value}:"):
                    merchants.add(_strip_prefix(v))

                if etype != EdgeType.USED_DEVICE.value or len(edges) == 1:
                    amounts.append(abs(float(data.get("amount", 0.0))))
                if len(evidence) < max_items and ts is not None:
                    evidence.append(
                        EvidenceItem(
                            transaction_id=tid,
                            timestamp=ts,
                            relation=etype,
                            source_id=u,
                            target_id=v,
                            amount=float(data.get("amount", 0.0)),
                            currency=str(data.get("currency", "UNK")),
                            event_type=str(data.get("event_type", "unknown")),
                        )
                    )
        return evidence, timestamps, amounts, accounts, devices, merchants, currencies

    def _discover_shared_device_clusters(
        self,
        store: InMemorySlidingGraphStore,
        device_accounts: dict[str, set[str]],
        device_txs: dict[str, set[str]],
        tx_edges: dict[str, list[tuple[str, str, dict]]],
        disc_ts: datetime,
        tx_scores: dict[str, float] | None,
    ) -> list[RingCandidate]:
        out: list[RingCandidate] = []
        for dev_node, acc_nodes in sorted(device_accounts.items()):
            if len(acc_nodes) < self.min_shared_accounts:
                continue
            if len(acc_nodes) > self.max_shared_device_accounts:
                continue
            tx_ids = device_txs[dev_node]
            if not tx_ids:
                continue
            ev_items, ts_list, amts, accs, devs, mers, currs = self._build_evidence_for_txs(
                tx_ids, tx_edges
            )
            if not ts_list or len(accs) < self.min_shared_accounts:
                continue
            first_seen, last_seen = min(ts_list), max(ts_list)
            span_hours = (last_seen - first_seen).total_seconds() / 3600.0
            amt_cv = float(np.std(amts) / max(float(np.mean(amts)), 1e-6)) if len(amts) > 1 else 0.0

            counter: list[CounterEvidenceItem] = []
            if span_hours >= self.household_span_hours:
                counter.append(
                    CounterEvidenceItem(
                        code="wide_temporal_span",
                        description=(
                            f"Shared device activity spans {span_hours:.1f}h; "
                            "consistent with possible legitimate household/office device sharing."
                        ),
                        severity="warning",
                    )
                )
            for mer in mers:
                mer_node = f"{EntityType.MERCHANT.value}:{mer}"
                if (
                    mer_node in store.graph
                    and store.graph.degree(mer_node) >= self.max_merchant_hub_degree
                ):
                    counter.append(
                        CounterEvidenceItem(
                            code="high_degree_merchant_overlap",
                            description=f"Overlaps hub merchant {mer_node}.",
                            severity="info",
                        )
                    )
                    break

            score_vals = [tx_scores[t] for t in tx_ids if tx_scores and t in tx_scores]
            motif_feats = {
                "shared_device_ratio": 1.0,
                "amount_cv": round(amt_cv, 4),
                "span_hours": round(span_hours, 3),
                "mean_member_tx_score": round(float(np.mean(score_vals)), 5) if score_vals else 0.0,
                "max_member_tx_score": round(float(np.max(score_vals)), 5) if score_vals else 0.0,
            }
            missing = ["currency"] if "UNK" in currs else []
            out.append(
                RingCandidate(
                    candidate_id=_stable_candidate_id(
                        "shared_device_ato", sorted(accs), sorted(devs), sorted(mers)
                    ),
                    discovery_time=disc_ts,
                    first_seen=first_seen,
                    last_seen=last_seen,
                    ring_type_hypothesis="shared_device_ato",
                    member_accounts=sorted(accs),
                    member_devices=sorted(devs),
                    member_merchants=sorted(mers),
                    transaction_ids=sorted(tx_ids),
                    motif_features=motif_feats,
                    supporting_evidence=ev_items,
                    counter_evidence=counter,
                    missing_fields=missing,
                )
            )
        return out

    def _discover_directed_transfer_cycles(
        self,
        transfer_adj: dict[str, list[tuple[str, dict]]],
        tx_edges: dict[str, list[tuple[str, str, dict]]],
        disc_ts: datetime,
        tx_scores: dict[str, float] | None,
    ) -> list[RingCandidate]:
        seen_cycle_node_sets: set[frozenset[str]] = set()
        out: list[RingCandidate] = []

        # Deduplicate repeated edges between same (u, v) keeping earliest timestamp per search
        nodes_sorted = sorted(transfer_adj.keys())
        for start in nodes_sorted:
            # Bounded DFS looking for simple directed cycles start -> ... -> start
            stack: list[tuple[list[str], list[dict]]] = [([start], [])]
            while stack:
                path, edge_datas = stack.pop()
                curr = path[-1]
                for nxt, data in transfer_adj.get(curr, []):
                    if nxt == start and len(path) >= self.min_cycle_len:
                        cycle_set = frozenset(path)
                        if cycle_set in seen_cycle_node_sets:
                            continue
                        seen_cycle_node_sets.add(cycle_set)
                        cycle_edges = edge_datas + [data]
                        tx_ids = {
                            str(d.get("transaction_id", ""))
                            for d in cycle_edges
                            if d.get("transaction_id")
                        }
                        # Pull parallel/pass-through transfers strictly inside cycle accounts
                        for u in cycle_set:
                            for v, d2 in transfer_adj.get(u, []):
                                if v in cycle_set and d2.get("transaction_id"):
                                    tx_ids.add(str(d2["transaction_id"]))
                        ev_items, ts_list, amts, accs, devs, mers, currs = (
                            self._build_evidence_for_txs(tx_ids, tx_edges)
                        )
                        if not ts_list:
                            continue
                        first_seen, last_seen = min(ts_list), max(ts_list)
                        hop_amts = [abs(float(d.get("amount", 0.0))) for d in cycle_edges]
                        flow_ratio = hop_amts[-1] / max(hop_amts[0], 1e-6) if hop_amts else 0.0
                        amt_cv = (
                            float(np.std(amts) / max(float(np.mean(amts)), 1e-6))
                            if len(amts) > 1
                            else 0.0
                        )

                        # Check temporal monotonicity along directed cycle hops
                        hop_ts = [
                            d.get("timestamp")
                            for d in cycle_edges
                            if d.get("timestamp") is not None
                        ]
                        is_time_ordered = all(
                            hop_ts[i] <= hop_ts[i + 1] for i in range(len(hop_ts) - 1)
                        )

                        counter: list[CounterEvidenceItem] = []
                        if amt_cv < 0.01 and len(amts) >= 3:
                            counter.append(
                                CounterEvidenceItem(
                                    code="symmetric_fixed_amounts",
                                    description=(
                                        "Directed cycle uses nearly identical fixed amounts; "
                                        "may reflect recurring treasury or settlement flows."
                                    ),
                                    severity="warning",
                                )
                            )
                        if not devs:
                            counter.append(
                                CounterEvidenceItem(
                                    code="missing_device_id",
                                    description="No device IDs observed across cycle transfers.",
                                    severity="warning",
                                )
                            )
                        if not is_time_ordered:
                            counter.append(
                                CounterEvidenceItem(
                                    code="non_monotonic_cycle_order",
                                    description="Cycle hop timestamps are not strictly sequential.",
                                    severity="info",
                                )
                            )

                        score_vals = [tx_scores[t] for t in tx_ids if tx_scores and t in tx_scores]
                        missing = []
                        if not devs:
                            missing.append("device_id")
                        if "UNK" in currs:
                            missing.append("currency")

                        out.append(
                            RingCandidate(
                                candidate_id=_stable_candidate_id(
                                    "mule_chain", sorted(accs), sorted(devs), sorted(mers)
                                ),
                                discovery_time=disc_ts,
                                first_seen=first_seen,
                                last_seen=last_seen,
                                ring_type_hypothesis="mule_chain",
                                member_accounts=sorted(accs),
                                member_devices=sorted(devs),
                                member_merchants=sorted(mers),
                                transaction_ids=sorted(tx_ids),
                                motif_features={
                                    "directed_cycle_len": float(len(path)),
                                    "amount_flow_ratio": round(flow_ratio, 4),
                                    "amount_cv": round(amt_cv, 4),
                                    "is_time_ordered": 1.0 if is_time_ordered else 0.0,
                                    "shared_device_ratio": 1.0
                                    if (devs and len(devs) < len(accs))
                                    else 0.0,
                                    "mean_member_tx_score": round(float(np.mean(score_vals)), 5)
                                    if score_vals
                                    else 0.0,
                                    "max_member_tx_score": round(float(np.max(score_vals)), 5)
                                    if score_vals
                                    else 0.0,
                                },
                                supporting_evidence=ev_items,
                                counter_evidence=counter,
                                missing_fields=missing,
                            )
                        )
                        if len(out) >= 100:
                            return out
                    elif nxt not in path and nxt > start and len(path) < self.max_cycle_len:
                        # nxt > start canonicalizes each cycle to start at its smallest node ID
                        stack.append((path + [nxt], edge_datas + [data]))
        return out

    def _discover_merchant_collusion(
        self,
        store: InMemorySlidingGraphStore,
        merchant_accounts: dict[str, set[str]],
        merchant_txs: dict[str, set[str]],
        tx_edges: dict[str, list[tuple[str, str, dict]]],
        disc_ts: datetime,
        tx_scores: dict[str, float] | None,
    ) -> list[RingCandidate]:
        out: list[RingCandidate] = []
        for mer_node, acc_nodes in sorted(merchant_accounts.items()):
            if len(acc_nodes) < self.min_shared_accounts:
                continue
            if store.graph.degree(mer_node) > self.max_merchant_hub_degree:
                continue
            tx_ids = merchant_txs[mer_node]
            ev_items, ts_list, amts, accs, devs, mers, currs = self._build_evidence_for_txs(
                tx_ids, tx_edges
            )
            if not ts_list or not devs:
                continue
            # Require genuine device sharing across the merchant's accounts (not unrelated shoppers)
            if len(devs) >= len(accs):
                continue
            first_seen, last_seen = min(ts_list), max(ts_list)
            span_hours = (last_seen - first_seen).total_seconds() / 3600.0
            amt_cv = float(np.std(amts) / max(float(np.mean(amts)), 1e-6)) if len(amts) > 1 else 0.0
            shared_ratio = max(0.0, 1.0 - (len(devs) / max(len(accs), 1)))

            counter: list[CounterEvidenceItem] = []
            if span_hours >= self.household_span_hours:
                counter.append(
                    CounterEvidenceItem(
                        code="wide_temporal_span",
                        description=f"Merchant cluster spans {span_hours:.1f}h.",
                        severity="info",
                    )
                )

            score_vals = [tx_scores[t] for t in tx_ids if tx_scores and t in tx_scores]
            out.append(
                RingCandidate(
                    candidate_id=_stable_candidate_id(
                        "merchant_collusion", sorted(accs), sorted(devs), sorted(mers)
                    ),
                    discovery_time=disc_ts,
                    first_seen=first_seen,
                    last_seen=last_seen,
                    ring_type_hypothesis="merchant_collusion",
                    member_accounts=sorted(accs),
                    member_devices=sorted(devs),
                    member_merchants=sorted(mers),
                    transaction_ids=sorted(tx_ids),
                    motif_features={
                        "shared_device_ratio": round(shared_ratio, 4),
                        "amount_cv": round(amt_cv, 4),
                        "span_hours": round(span_hours, 3),
                        "mean_member_tx_score": round(float(np.mean(score_vals)), 5)
                        if score_vals
                        else 0.0,
                        "max_member_tx_score": round(float(np.max(score_vals)), 5)
                        if score_vals
                        else 0.0,
                    },
                    supporting_evidence=ev_items,
                    counter_evidence=counter,
                    missing_fields=["currency"] if "UNK" in currs else [],
                )
            )
        return out

    def _deduplicate(self, candidates: list[RingCandidate]) -> list[RingCandidate]:
        """Merge heavily overlapping candidates while preserving earliest discovery time."""
        # Prefer richer hypotheses (merchant_collusion / mule_chain) before broad shared_device
        priority = {"merchant_collusion": 0, "mule_chain": 1, "shared_device_ato": 2}
        ordered = sorted(
            candidates,
            key=lambda c: (priority.get(c.ring_type_hypothesis, 9), -len(c.transaction_ids)),
        )
        kept: list[RingCandidate] = []
        for cand in ordered:
            c_accs = set(cand.member_accounts)
            c_txs = set(cand.transaction_ids)
            merged = False
            for idx, ex in enumerate(kept):
                if ex.ring_type_hypothesis != cand.ring_type_hypothesis:
                    continue
                if (
                    _jaccard(c_accs, set(ex.member_accounts)) >= self.dedup_jaccard
                    or _jaccard(c_txs, set(ex.transaction_ids)) >= self.dedup_jaccard
                ):
                    merged_accs = sorted(set(ex.member_accounts) | c_accs)
                    merged_devs = sorted(set(ex.member_devices) | set(cand.member_devices))
                    merged_mers = sorted(set(ex.member_merchants) | set(cand.member_merchants))
                    merged_txs = sorted(set(ex.transaction_ids) | c_txs)
                    seen_ev = {e.transaction_id for e in ex.supporting_evidence}
                    ev_all = list(ex.supporting_evidence) + [
                        e for e in cand.supporting_evidence if e.transaction_id not in seen_ev
                    ]
                    seen_ce = {ce.code for ce in ex.counter_evidence}
                    ce_all = list(ex.counter_evidence) + [
                        ce for ce in cand.counter_evidence if ce.code not in seen_ce
                    ]
                    kept[idx] = ex.model_copy(
                        update={
                            "first_seen": min(ex.first_seen, cand.first_seen),
                            "last_seen": max(ex.last_seen, cand.last_seen),
                            "discovery_time": min(ex.discovery_time, cand.discovery_time),
                            "member_accounts": merged_accs,
                            "member_devices": merged_devs,
                            "member_merchants": merged_mers,
                            "transaction_ids": merged_txs,
                            "supporting_evidence": ev_all[:25],
                            "counter_evidence": ce_all,
                        }
                    )
                    merged = True
                    break
            if not merged:
                kept.append(cand)
        return kept

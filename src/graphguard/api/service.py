"""Thread-safe inference service with SQLite durability, calibration, and ring discovery."""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch

from graphguard.graph.features import extract_tabular_features, extract_transaction_features
from graphguard.graph.pyg_converter import (
    subgraph_to_directed_typed_pyg,
    subgraph_to_hetero_pyg,
    subgraph_to_pyg,
)
from graphguard.graph.store import InMemorySlidingGraphStore
from graphguard.logging_utils import get_logger
from graphguard.models.explainer import explain_transaction
from graphguard.models.pipeline import LoadedArtifacts, load_artifacts
from graphguard.rings import RingCandidateGenerator, RingCandidateRanker
from graphguard.schemas import (
    EdgeType,
    EntityType,
    FraudAlert,
    RingCandidate,
    RingDispositionRecord,
    RingDispositionRequest,
    RingExplanation,
    RiskScoreResponse,
    SubgraphEdge,
    SubgraphNode,
    TransactionEvent,
)
from graphguard.storage import SQLiteStateStore

logger = get_logger("graphguard.service")


class GraphGuardInferenceService:
    """Incremental transaction scoring and ring-candidate engine with durable replay."""

    def __init__(
        self,
        artifacts: LoadedArtifacts,
        alert_log_path: str | Path = "logs/alerts.jsonl",
        risk_threshold: float | None = None,
        hash_salt: str = "graphguard-default-salt",
        state_db_path: str | Path | None = None,
    ) -> None:
        self.artifacts = artifacts
        self.store = InMemorySlidingGraphStore(artifacts.graph_config, hash_salt=hash_salt)
        default_thr = (
            artifacts.frozen_threshold
            if artifacts.frozen_threshold is not None
            else artifacts.model_config.risk_threshold
        )
        self.risk_threshold = risk_threshold if risk_threshold is not None else default_thr
        self.alert_log_path = Path(alert_log_path)
        self.alert_log_path.parent.mkdir(parents=True, exist_ok=True)

        self.ring_generator = RingCandidateGenerator()
        self.ring_ranker = RingCandidateRanker()

        self._lock = threading.Lock()
        self._alerts: deque[FraudAlert] = deque(maxlen=500)
        self._rings: dict[str, RingCandidate] = {}
        self._tx_scores: dict[str, float] = {}
        self._idempotency_queue: deque[str] = deque(maxlen=50_000)
        self._idempotency_cache: dict[str, RiskScoreResponse] = {}
        self._latencies_ms: deque[float] = deque(maxlen=5_000)
        self._total_scored = 0
        self._total_flagged = 0

        self.state_store: SQLiteStateStore | None = (
            SQLiteStateStore(state_db_path) if state_db_path else None
        )
        if self.state_store is not None:
            self._replay_from_sqlite()

    def _replay_from_sqlite(self) -> None:
        assert self.state_store is not None
        latest = self.state_store.get_latest_event_time()
        if latest is not None:
            cutoff = latest - timedelta(hours=self.artifacts.graph_config.window_hours)
            events = self.state_store.load_events_since(cutoff)
            replayed = self.store.replay_transactions(events)
            logger.info("Replayed %d active-window events from SQLite ledger.", replayed)
        for alert in self.state_store.list_alerts(limit=500):
            self._alerts.append(alert)
        for cand in self.state_store.list_ring_candidates(limit=500):
            self._rings[cand.candidate_id] = cand

    def close(self) -> None:
        """Close underlying durable storage connections cleanly."""
        if self.state_store is not None:
            self.state_store.close()

    @classmethod
    def from_artifact_dir(
        cls,
        artifact_dir: str | Path,
        alert_log_path: str | Path = "logs/alerts.jsonl",
        risk_threshold: float | None = None,
        hash_salt: str = "graphguard-default-salt",
        state_db_path: str | Path | None = None,
        verify_checksums: bool = True,
    ) -> GraphGuardInferenceService:
        """Load trained artifacts (verifying SHA-256 checksums) and initialize service."""
        artifacts = load_artifacts(artifact_dir, verify_checksums=verify_checksums)
        return cls(
            artifacts=artifacts,
            alert_log_path=alert_log_path,
            risk_threshold=risk_threshold,
            hash_salt=hash_salt,
            state_db_path=state_db_path,
        )

    def _record_cache(self, tx_id: str, response: RiskScoreResponse) -> None:
        if tx_id not in self._idempotency_cache:
            if len(self._idempotency_queue) == self._idempotency_queue.maxlen:
                evicted = self._idempotency_queue.popleft()
                self._idempotency_cache.pop(evicted, None)
            self._idempotency_queue.append(tx_id)
        self._idempotency_cache[tx_id] = response
        if self.state_store is not None:
            self.state_store.put_cached_response(response)

    def _lookup_cache(self, tx_id: str) -> RiskScoreResponse | None:
        cached = self._idempotency_cache.get(tx_id)
        if cached is not None:
            return cached
        if self.state_store is not None:
            persisted = self.state_store.get_cached_response(tx_id)
            if persisted is not None:
                self._idempotency_cache[tx_id] = persisted
                return persisted
        return None

    def _emit_alert(self, event: TransactionEvent, response: RiskScoreResponse) -> FraudAlert:
        reasons = (
            [
                f"{fc.feature}={fc.value:g} ({fc.contribution:+.2f})"
                for fc in response.explanation.top_features[:3]
            ]
            if response.explanation
            else []
        )
        flagged_entities = [event.account_id]
        if event.device_id:
            flagged_entities.append(event.device_id)
        if event.merchant_id:
            flagged_entities.append(event.merchant_id)
        if event.target_account_id:
            flagged_entities.append(event.target_account_id)

        alert = FraudAlert(
            alert_id=f"alert_{uuid.uuid4().hex[:12]}",
            transaction_id=event.transaction_id,
            timestamp=event.timestamp,
            account_id=event.account_id,
            risk_score=response.risk_score,
            calibration_status=response.calibration_status,
            top_reasons=reasons,
            flagged_entities=flagged_entities,
        )
        self._alerts.appendleft(alert)
        if self.state_store is not None:
            self.state_store.record_alert(alert)
        with self.alert_log_path.open("a", encoding="utf-8") as f:
            f.write(alert.model_dump_json() + "\n")
        return alert

    def _build_pyg_for_arch(self, sub: Any) -> Any:
        arch = self.artifacts.gnn_arch
        if arch == "hetero_sage":
            wrapped = subgraph_to_hetero_pyg(sub)
            wrapped.data.acc_idx = torch.tensor([wrapped.account_idx], dtype=torch.long)
            wrapped.data.dev_idx = torch.tensor([wrapped.device_idx], dtype=torch.long)
            wrapped.data.cp_idx = torch.tensor([wrapped.counterparty_idx], dtype=torch.long)
            wrapped.data.cp_is_account = torch.tensor(
                [1 if wrapped.cp_is_account else 0], dtype=torch.long
            )
            return wrapped
        wrapped = subgraph_to_directed_typed_pyg(sub) if arch == "rgcn" else subgraph_to_pyg(sub)
        wrapped.data.acc_idx = torch.tensor([wrapped.account_idx], dtype=torch.long)
        wrapped.data.dev_idx = torch.tensor([wrapped.device_idx], dtype=torch.long)
        wrapped.data.cp_idx = torch.tensor([wrapped.counterparty_idx], dtype=torch.long)
        return wrapped

    def score_transaction(
        self,
        event: TransactionEvent,
        include_explanation: bool = True,
        update_graph: bool = True,
    ) -> RiskScoreResponse:
        """Score a single transaction event incrementally with idempotency and calibration."""
        with self._lock:
            cached = self._lookup_cache(event.transaction_id)
            if cached is not None:
                return cached

            start_ns = time.perf_counter_ns()
            sub = self.store.extract_ego_subgraph(event, include_event_edges=True)
            tab_x = extract_tabular_features(event)
            graph_x = extract_transaction_features(event, sub)
            pyg_wrapped = self._build_pyg_for_arch(sub)

            batch = self.artifacts.scale_pyg_data(pyg_wrapped.data)
            with torch.no_grad():
                emb = self.artifacts.gnn_model.encode_triplets(batch).squeeze(0).numpy()

            hybrid_row = np.concatenate([graph_x, emb], axis=0)
            raw_prob = float(
                self.artifacts.xgb_model.predict_proba(hybrid_row.reshape(1, -1))[0, 1]
            )
            raw_prob = min(max(raw_prob, 0.0), 1.0)
            cal_prob, cal_status = self.artifacts.calibrate_score(raw_prob)
            is_flagged = cal_prob >= self.risk_threshold

            explanation: RingExplanation | None = None
            if include_explanation or is_flagged:
                explanation = explain_transaction(
                    artifacts=self.artifacts,
                    subgraph=sub,
                    pyg_wrapped=pyg_wrapped,
                    tab_x=tab_x,
                    hybrid_row=hybrid_row,
                    risk_score=cal_prob,
                    event=event,
                )

            if update_graph:
                self.store.add_transaction(event)
                if self.state_store is not None:
                    self.state_store.record_event(event)

            if len(self._tx_scores) > 100_000:
                self._tx_scores.clear()
            self._tx_scores[event.transaction_id] = cal_prob

            latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 3)
            self._latencies_ms.append(latency_ms)
            self._total_scored += 1

            response = RiskScoreResponse(
                transaction_id=event.transaction_id,
                risk_score=round(cal_prob, 6),
                raw_score=round(raw_prob, 6),
                calibration_status=cal_status,
                is_flagged=is_flagged,
                threshold=self.risk_threshold,
                model_version=self.artifacts.model_version,
                latency_ms=latency_ms,
                cold_start_entities=sub.cold_start_entities,
                missing_fields=event.missing_identity_fields(),
                truncated_neighbors=sub.truncated_neighbor_count,
                explanation=explanation if include_explanation else None,
            )

            if is_flagged:
                self._total_flagged += 1
                self._emit_alert(
                    event,
                    response.model_copy(update={"explanation": explanation}),
                )

            self._record_cache(event.transaction_id, response)
            return response

    def score_batch(
        self,
        events: list[TransactionEvent],
        include_explanation: bool = False,
        update_graph: bool = True,
    ) -> list[RiskScoreResponse]:
        """Score a batch of transactions sequentially in chronological order."""
        ordered = sorted(events, key=lambda e: (e.timestamp, e.transaction_id))
        return [
            self.score_transaction(
                event,
                include_explanation=include_explanation,
                update_graph=update_graph,
            )
            for event in ordered
        ]

    def discover_ring_candidates(
        self, refresh: bool = True, limit: int = 50
    ) -> list[RingCandidate]:
        """Run Stage 1 motif discovery + Stage 2 ranking over the active graph window."""
        with self._lock:
            if refresh:
                raw = self.ring_generator.discover(self.store, tx_scores=self._tx_scores)
                scored = self.ring_ranker.score_candidates(raw, tx_scores=self._tx_scores)
                merged_map: dict[str, RingCandidate] = dict(self._rings)
                for cand in scored:
                    existing = merged_map.get(cand.candidate_id)
                    if existing is not None:
                        cand = cand.model_copy(
                            update={
                                "discovery_time": min(existing.discovery_time, cand.discovery_time),
                                "disposition": existing.disposition,
                            }
                        )
                    merged_map[cand.candidate_id] = cand
                # Deduplicate across evolving snapshots, keeping dispositions and first discovery
                deduped = self.ring_generator._deduplicate(list(merged_map.values()))
                # Keep the highest score among any merged snapshots
                self._rings = {}
                for cand in deduped:
                    self._rings[cand.candidate_id] = cand
                    if self.state_store is not None:
                        self.state_store.upsert_ring_candidate(cand)
            candidates = sorted(
                self._rings.values(),
                key=lambda c: (c.risk_score, c.discovery_time),
                reverse=True,
            )
            return candidates[:limit]

    def get_ring_candidate(self, candidate_id: str) -> RingCandidate | None:
        with self._lock:
            cand = self._rings.get(candidate_id)
            if cand is not None:
                return cand
            if self.state_store is not None:
                return self.state_store.get_ring_candidate(candidate_id)
            return None

    def update_ring_disposition(
        self, candidate_id: str, req: RingDispositionRequest
    ) -> RingDispositionRecord | None:
        """Record an analyst disposition for a ring candidate (never auto-retrains)."""
        with self._lock:
            cand = self._rings.get(candidate_id)
            if cand is None and self.state_store is not None:
                cand = self.state_store.get_ring_candidate(candidate_id)
            if cand is None:
                return None

            rec = RingDispositionRecord(
                disposition_id=f"disp_{uuid.uuid4().hex[:12]}",
                candidate_id=candidate_id,
                disposition=req.disposition,
                analyst_id=req.analyst_id,
                note=req.note,
                created_at=datetime.now(tz=UTC),
            )
            self._rings[candidate_id] = cand.model_copy(update={"disposition": req.disposition})
            if self.state_store is not None:
                self.state_store.record_disposition(rec)
            return rec

    def get_entity_subgraph(self, entity_type: EntityType, raw_id: str) -> RingExplanation | None:
        """Retrieve the current active k-hop neighborhood for an entity."""
        with self._lock:
            node_id = self.store.normalize_entity(raw_id, entity_type)
            sub = self.store.get_entity_neighborhood(node_id)
            if sub is None:
                return None

            nodes = [
                SubgraphNode(
                    node_id=nid,
                    entity_type=sub.node_types.get(nid, EntityType.ACCOUNT),
                    degree=sub.graph.degree(nid),
                    recent_tx_count=(
                        len(sub.node_activity[nid].timestamps) if nid in sub.node_activity else 0
                    ),
                    is_target=(nid == node_id),
                )
                for nid in sub.graph.nodes()
            ]
            edges = [
                SubgraphEdge(
                    source=u,
                    target=v,
                    edge_type=EdgeType(str(data.get("edge_type", EdgeType.TRANSACTED_AT.value))),
                    weight=1.0,
                    importance=0.5,
                    last_seen=data.get("timestamp"),
                )
                for u, v, data in sub.graph.edges(data=True)
            ]
            return RingExplanation(
                top_features=[],
                suspicious_edges=edges[:50],
                subgraph_nodes=nodes[:50],
                edge_saliency_source="unscored_neighborhood",
                truncated_neighbors=sub.truncated_neighbor_count,
                summary=(
                    f"Active k-hop neighborhood for {node_id} "
                    f"({len(nodes)} nodes, {len(edges)} edges, "
                    f"truncated={sub.truncated_neighbor_count})"
                ),
            )

    def get_recent_alerts(self, limit: int = 50) -> list[FraudAlert]:
        """Return the most recent flagged alerts."""
        with self._lock:
            return list(self._alerts)[:limit]

    def runtime_stats(self) -> dict[str, Any]:
        """Return live serving, calibration, durability, latency, and graph statistics."""
        with self._lock:
            lat = list(self._latencies_ms)
            p50 = float(np.percentile(lat, 50)) if lat else 0.0
            p95 = float(np.percentile(lat, 95)) if lat else 0.0
            return {
                "model_version": self.artifacts.model_version,
                "gnn_arch": self.artifacts.gnn_arch,
                "calibration_status": (
                    self.artifacts.calibrator.status
                    if self.artifacts.calibrator
                    else "uncalibrated"
                ),
                "risk_threshold": self.risk_threshold,
                "total_scored": self._total_scored,
                "total_flagged": self._total_flagged,
                "active_ring_candidates": len(self._rings),
                "durable_state_enabled": self.state_store is not None,
                "verified_artifact_files": self.artifacts.verified_files or [],
                "p50_latency_ms": round(p50, 3),
                "p95_latency_ms": round(p95, 3),
                "graph_stats": self.store.stats(),
                "training_metrics": self.artifacts.metrics,
            }

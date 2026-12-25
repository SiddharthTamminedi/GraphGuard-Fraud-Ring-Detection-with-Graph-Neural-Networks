"""Thread-safe real-time inference service wrapping GraphStore, GNN, XGBoost, and alerts."""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from graphguard.graph.features import extract_tabular_features, extract_transaction_features
from graphguard.graph.pyg_converter import subgraph_to_pyg
from graphguard.graph.store import InMemorySlidingGraphStore
from graphguard.logging_utils import get_logger
from graphguard.models.explainer import explain_transaction
from graphguard.models.pipeline import LoadedArtifacts, load_artifacts
from graphguard.schemas import (
    EdgeType,
    EntityType,
    FraudAlert,
    RingExplanation,
    RiskScoreResponse,
    SubgraphEdge,
    SubgraphNode,
    TransactionEvent,
)

logger = get_logger("graphguard.service")


class GraphGuardInferenceService:
    """Incremental transaction scoring engine with idempotency and JSONL alerting."""

    def __init__(
        self,
        artifacts: LoadedArtifacts,
        alert_log_path: str | Path = "logs/alerts.jsonl",
        risk_threshold: float | None = None,
        hash_salt: str = "graphguard-default-salt",
    ) -> None:
        self.artifacts = artifacts
        self.store = InMemorySlidingGraphStore(artifacts.graph_config, hash_salt=hash_salt)
        self.risk_threshold = (
            risk_threshold if risk_threshold is not None else artifacts.model_config.risk_threshold
        )
        self.alert_log_path = Path(alert_log_path)
        self.alert_log_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._alerts: deque[FraudAlert] = deque(maxlen=500)
        self._idempotency_queue: deque[str] = deque(maxlen=50_000)
        self._idempotency_cache: dict[str, RiskScoreResponse] = {}
        self._latencies_ms: deque[float] = deque(maxlen=5_000)
        self._total_scored = 0
        self._total_flagged = 0

    @classmethod
    def from_artifact_dir(
        cls,
        artifact_dir: str | Path,
        alert_log_path: str | Path = "logs/alerts.jsonl",
        risk_threshold: float | None = None,
        hash_salt: str = "graphguard-default-salt",
    ) -> GraphGuardInferenceService:
        """Load trained artifacts from disk and initialize the inference service."""
        artifacts = load_artifacts(artifact_dir)
        return cls(
            artifacts=artifacts,
            alert_log_path=alert_log_path,
            risk_threshold=risk_threshold,
            hash_salt=hash_salt,
        )

    def _record_cache(self, tx_id: str, response: RiskScoreResponse) -> None:
        if tx_id not in self._idempotency_cache:
            if len(self._idempotency_queue) == self._idempotency_queue.maxlen:
                evicted = self._idempotency_queue.popleft()
                self._idempotency_cache.pop(evicted, None)
            self._idempotency_queue.append(tx_id)
        self._idempotency_cache[tx_id] = response

    def _emit_alert(self, event: TransactionEvent, response: RiskScoreResponse) -> FraudAlert:
        reasons = (
            [
                f"{fc.feature}={fc.value:g} ({fc.contribution:+.2f})"
                for fc in response.explanation.top_features[:3]
            ]
            if response.explanation
            else []
        )
        flagged_entities = [event.account_id, event.device_id]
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
            top_reasons=reasons,
            flagged_entities=flagged_entities,
        )
        self._alerts.appendleft(alert)
        with self.alert_log_path.open("a", encoding="utf-8") as f:
            f.write(alert.model_dump_json() + "\n")
        return alert

    def score_transaction(
        self,
        event: TransactionEvent,
        include_explanation: bool = True,
        update_graph: bool = True,
    ) -> RiskScoreResponse:
        """Score a single transaction event incrementally in near real time."""
        with self._lock:
            cached = self._idempotency_cache.get(event.transaction_id)
            if cached is not None:
                return cached

            start_ns = time.perf_counter_ns()
            sub = self.store.extract_ego_subgraph(event, include_event_edges=True)
            tab_x = extract_tabular_features(event)
            graph_x = extract_transaction_features(event, sub)
            pyg = subgraph_to_pyg(sub)

            pyg.data.acc_idx = torch.tensor([pyg.account_idx], dtype=torch.long)
            pyg.data.dev_idx = torch.tensor([pyg.device_idx], dtype=torch.long)
            pyg.data.cp_idx = torch.tensor([pyg.counterparty_idx], dtype=torch.long)

            batch = self.artifacts.scale_pyg_data(pyg.data)
            with torch.no_grad():
                emb = self.artifacts.gnn_model.encode_triplets(batch).squeeze(0).numpy()

            hybrid_row = np.concatenate([graph_x, emb], axis=0)
            prob = float(self.artifacts.xgb_model.predict_proba(hybrid_row.reshape(1, -1))[0, 1])
            prob = min(max(prob, 0.0), 1.0)
            is_flagged = prob >= self.risk_threshold

            explanation: RingExplanation | None = None
            if include_explanation or is_flagged:
                explanation = explain_transaction(
                    artifacts=self.artifacts,
                    subgraph=sub,
                    pyg_wrapped=pyg,
                    tab_x=tab_x,
                    hybrid_row=hybrid_row,
                    risk_score=prob,
                )

            if update_graph:
                self.store.add_transaction(event)

            latency_ms = round((time.perf_counter_ns() - start_ns) / 1_000_000.0, 3)
            self._latencies_ms.append(latency_ms)
            self._total_scored += 1

            response = RiskScoreResponse(
                transaction_id=event.transaction_id,
                risk_score=round(prob, 6),
                is_flagged=is_flagged,
                threshold=self.risk_threshold,
                model_version=self.artifacts.model_version,
                latency_ms=latency_ms,
                cold_start_entities=sub.cold_start_entities,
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
                summary=(
                    f"Active k-hop neighborhood for {node_id} "
                    f"({len(nodes)} nodes, {len(edges)} edges)"
                ),
            )

    def get_recent_alerts(self, limit: int = 50) -> list[FraudAlert]:
        """Return the most recent flagged alerts."""
        with self._lock:
            return list(self._alerts)[:limit]

    def runtime_stats(self) -> dict[str, Any]:
        """Return live serving, latency, and graph statistics."""
        with self._lock:
            lat = list(self._latencies_ms)
            p50 = float(np.percentile(lat, 50)) if lat else 0.0
            p95 = float(np.percentile(lat, 95)) if lat else 0.0
            return {
                "model_version": self.artifacts.model_version,
                "risk_threshold": self.risk_threshold,
                "total_scored": self._total_scored,
                "total_flagged": self._total_flagged,
                "p50_latency_ms": round(p50, 3),
                "p95_latency_ms": round(p95, 3),
                "graph_stats": self.store.stats(),
                "training_metrics": self.artifacts.metrics,
            }

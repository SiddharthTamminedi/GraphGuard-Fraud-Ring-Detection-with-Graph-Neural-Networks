"""FastAPI application exposing GraphGuard real-time fraud ring scoring endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query

from graphguard.api.service import GraphGuardInferenceService
from graphguard.config import GraphGuardSettings
from graphguard.schemas import (
    EntityType,
    FraudAlert,
    RingExplanation,
    RiskScoreResponse,
    TransactionEvent,
)


def create_app(
    artifact_dir: str | Path | None = None,
    alert_log_path: str | Path | None = None,
    risk_threshold: float | None = None,
) -> FastAPI:
    """Application factory creating a configured GraphGuard FastAPI service."""
    settings = GraphGuardSettings()
    resolved_artifacts = Path(artifact_dir or settings.artifact_dir)
    resolved_alerts = Path(alert_log_path or settings.alert_log_path)
    resolved_threshold = risk_threshold if risk_threshold is not None else settings.risk_threshold

    state: dict[str, GraphGuardInferenceService] = {}

    def _get_service() -> GraphGuardInferenceService:
        if "service" not in state:
            if not (resolved_artifacts / "metadata.json").exists():
                raise HTTPException(
                    status_code=503,
                    detail=(
                        f"Model artifacts not found at '{resolved_artifacts}'. "
                        "Run scripts/train.py first."
                    ),
                )
            state["service"] = GraphGuardInferenceService.from_artifact_dir(
                artifact_dir=resolved_artifacts,
                alert_log_path=resolved_alerts,
                risk_threshold=resolved_threshold,
                hash_salt=settings.hash_salt,
            )
        return state["service"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if (resolved_artifacts / "metadata.json").exists():
            _get_service()
        yield

    app = FastAPI(
        title="GraphGuard Fraud Ring Detection API",
        version="0.1.0",
        description=(
            "Real-time transaction scoring and fraud ring explainability "
            "powered by GraphSAGE + XGBoost."
        ),
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        if "service" not in state and not (resolved_artifacts / "metadata.json").exists():
            return {"status": "degraded", "reason": "artifacts_not_loaded"}
        svc = _get_service()
        stats = svc.runtime_stats()
        return {
            "status": "ok",
            "model_version": stats["model_version"],
            "graph_stats": stats["graph_stats"],
            "total_scored": stats["total_scored"],
            "total_flagged": stats["total_flagged"],
        }

    @app.post("/v1/transactions/score", response_model=RiskScoreResponse)
    def score_transaction(
        event: TransactionEvent,
        include_explanation: bool = Query(default=True),
        update_graph: bool = Query(default=True),
    ) -> RiskScoreResponse:
        svc = _get_service()
        return svc.score_transaction(
            event,
            include_explanation=include_explanation,
            update_graph=update_graph,
        )

    @app.post("/v1/transactions/batch", response_model=list[RiskScoreResponse])
    def score_batch(
        events: list[TransactionEvent],
        include_explanation: bool = Query(default=False),
        update_graph: bool = Query(default=True),
    ) -> list[RiskScoreResponse]:
        svc = _get_service()
        return svc.score_batch(
            events,
            include_explanation=include_explanation,
            update_graph=update_graph,
        )

    @app.get("/v1/entities/{entity_type}/{entity_id}/subgraph", response_model=RingExplanation)
    def entity_subgraph(entity_type: EntityType, entity_id: str) -> RingExplanation:
        svc = _get_service()
        explanation = svc.get_entity_subgraph(entity_type, entity_id)
        if explanation is None:
            raise HTTPException(
                status_code=404,
                detail=f"Entity '{entity_type.value}:{entity_id}' not found in active window",
            )
        return explanation

    @app.get("/v1/alerts", response_model=list[FraudAlert])
    def recent_alerts(limit: int = Query(default=50, ge=1, le=500)) -> list[FraudAlert]:
        svc = _get_service()
        return svc.get_recent_alerts(limit=limit)

    @app.get("/v1/metrics")
    def metrics() -> dict[str, Any]:
        svc = _get_service()
        return svc.runtime_stats()

    return app


app = create_app()

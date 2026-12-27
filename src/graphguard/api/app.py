"""FastAPI application exposing transaction scoring, ring discovery, auth, and security headers."""

from __future__ import annotations

import hmac
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status

from graphguard.api.service import GraphGuardInferenceService
from graphguard.config import GraphGuardSettings
from graphguard.schemas import (
    EntityType,
    FraudAlert,
    RingCandidate,
    RingDispositionRecord,
    RingDispositionRequest,
    RingExplanation,
    RiskScoreResponse,
    TransactionEvent,
)

_INSECURE_SALTS = frozenset({"graphguard-default-salt", "change-me-in-production", ""})


def create_app(
    artifact_dir: str | Path | None = None,
    alert_log_path: str | Path | None = None,
    risk_threshold: float | None = None,
    *,
    api_key: str | None = None,
    state_db_path: str | Path | None = None,
    env: str | None = None,
    max_batch_size: int | None = None,
) -> FastAPI:
    """Application factory creating a hardened GraphGuard FastAPI service."""
    settings = GraphGuardSettings()
    resolved_env = (env or settings.env).lower()
    resolved_key = api_key if api_key is not None else settings.api_key
    resolved_artifacts = Path(artifact_dir or settings.artifact_dir)
    resolved_alerts = Path(alert_log_path or settings.alert_log_path)
    resolved_state_db = state_db_path if state_db_path is not None else settings.state_db_path
    resolved_threshold = risk_threshold if risk_threshold is not None else settings.risk_threshold
    resolved_max_batch = max_batch_size if max_batch_size is not None else settings.max_batch_size

    if resolved_env == "production":
        if not resolved_key:
            raise RuntimeError("GRAPHGUARD_API_KEY must be set when GRAPHGUARD_ENV=production.")
        if settings.hash_salt in _INSECURE_SALTS:
            raise RuntimeError(
                "GRAPHGUARD_HASH_SALT must be changed from its default value in production."
            )

    state: dict[str, GraphGuardInferenceService] = {}

    def _require_auth(
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        authorization: str | None = Header(default=None, alias="Authorization"),
    ) -> None:
        if not resolved_key:
            return
        candidate = x_api_key
        if candidate is None and authorization and authorization.lower().startswith("bearer "):
            candidate = authorization[7:].strip()
        if candidate is None or not hmac.compare_digest(candidate, resolved_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API credentials",
            )

    def _get_service() -> GraphGuardInferenceService:
        if "service" not in state:
            if not (resolved_artifacts / "metadata.json").exists():
                raise HTTPException(
                    status_code=503,
                    detail="Model artifacts are not loaded on this server.",
                )
            state["service"] = GraphGuardInferenceService.from_artifact_dir(
                artifact_dir=resolved_artifacts,
                alert_log_path=resolved_alerts,
                risk_threshold=resolved_threshold,
                hash_salt=settings.hash_salt,
                state_db_path=resolved_state_db,
            )
        return state["service"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if (resolved_artifacts / "metadata.json").exists():
            _get_service()
        try:
            yield
        finally:
            svc = state.get("service")
            if svc is not None:
                svc.close()

    app = FastAPI(
        title="GraphGuard Fraud Ring Detection API",
        version="0.2.0",
        description=(
            "Temporal graph transaction scoring and fraud-ring candidate discovery API "
            "powered by relation-aware GNN + XGBoost with optional SQLite durability."
        ),
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/health")
    def health() -> dict[str, Any]:
        if "service" not in state and not (resolved_artifacts / "metadata.json").exists():
            return {"status": "degraded", "reason": "artifacts_not_loaded"}
        svc = _get_service()
        stats = svc.runtime_stats()
        return {
            "status": "ok",
            "model_version": stats["model_version"],
            "gnn_arch": stats["gnn_arch"],
            "calibration_status": stats["calibration_status"],
            "durable_state_enabled": stats["durable_state_enabled"],
            "graph_stats": stats["graph_stats"],
            "total_scored": stats["total_scored"],
            "total_flagged": stats["total_flagged"],
            "active_ring_candidates": stats["active_ring_candidates"],
        }

    @app.post(
        "/v1/transactions/score",
        response_model=RiskScoreResponse,
        dependencies=[Depends(_require_auth)],
    )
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

    @app.post(
        "/v1/transactions/batch",
        response_model=list[RiskScoreResponse],
        dependencies=[Depends(_require_auth)],
    )
    def score_batch(
        events: list[TransactionEvent],
        include_explanation: bool = Query(default=False),
        update_graph: bool = Query(default=True),
    ) -> list[RiskScoreResponse]:
        if len(events) > resolved_max_batch:
            raise HTTPException(
                status_code=413,
                detail=f"Batch size {len(events)} exceeds max_batch_size={resolved_max_batch}",
            )
        svc = _get_service()
        return svc.score_batch(
            events,
            include_explanation=include_explanation,
            update_graph=update_graph,
        )

    @app.get(
        "/v1/rings",
        response_model=list[RingCandidate],
        dependencies=[Depends(_require_auth)],
    )
    def list_ring_candidates(
        refresh: bool = Query(default=True),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> list[RingCandidate]:
        svc = _get_service()
        return svc.discover_ring_candidates(refresh=refresh, limit=limit)

    @app.get(
        "/v1/rings/{candidate_id}",
        response_model=RingCandidate,
        dependencies=[Depends(_require_auth)],
    )
    def get_ring_candidate(candidate_id: str) -> RingCandidate:
        svc = _get_service()
        cand = svc.get_ring_candidate(candidate_id)
        if cand is None:
            raise HTTPException(status_code=404, detail="Ring candidate not found")
        return cand

    @app.post(
        "/v1/rings/{candidate_id}/disposition",
        response_model=RingDispositionRecord,
        dependencies=[Depends(_require_auth)],
    )
    def set_ring_disposition(
        candidate_id: str,
        payload: RingDispositionRequest,
    ) -> RingDispositionRecord:
        svc = _get_service()
        rec = svc.update_ring_disposition(candidate_id, payload)
        if rec is None:
            raise HTTPException(status_code=404, detail="Ring candidate not found")
        return rec

    @app.get(
        "/v1/entities/{entity_type}/{entity_id}/subgraph",
        response_model=RingExplanation,
        dependencies=[Depends(_require_auth)],
    )
    def entity_subgraph(entity_type: EntityType, entity_id: str) -> RingExplanation:
        svc = _get_service()
        explanation = svc.get_entity_subgraph(entity_type, entity_id)
        if explanation is None:
            raise HTTPException(
                status_code=404,
                detail=f"Entity '{entity_type.value}' not found in active window",
            )
        return explanation

    @app.get(
        "/v1/alerts",
        response_model=list[FraudAlert],
        dependencies=[Depends(_require_auth)],
    )
    def recent_alerts(limit: int = Query(default=50, ge=1, le=500)) -> list[FraudAlert]:
        svc = _get_service()
        return svc.get_recent_alerts(limit=limit)

    @app.get("/v1/metrics", dependencies=[Depends(_require_auth)])
    def metrics() -> dict[str, Any]:
        svc = _get_service()
        return svc.runtime_stats()

    return app


app = create_app()

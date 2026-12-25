"""Integration tests for GraphGuard FastAPI endpoints, idempotency, and alerting."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from graphguard.api.app import create_app
from graphguard.config import AppConfig, DataPipelineConfig, ModelConfig
from graphguard.models.pipeline import train_and_evaluate
from graphguard.schemas import GraphConfig


def _train_test_artifacts(tmp_path: Path) -> Path:
    cfg = AppConfig(
        data=DataPipelineConfig(
            seed=21,
            num_accounts=100,
            num_merchants=20,
            num_devices=80,
            num_benign_transactions=600,
            num_shared_device_rings=4,
            num_mule_chains=4,
            num_merchant_collusion_rings=4,
        ),
        graph=GraphConfig(window_hours=72.0, k_hops=2, max_neighbors_per_hop=20),
        model=ModelConfig(
            gnn_hidden_dim=32,
            gnn_embedding_dim=16,
            gnn_epochs=6,
            xgb_n_estimators=30,
            xgb_max_depth=4,
        ),
    )
    artifact_dir = tmp_path / "artifacts"
    train_and_evaluate(cfg, artifact_dir=artifact_dir)
    return artifact_dir


def test_api_scoring_idempotency_alerts_and_subgraphs(tmp_path: Path) -> None:
    artifact_dir = _train_test_artifacts(tmp_path)
    alert_log = tmp_path / "alerts.jsonl"
    app = create_app(artifact_dir=artifact_dir, alert_log_path=alert_log, risk_threshold=0.35)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        t0 = datetime(2026, 1, 6, 12, 0, tzinfo=UTC)
        # Seed a coordinated shared-device ring
        for i in range(4):
            payload = {
                "transaction_id": f"api_tx_{i}",
                "timestamp": (t0 + timedelta(minutes=i * 3)).isoformat(),
                "account_id": f"api_acc_{i}",
                "merchant_id": "api_mer_1",
                "device_id": "api_dev_shared",
                "amount": 180.0,
                "channel": "ecommerce",
            }
            resp = client.post("/v1/transactions/score", json=payload)
            assert resp.status_code == 200
            data = resp.json()
            assert 0.0 <= data["risk_score"] <= 1.0
            assert data["latency_ms"] >= 0.0
            assert data["explanation"] is not None

        # Cold-start check on first unseen transaction
        first = client.post(
            "/v1/transactions/score",
            json={
                "transaction_id": "api_tx_cold",
                "timestamp": (t0 + timedelta(minutes=20)).isoformat(),
                "account_id": "brand_new_acc",
                "merchant_id": "brand_new_mer",
                "device_id": "brand_new_dev",
                "amount": 42.0,
                "channel": "ecommerce",
            },
        )
        assert first.status_code == 200
        assert len(first.json()["cold_start_entities"]) == 3

        # Idempotency check: resending api_tx_0 returns identical score without adding edges
        stats_before = client.get("/health").json()["graph_stats"]
        dup = client.post(
            "/v1/transactions/score",
            json={
                "transaction_id": "api_tx_0",
                "timestamp": t0.isoformat(),
                "account_id": "api_acc_0",
                "merchant_id": "api_mer_1",
                "device_id": "api_dev_shared",
                "amount": 180.0,
                "channel": "ecommerce",
            },
        )
        assert dup.status_code == 200
        stats_after = client.get("/health").json()["graph_stats"]
        assert stats_before == stats_after

        # Subgraph lookup: existing entity returns 200, missing returns 404
        sub_ok = client.get("/v1/entities/device/api_dev_shared/subgraph")
        assert sub_ok.status_code == 200
        assert len(sub_ok.json()["subgraph_nodes"]) >= 4

        sub_missing = client.get("/v1/entities/account/nonexistent_acc/subgraph")
        assert sub_missing.status_code == 404

        # Batch scoring endpoint
        batch_resp = client.post(
            "/v1/transactions/batch",
            json=[
                {
                    "transaction_id": "batch_1",
                    "timestamp": (t0 + timedelta(minutes=25)).isoformat(),
                    "account_id": "api_acc_4",
                    "merchant_id": "api_mer_1",
                    "device_id": "api_dev_shared",
                    "amount": 140.0,
                    "channel": "ecommerce",
                },
                {
                    "transaction_id": "batch_2",
                    "timestamp": (t0 + timedelta(minutes=27)).isoformat(),
                    "account_id": "api_acc_5",
                    "merchant_id": "api_mer_1",
                    "device_id": "api_dev_shared",
                    "amount": 145.0,
                    "channel": "ecommerce",
                },
            ],
        )
        assert batch_resp.status_code == 200
        assert len(batch_resp.json()) == 2

        # Validation error check
        bad_resp = client.post(
            "/v1/transactions/score",
            json={
                "transaction_id": "bad_1",
                "timestamp": t0.isoformat(),
                "account_id": "a1",
                "merchant_id": "m1",
                "device_id": "d1",
                "amount": -10.0,
            },
        )
        assert bad_resp.status_code == 422

        alerts_resp = client.get("/v1/alerts")
        assert alerts_resp.status_code == 200
        assert len(alerts_resp.json()) >= 1
        assert alert_log.exists()

        metrics_resp = client.get("/v1/metrics")
        assert metrics_resp.status_code == 200
        assert metrics_resp.json()["total_scored"] >= 7

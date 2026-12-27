"""Configuration management for GraphGuard."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from graphguard.schemas import GraphConfig


class DataPipelineConfig(BaseModel):
    """Parameters for synthetic fraud-ring generation and temporal splitting."""

    seed: int = 42
    num_accounts: int = Field(default=600, ge=20)
    num_merchants: int = Field(default=80, ge=5)
    num_devices: int = Field(default=500, ge=20)
    num_benign_transactions: int = Field(default=8000, ge=100)
    start_time: str = "2026-01-01T00:00:00Z"
    duration_hours: float = Field(default=168.0, gt=0.0)
    num_shared_device_rings: int = Field(default=6, ge=0)
    num_mule_chains: int = Field(default=5, ge=0)
    num_merchant_collusion_rings: int = Field(default=4, ge=0)
    train_ratio: float = Field(default=0.6, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.2, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.2, gt=0.0, lt=1.0)
    include_hard_negatives: bool = False

    @model_validator(mode="after")
    def validate_split_ratios(self) -> DataPipelineConfig:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"train_ratio + val_ratio + test_ratio must equal 1.0, got {total}")
        return self


class ModelConfig(BaseModel):
    """Hyperparameters for GraphSAGE / HeteroGNN + XGBoost training and calibration."""

    gnn_arch: Literal["graphsage_legacy", "graphsage_graph_only", "hetero_sage", "rgcn"] = (
        "graphsage_legacy"
    )
    gnn_hidden_dim: int = Field(default=64, ge=8)
    gnn_embedding_dim: int = Field(default=32, ge=4)
    gnn_epochs: int = Field(default=25, ge=1)
    gnn_lr: float = Field(default=0.005, gt=0.0)
    gnn_dropout: float = Field(default=0.2, ge=0.0, lt=1.0)
    xgb_n_estimators: int = Field(default=200, ge=10)
    xgb_max_depth: int = Field(default=5, ge=1, le=16)
    xgb_learning_rate: float = Field(default=0.08, gt=0.0, le=1.0)
    xgb_early_stopping_rounds: int = Field(default=25, ge=0)
    oof_folds: int = Field(default=3, ge=2, le=10)
    calibration_method: Literal["none", "platt", "isotonic"] = "platt"
    alert_budget_per_1k: float | None = Field(default=None, gt=0.0, le=1000.0)
    risk_threshold: float = Field(default=0.50, ge=0.0, le=1.0)


class ApiConfig(BaseModel):
    """Serving configuration for the FastAPI service."""

    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    artifact_dir: str = "artifacts/latest"
    alert_log_path: str = "logs/alerts.jsonl"
    state_db_path: str | None = None
    max_batch_size: int = Field(default=1000, ge=1, le=10_000)


class AppConfig(BaseModel):
    """Top-level structured configuration loaded from YAML."""

    data: DataPipelineConfig = Field(default_factory=DataPipelineConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)


class GraphGuardSettings(BaseSettings):
    """Environment variable overrides for runtime deployment."""

    model_config = SettingsConfigDict(
        env_prefix="GRAPHGUARD_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "development"
    log_level: str = "INFO"
    hash_salt: str = "graphguard-default-salt"
    api_key: str | None = None
    api_url: str | None = None
    state_db_path: str | None = None
    window_hours: float = 72.0
    k_hops: int = 2
    max_neighbors: int = 25
    risk_threshold: float = 0.50
    max_batch_size: int = 1000
    artifact_dir: str = "artifacts/latest"
    alert_log_path: str = "logs/alerts.jsonl"


def load_app_config(path: str | Path | None = None) -> AppConfig:
    """Load configuration from a YAML file, falling back to defaults."""
    if path is None:
        return AppConfig()
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(raw)

"""Unit tests for configuration loading and hashing utilities."""

from __future__ import annotations

from pathlib import Path

import pytest

from graphguard.config import DataPipelineConfig, GraphGuardSettings, load_app_config
from graphguard.logging_utils import hash_entity_id


def test_load_default_yaml_config() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    cfg = load_app_config(cfg_path)
    assert cfg.data.seed == 42
    assert cfg.graph.window_hours == 72.0
    assert cfg.model.xgb_n_estimators == 200
    assert cfg.api.port == 8000


def test_missing_config_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_app_config("configs/does_not_exist.yaml")


def test_split_ratios_must_sum_to_one() -> None:
    with pytest.raises(ValueError, match="must equal 1.0"):
        DataPipelineConfig(train_ratio=0.5, val_ratio=0.2, test_ratio=0.2)


def test_settings_and_deterministic_hashing() -> None:
    settings = GraphGuardSettings()
    assert settings.window_hours == 72.0

    h1 = hash_entity_id("acc_123", salt="s1", prefix="acc_")
    h2 = hash_entity_id("acc_123", salt="s1", prefix="acc_")
    h3 = hash_entity_id("acc_123", salt="s2", prefix="acc_")
    assert h1 == h2
    assert h1 != h3
    assert h1.startswith("acc_")

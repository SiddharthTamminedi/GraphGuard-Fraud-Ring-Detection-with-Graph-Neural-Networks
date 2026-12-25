"""CLI entrypoint to train and benchmark GraphGuard models."""

from __future__ import annotations

import argparse
import json

from graphguard.config import load_app_config
from graphguard.models.pipeline import train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GraphGuard GNN + XGBoost pipeline.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--artifact-dir", type=str, default="artifacts/latest")
    args = parser.parse_args()

    cfg = load_app_config(args.config)
    result = train_and_evaluate(cfg, artifact_dir=args.artifact_dir)
    print(json.dumps(result.metrics, indent=2))


if __name__ == "__main__":
    main()

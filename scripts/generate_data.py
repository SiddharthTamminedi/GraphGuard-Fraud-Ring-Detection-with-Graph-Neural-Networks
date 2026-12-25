"""CLI script to generate synthetic GraphGuard transaction data and inspect summary stats."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from graphguard.config import load_app_config
from graphguard.data.generator import generate_synthetic_transactions, summarize_dataset
from graphguard.data.splitter import temporal_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate GraphGuard synthetic dataset.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output", type=str, default="data/processed/transactions.parquet")
    args = parser.parse_args()

    cfg = load_app_config(args.config)
    df = generate_synthetic_transactions(cfg.data)
    splits = temporal_split(
        df,
        train_ratio=cfg.data.train_ratio,
        val_ratio=cfg.data.val_ratio,
        test_ratio=cfg.data.test_ratio,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    summary = {
        "overall": summarize_dataset(df),
        "train_fraud": int(splits.train["is_fraud"].sum()),
        "val_fraud": int(splits.val["is_fraud"].sum()),
        "test_fraud": int(splits.test["is_fraud"].sum()),
        "output_path": str(out_path),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

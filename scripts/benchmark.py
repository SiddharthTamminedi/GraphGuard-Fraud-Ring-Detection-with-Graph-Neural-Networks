"""Multi-seed benchmark runner generating reproducible comparison tables in docs/benchmarks.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from graphguard.api.service import GraphGuardInferenceService
from graphguard.config import load_app_config
from graphguard.data.generator import events_from_dataframe, generate_synthetic_transactions
from graphguard.data.splitter import temporal_split
from graphguard.models.pipeline import train_and_evaluate


def run_benchmarks(seeds: list[int], config_path: str, out_md: Path) -> dict[str, Any]:
    base_cfg = load_app_config(config_path)
    per_seed: list[dict[str, Any]] = []

    for seed in seeds:
        cfg = base_cfg.model_copy(deep=True)
        cfg.data.seed = seed
        artifact_dir = Path("artifacts") / f"bench_seed_{seed}"
        res = train_and_evaluate(cfg, artifact_dir=artifact_dir)

        # Measure real-time scoring latency on warmed test split
        df = generate_synthetic_transactions(cfg.data)
        sp = temporal_split(
            df,
            train_ratio=cfg.data.train_ratio,
            val_ratio=cfg.data.val_ratio,
            test_ratio=cfg.data.test_ratio,
        )
        svc = GraphGuardInferenceService.from_artifact_dir(artifact_dir)
        for ev in events_from_dataframe(sp.train) + events_from_dataframe(sp.val):
            svc.store.add_transaction(ev)
        test_evs = events_from_dataframe(sp.test)[:400]
        lats = [svc.score_transaction(ev, include_explanation=False).latency_ms for ev in test_evs]

        per_seed.append(
            {
                "seed": seed,
                "models": res.metrics["models"],
                "p50_latency_ms": round(float(np.percentile(lats, 50)), 3),
                "p95_latency_ms": round(float(np.percentile(lats, 95)), 3),
            }
        )

    model_names = ("tabular_xgboost", "gnn_only", "gnn_xgboost")
    agg: dict[str, dict[str, float]] = {}
    for mname in model_names:
        agg[mname] = {}
        for metric in ("roc_auc", "pr_auc", "f1", "recall_at_1pct_fpr", "recall_at_5pct_fpr"):
            vals = [entry["models"][mname][metric] for entry in per_seed]
            agg[mname][f"{metric}_mean"] = round(float(np.mean(vals)), 4)
            agg[mname][f"{metric}_std"] = round(float(np.std(vals)), 4)

    p50_mean = round(float(np.mean([e["p50_latency_ms"] for e in per_seed])), 2)
    p95_mean = round(float(np.mean([e["p95_latency_ms"] for e in per_seed])), 2)

    lines = [
        "# GraphGuard Benchmarks",
        "",
        f"Evaluated across seeds `{seeds}` on strictly chronological splits "
        f"(train {base_cfg.data.train_ratio:.0%} / val {base_cfg.data.val_ratio:.0%} / "
        f"test {base_cfg.data.test_ratio:.0%}).",
        "",
        "## Model Comparison (Mean ± Std across seeds)",
        "",
        "| Model | ROC-AUC | PR-AUC | F1 | Recall@1%FPR | Recall@5%FPR |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mname in model_names:
        m = agg[mname]
        lines.append(
            f"| `{mname}` | "
            f"{m['roc_auc_mean']:.4f} ± {m['roc_auc_std']:.4f} | "
            f"{m['pr_auc_mean']:.4f} ± {m['pr_auc_std']:.4f} | "
            f"{m['f1_mean']:.4f} ± {m['f1_std']:.4f} | "
            f"{m['recall_at_1pct_fpr_mean']:.4f} ± {m['recall_at_1pct_fpr_std']:.4f} | "
            f"{m['recall_at_5pct_fpr_mean']:.4f} ± {m['recall_at_5pct_fpr_std']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Online Inference Latency (CPU, Warmed Sliding Graph)",
            "",
            f"- **p50 latency:** `{p50_mean} ms / tx`",
            f"- **p95 latency:** `{p95_mean} ms / tx`",
            "",
            "## Per-Seed Breakdown",
            "",
            "```json",
            json.dumps(per_seed, indent=2),
            "```",
            "",
        ]
    )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return {"aggregated": agg, "p50_latency_ms": p50_mean, "p95_latency_ms": p95_mean}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-seed GraphGuard benchmarks.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 99])
    parser.add_argument("--output", type=str, default="docs/benchmarks.md")
    args = parser.parse_args()

    summary = run_benchmarks(args.seeds, args.config, Path(args.output))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

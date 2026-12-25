"""Replay synthetic transactions through GraphGuard API or in-process service."""

from __future__ import annotations

import argparse
import json

import httpx
import numpy as np

from graphguard.api.service import GraphGuardInferenceService
from graphguard.config import load_app_config
from graphguard.data.generator import events_from_dataframe, generate_synthetic_transactions
from graphguard.data.splitter import temporal_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay test transactions into GraphGuard.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--artifact-dir", type=str, default="artifacts/latest")
    parser.add_argument("--api-url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--in-process", action="store_true")
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args()

    cfg = load_app_config(args.config)
    df = generate_synthetic_transactions(cfg.data)
    splits = temporal_split(
        df,
        train_ratio=cfg.data.train_ratio,
        val_ratio=cfg.data.val_ratio,
        test_ratio=cfg.data.test_ratio,
    )
    warmup_events = events_from_dataframe(splits.train) + events_from_dataframe(splits.val)
    events = events_from_dataframe(splits.test)[: args.limit]

    latencies: list[float] = []
    flagged = 0
    true_frauds = 0
    detected_true_frauds = 0

    if args.in_process:
        svc = GraphGuardInferenceService.from_artifact_dir(args.artifact_dir)
        if not args.no_warmup:
            for w_ev in warmup_events:
                svc.store.add_transaction(w_ev)
        for ev in events:
            resp = svc.score_transaction(ev, include_explanation=False)
            latencies.append(resp.latency_ms)
            if resp.is_flagged:
                flagged += 1
            if ev.is_fraud:
                true_frauds += 1
                if resp.is_flagged:
                    detected_true_frauds += 1
    else:
        with httpx.Client(base_url=args.api_url, timeout=15.0) as client:
            for ev in events:
                r = client.post(
                    "/v1/transactions/score",
                    params={"include_explanation": "false"},
                    json=ev.model_dump(mode="json"),
                )
                r.raise_for_status()
                body = r.json()
                latencies.append(float(body["latency_ms"]))
                if body["is_flagged"]:
                    flagged += 1
                if ev.is_fraud:
                    true_frauds += 1
                    if body["is_flagged"]:
                        detected_true_frauds += 1

    summary = {
        "replayed": len(events),
        "flagged": flagged,
        "true_frauds_in_slice": true_frauds,
        "detected_true_frauds": detected_true_frauds,
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 3) if latencies else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3) if latencies else 0.0,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

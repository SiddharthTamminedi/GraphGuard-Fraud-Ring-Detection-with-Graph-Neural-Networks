"""Streamlit investigator dashboard consuming the shared GraphGuard API (or local fallback)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

from graphguard.api.service import GraphGuardInferenceService
from graphguard.config import GraphGuardSettings, load_app_config
from graphguard.data.generator import events_from_dataframe, generate_synthetic_transactions
from graphguard.data.splitter import temporal_split
from graphguard.schemas import ChannelType, RingExplanation, TransactionEvent
from graphguard.ui.viz import build_plotly_subgraph_figure

st.set_page_config(page_title="GraphGuard Fraud Ring Analyzer", layout="wide")


def _api_headers(api_key: str | None) -> dict[str, str]:
    return {"X-API-Key": api_key} if api_key else {}


@st.cache_resource
def get_local_service(artifact_dir: str) -> GraphGuardInferenceService:
    svc = GraphGuardInferenceService.from_artifact_dir(artifact_dir)
    cfg = load_app_config("configs/default.yaml")
    df = generate_synthetic_transactions(cfg.data)
    splits = temporal_split(
        df,
        train_ratio=cfg.data.train_ratio,
        val_ratio=cfg.data.val_ratio,
        test_ratio=cfg.data.test_ratio,
    )
    for ev in events_from_dataframe(splits.train) + events_from_dataframe(splits.val):
        svc.store.add_transaction(ev)
    return svc


def _build_scenario_events(preset: str) -> list[TransactionEvent]:
    now = datetime(2026, 1, 7, 15, 0, tzinfo=UTC)
    stamp = int(datetime.now(tz=UTC).timestamp())
    events: list[TransactionEvent] = []
    if preset == "Legitimate Purchase":
        events.append(
            TransactionEvent(
                transaction_id=f"ui_legit_{stamp}",
                timestamp=now,
                account_id="acc_0001",
                merchant_id="mer_0002",
                device_id="dev_0001",
                amount=49.50,
                channel=ChannelType.ECOMMERCE,
            )
        )
    elif preset == "Shared-Device ATO Ring Burst":
        for k in range(4):
            events.append(
                TransactionEvent(
                    transaction_id=f"ui_ato_{stamp}_{k}",
                    timestamp=now + timedelta(minutes=k * 3),
                    account_id=f"ui_victim_{k}",
                    merchant_id="mer_0003",
                    device_id="dev_ui_attacker",
                    amount=175.0 + k * 5.0,
                    channel=ChannelType.ECOMMERCE,
                )
            )
    else:
        mules = ["ui_mule_a", "ui_mule_b", "ui_mule_c", "ui_mule_d"]
        for k in range(len(mules)):
            events.append(
                TransactionEvent(
                    transaction_id=f"ui_mule_{stamp}_{k}",
                    timestamp=now + timedelta(minutes=k * 4),
                    account_id=mules[k],
                    target_account_id=mules[(k + 1) % len(mules)],
                    device_id="dev_ui_mule_ctrl" if k % 2 == 0 else f"dev_ui_m_{k}",
                    amount=220.0 * (0.94**k),
                    channel=ChannelType.P2P_TRANSFER,
                    merchant_category="p2p",
                )
            )
    return events


def main() -> None:
    settings = GraphGuardSettings()
    st.title("GraphGuard: Fraud Ring Discovery & Investigation")
    st.caption(
        "Relation-aware graph scoring, separate ring-candidate discovery, calibration status, "
        "and traceable evidence/counter-evidence."
    )

    use_api = bool(settings.api_url)
    headers = _api_headers(settings.api_key)
    service: GraphGuardInferenceService | None = None
    stats: dict[str, Any]

    if use_api:
        assert settings.api_url is not None
        st.caption(f"Connected to live API: `{settings.api_url}`")
        try:
            with httpx.Client(base_url=settings.api_url, timeout=15.0, headers=headers) as client:
                r = client.get("/v1/metrics")
                r.raise_for_status()
                stats = r.json()
        except httpx.HTTPError as exc:
            st.error(f"Failed to connect to GraphGuard API at `{settings.api_url}`: {exc}")
            return
    else:
        artifact_path = Path(settings.artifact_dir)
        if not (artifact_path / "metadata.json").exists():
            st.error(
                f"Trained model artifacts not found in `{artifact_path}`. "
                "Run `uv run python scripts/train.py --config configs/default.yaml` first "
                "or set `GRAPHGUARD_API_URL`."
            )
            return
        st.warning(
            "Running in standalone local mode (not connected to a shared FastAPI server). "
            "Set `GRAPHGUARD_API_URL` to share live durable state."
        )
        service = get_local_service(str(artifact_path))
        stats = service.runtime_stats()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Active Graph Nodes", stats["graph_stats"]["nodes"])
    c2.metric("Active Graph Edges", stats["graph_stats"]["edges"])
    c3.metric("Scored Transactions", stats["total_scored"])
    c4.metric("Flagged Alerts", stats["total_flagged"])
    c5.metric("Calibration", stats.get("calibration_status", "uncalibrated"))

    tab_score, tab_rings, tab_bench, tab_alerts = st.tabs(
        ["Live Transaction Scorer", "Ring Candidates", "Model Benchmarks", "Flagged Alerts"]
    )

    with tab_score:
        st.subheader("Simulate & Score Transaction")
        preset = st.selectbox(
            "Scenario Preset",
            [
                "Legitimate Purchase",
                "Shared-Device ATO Ring Burst",
                "Mule Transfer Cycle",
            ],
        )
        if st.button("Run Scenario Scoring", type="primary"):
            events_to_run = _build_scenario_events(preset)
            if use_api:
                assert settings.api_url is not None
                with httpx.Client(
                    base_url=settings.api_url, timeout=15.0, headers=headers
                ) as client:
                    responses = []
                    for ev in events_to_run:
                        res = client.post(
                            "/v1/transactions/score",
                            params={"include_explanation": "true"},
                            json=ev.model_dump(mode="json"),
                        )
                        res.raise_for_status()
                        responses.append(res.json())
                    last_resp = responses[-1]
            else:
                assert service is not None
                responses = [
                    service.score_transaction(ev, include_explanation=True).model_dump(mode="json")
                    for ev in events_to_run
                ]
                last_resp = responses[-1]

            st.success(
                f"Transaction `{last_resp['transaction_id']}` | "
                f"Risk Score: **{last_resp['risk_score']:.4f}** "
                f"(`{last_resp.get('calibration_status', 'uncalibrated')}`) | "
                f"Flagged: **{last_resp['is_flagged']}** | "
                f"Latency: **{last_resp['latency_ms']:.2f} ms**"
            )
            if last_resp.get("explanation"):
                expl = RingExplanation.model_validate(last_resp["explanation"])
                st.info(expl.summary)
                if expl.counter_evidence:
                    st.markdown("**Counter-Evidence & Limitations**")
                    st.dataframe(
                        pd.DataFrame([ce.model_dump() for ce in expl.counter_evidence]),
                        use_container_width=True,
                        hide_index=True,
                    )
                left, right = st.columns([3, 2])
                with left:
                    st.plotly_chart(build_plotly_subgraph_figure(expl), use_container_width=True)
                with right:
                    st.markdown("**Top Final-Model Contributions (TreeSHAP)**")
                    st.dataframe(
                        pd.DataFrame([fc.model_dump() for fc in expl.top_features]),
                        use_container_width=True,
                        hide_index=True,
                    )

    with tab_rings:
        st.subheader("Discovered Ring Candidates (Distinct from Transaction Scores)")
        if use_api:
            assert settings.api_url is not None
            with httpx.Client(base_url=settings.api_url, timeout=15.0, headers=headers) as client:
                r = client.get("/v1/rings", params={"refresh": "true", "limit": "50"})
                r.raise_for_status()
                rings = r.json()
        else:
            assert service is not None
            rings = [
                c.model_dump(mode="json") for c in service.discover_ring_candidates(refresh=True)
            ]

        if not rings:
            st.write("No candidate rings discovered in the active window yet.")
        else:
            summary_rows = [
                {
                    "candidate_id": r["candidate_id"],
                    "hypothesis": r["ring_type_hypothesis"],
                    "risk_score": r["risk_score"],
                    "calibration": r["calibration_status"],
                    "accounts": len(r["member_accounts"]),
                    "devices": len(r["member_devices"]),
                    "txs": len(r["transaction_ids"]),
                    "counter_evidence": len(r["counter_evidence"]),
                    "disposition": r["disposition"],
                }
                for r in rings
            ]
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    with tab_bench:
        st.subheader("Offline Benchmark Comparison (Simulator Partition)")
        models = stats["training_metrics"].get("models", {})
        rows = [
            {
                "Model": name,
                "ROC-AUC": m["roc_auc"],
                "PR-AUC": m["pr_auc"],
                "F1": m["f1"],
                "Recall@1%FPR": m["recall_at_1pct_fpr"],
                "Alerts/1k": m.get("alerts_per_1k"),
                "Brier": m.get("brier_score"),
                "ECE": m.get("ece"),
            }
            for name, m in models.items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with tab_alerts:
        st.subheader("Recent Flagged Transaction Alerts")
        if use_api:
            assert settings.api_url is not None
            with httpx.Client(base_url=settings.api_url, timeout=15.0, headers=headers) as client:
                r = client.get("/v1/alerts", params={"limit": "50"})
                r.raise_for_status()
                alerts = r.json()
        else:
            assert service is not None
            alerts = [a.model_dump(mode="json") for a in service.get_recent_alerts(limit=50)]
        if not alerts:
            st.write("No alerts triggered in this session yet.")
        else:
            st.dataframe(pd.DataFrame(alerts), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()

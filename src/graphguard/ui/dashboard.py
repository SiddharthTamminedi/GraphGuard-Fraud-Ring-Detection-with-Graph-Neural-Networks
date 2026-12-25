"""Streamlit investigator dashboard for GraphGuard fraud ring detection."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from graphguard.api.service import GraphGuardInferenceService
from graphguard.config import GraphGuardSettings, load_app_config
from graphguard.data.generator import events_from_dataframe, generate_synthetic_transactions
from graphguard.data.splitter import temporal_split
from graphguard.schemas import ChannelType, TransactionEvent
from graphguard.ui.viz import build_plotly_subgraph_figure

st.set_page_config(page_title="GraphGuard Fraud Ring Analyzer", layout="wide")


@st.cache_resource
def get_service(artifact_dir: str) -> GraphGuardInferenceService:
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


def main() -> None:
    settings = GraphGuardSettings()
    st.title("GraphGuard: Fraud Ring Detection with GNNs")
    st.caption("Inductive GraphSAGE + XGBoost scoring with sliding-window subgraphs and TreeSHAP.")

    artifact_path = Path(settings.artifact_dir)
    if not (artifact_path / "metadata.json").exists():
        st.error(
            f"Trained model artifacts not found in `{artifact_path}`. "
            "Run `uv run python scripts/train.py --config configs/default.yaml` first."
        )
        return

    service = get_service(str(artifact_path))
    stats = service.runtime_stats()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Graph Nodes", stats["graph_stats"]["nodes"])
    c2.metric("Active Graph Edges", stats["graph_stats"]["edges"])
    c3.metric("Scored Transactions", stats["total_scored"])
    c4.metric("Flagged Alerts", stats["total_flagged"])

    tab_score, tab_bench, tab_alerts = st.tabs(
        ["Live Transaction Scorer", "Model Benchmarks", "Flagged Alerts"]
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

        now = datetime(2026, 1, 7, 15, 0, tzinfo=UTC)
        if st.button("Run Scenario Scoring", type="primary"):
            events_to_run: list[TransactionEvent] = []
            if preset == "Legitimate Purchase":
                events_to_run.append(
                    TransactionEvent(
                        transaction_id=f"ui_legit_{int(datetime.now().timestamp())}",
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
                    events_to_run.append(
                        TransactionEvent(
                            transaction_id=f"ui_ato_{int(datetime.now().timestamp())}_{k}",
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
                    events_to_run.append(
                        TransactionEvent(
                            transaction_id=f"ui_mule_{int(datetime.now().timestamp())}_{k}",
                            timestamp=now + timedelta(minutes=k * 4),
                            account_id=mules[k],
                            target_account_id=mules[(k + 1) % len(mules)],
                            device_id="dev_ui_mule_ctrl" if k % 2 == 0 else f"dev_ui_m_{k}",
                            amount=220.0 * (0.94**k),
                            channel=ChannelType.P2P_TRANSFER,
                            merchant_category="p2p",
                        )
                    )

            responses = [
                service.score_transaction(ev, include_explanation=True) for ev in events_to_run
            ]
            last_resp = responses[-1]
            st.success(
                f"Transaction `{last_resp.transaction_id}` | "
                f"Risk Score: **{last_resp.risk_score:.4f}** | "
                f"Flagged: **{last_resp.is_flagged}** | "
                f"Latency: **{last_resp.latency_ms:.2f} ms**"
            )
            if last_resp.explanation:
                st.info(last_resp.explanation.summary)
                left, right = st.columns([3, 2])
                with left:
                    fig = build_plotly_subgraph_figure(last_resp.explanation)
                    st.plotly_chart(fig, use_container_width=True)
                with right:
                    st.markdown("**Top Feature Contributions (TreeSHAP)**")
                    feat_df = pd.DataFrame(
                        [fc.model_dump() for fc in last_resp.explanation.top_features]
                    )
                    st.dataframe(feat_df, use_container_width=True, hide_index=True)

    with tab_bench:
        st.subheader("Offline Benchmark Comparison (Chronological Test Split)")
        models = stats["training_metrics"].get("models", {})
        rows = []
        for name, m in models.items():
            rows.append(
                {
                    "Model": name,
                    "ROC-AUC": m["roc_auc"],
                    "PR-AUC": m["pr_auc"],
                    "F1": m["f1"],
                    "Precision": m["precision"],
                    "Recall": m["recall"],
                    "Recall@1%FPR": m["recall_at_1pct_fpr"],
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with tab_alerts:
        st.subheader("Recent Flagged Fraud Alerts")
        alerts = service.get_recent_alerts(limit=50)
        if not alerts:
            st.write("No alerts triggered in this session yet.")
        else:
            st.dataframe(
                pd.DataFrame([a.model_dump(mode="json") for a in alerts]),
                use_container_width=True,
                hide_index=True,
            )


if __name__ == "__main__":
    main()

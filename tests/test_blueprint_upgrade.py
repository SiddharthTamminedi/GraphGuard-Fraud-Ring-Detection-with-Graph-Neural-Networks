"""Regression tests verifying all blueprint Phase 1-7 correctness and security upgrades."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from torch_geometric.data import Batch

from graphguard.api.app import create_app
from graphguard.api.service import GraphGuardInferenceService
from graphguard.config import AppConfig, DataPipelineConfig, ModelConfig
from graphguard.data.adapters import (
    load_amlsim_csv,
    load_paysim_csv,
    load_snapshot_with_manifest,
    save_snapshot_with_manifest,
)
from graphguard.data.csv_adapter import load_transactions_from_csv
from graphguard.data.scenarios import generate_hard_negative_dataset
from graphguard.data.splitter import (
    entity_disjoint_split,
    ring_disjoint_split,
    rolling_origin_splits,
)
from graphguard.graph.features import (
    TX_GRAPH_FEATURE_NAMES,
    count_directed_transfer_cycles,
    extract_transaction_features,
)
from graphguard.graph.pyg_converter import subgraph_to_directed_typed_pyg, subgraph_to_hetero_pyg
from graphguard.graph.store import InMemorySlidingGraphStore
from graphguard.models.eval import (
    compute_calibration_metrics,
    fit_calibrator,
    ring_bootstrap_ci,
    select_threshold_for_alert_budget,
)
from graphguard.models.explainer import compute_hybrid_perturbation_impact
from graphguard.models.gnn import HeteroTransactionGNN, PureGraphSAGEClassifier, RGCNTransactionGNN
from graphguard.models.pipeline import load_artifacts, train_and_evaluate
from graphguard.models.provenance import verify_artifact_checksums
from graphguard.rings import RingCandidateGenerator, evaluate_ring_candidates
from graphguard.schemas import (
    ChannelType,
    EventType,
    GraphConfig,
    RingDisposition,
    TransactionEvent,
)


def test_refund_negative_amount_and_missing_device_preserved(tmp_path: Path) -> None:
    csv_path = tmp_path / "refunds.csv"
    csv_path.write_text(
        "transaction_id,timestamp,account_id,merchant_id,amount,event_type,channel,currency\n"
        "r1,2026-01-01T00:00:00Z,a1,m1,-25.0,refund,bogus_ch,EUR\n"
        "r2,2026-01-01T00:01:00Z,a1,m1,0.0,reversal,,USD\n",
        encoding="utf-8",
    )
    events = load_transactions_from_csv(csv_path)
    assert events[0].amount == -25.0
    assert events[0].event_type == EventType.REFUND
    assert events[0].channel == ChannelType.UNKNOWN
    assert events[0].device_id is None
    assert events[1].amount == 0.0
    assert events[1].is_fraud is None

    # Bad non-positive purchase without refund event_type must fail loudly
    bad_csv = tmp_path / "bad_amt.csv"
    bad_csv.write_text(
        "transaction_id,timestamp,account_id,merchant_id,amount,channel\n"
        "b1,2026-01-01T00:00:00Z,a1,m1,-10.0,ecommerce\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="refusing to coerce"):
        load_transactions_from_csv(bad_csv)


def test_paysim_amlsim_adapters_and_snapshot_checksum(tmp_path: Path) -> None:
    ps_csv = tmp_path / "paysim.csv"
    ps_csv.write_text(
        "step,type,amount,nameOrig,nameDest,isFraud\n"
        "1,TRANSFER,200.0,C1,C2,1\n"
        "2,PAYMENT,35.0,C2,M9,0\n",
        encoding="utf-8",
    )
    ps = load_paysim_csv(ps_csv)
    assert len(ps.events) == 2
    assert all(e.device_id is None for e in ps.events)
    assert all(e.ring_id is None for e in ps.events)
    assert ps.report.capabilities["has_device_id"] is False
    assert ps.report.capabilities["has_ring_labels"] is False

    am_tx = tmp_path / "amlsim.csv"
    am_tx.write_text(
        "TX_ID,SENDER_ACCOUNT_ID,RECEIVER_ACCOUNT_ID,TX_TYPE,TX_AMOUNT,TIMESTAMP,IS_FRAUD\n"
        "10,A1,A2,TRANSFER,100.0,2026-01-01T00:00:00Z,1\n"
        "11,A2,A3,TRANSFER,95.0,2026-01-01T01:00:00Z,1\n",
        encoding="utf-8",
    )
    am_al = tmp_path / "alerts.csv"
    am_al.write_text("TX_ID,ALERT_ID,ALERT_TYPE\n10,5,cycle\n11,5,cycle\n", encoding="utf-8")
    am = load_amlsim_csv(am_tx, alerts_path=am_al)
    assert am.report.unique_rings == 1
    assert all(e.device_id is None for e in am.events)

    manifest_path = save_snapshot_with_manifest(
        am.events, am.report, tmp_path / "snap", dataset_name="amlsim_test"
    )
    reloaded = load_snapshot_with_manifest(manifest_path)
    assert len(reloaded.events) == 2

    # Corrupt parquet and confirm checksum verification fails
    pq_file = tmp_path / "snap" / "amlsim_test.parquet"
    pq_file.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_snapshot_with_manifest(manifest_path)


def test_event_time_out_of_order_pruning_and_role_currency_safety() -> None:
    store = InMemorySlidingGraphStore(GraphConfig(window_hours=24.0, max_neighbors_per_hop=10))
    t0 = datetime(2026, 1, 2, 12, 0, tzinfo=UTC)

    # Newer event arrives first
    store.add_transaction(
        TransactionEvent(
            transaction_id="tx_new",
            timestamp=t0,
            account_id="a1",
            merchant_id="m1",
            device_id=None,
            amount=100.0,
            currency="USD",
        )
    )
    # In-window older event arrives out of order -> kept and counted
    store.add_transaction(
        TransactionEvent(
            transaction_id="tx_mid",
            timestamp=t0 - timedelta(hours=2),
            account_id="a1",
            merchant_id="m1",
            device_id=None,
            amount=50.0,
            currency="EUR",
        )
    )
    # Too-late event older than 24h window -> dropped cleanly
    store.add_transaction(
        TransactionEvent(
            transaction_id="tx_expired",
            timestamp=t0 - timedelta(hours=30),
            account_id="a_old",
            merchant_id="m_old",
            device_id="d_old",
            amount=10.0,
            currency="USD",
        )
    )
    stats = store.stats()
    assert stats["devices"] == 0  # no fabricated device node
    assert stats["out_of_order_events"] == 1
    assert stats["late_events_dropped"] == 1
    assert "account:a_old" not in store.graph

    probe = TransactionEvent(
        transaction_id="tx_probe",
        timestamp=t0 + timedelta(minutes=10),
        account_id="a1",
        merchant_id="m1",
        device_id=None,
        amount=40.0,
        currency="USD",
    )
    sub = store.extract_ego_subgraph(probe)
    feats = dict(
        zip(TX_GRAPH_FEATURE_NAMES, extract_transaction_features(probe, sub).tolist(), strict=True)
    )
    assert feats["has_device_id"] == 0.0
    assert feats["is_mixed_currency"] == 1.0  # USD + EUR on a1 detected
    assert 0.0 <= feats["simple_directed_density"] <= 1.0


def test_directed_vs_undirected_cycle_semantics() -> None:
    store = InMemorySlidingGraphStore(GraphConfig(window_hours=72.0))
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)

    # Non-cyclic chain A1 -> A2 -> A3 should NOT trigger a directed cycle
    store.add_transaction(
        TransactionEvent(
            transaction_id="c1",
            timestamp=t0,
            account_id="a1",
            target_account_id="a2",
            amount=100.0,
            channel=ChannelType.P2P_TRANSFER,
        )
    )
    store.add_transaction(
        TransactionEvent(
            transaction_id="c2",
            timestamp=t0 + timedelta(minutes=5),
            account_id="a2",
            target_account_id="a3",
            amount=95.0,
            channel=ChannelType.P2P_TRANSFER,
        )
    )
    probe_non_cycle = TransactionEvent(
        transaction_id="c_nc",
        timestamp=t0 + timedelta(minutes=10),
        account_id="a1",
        target_account_id="a3",
        amount=90.0,
        channel=ChannelType.P2P_TRANSFER,
    )
    sub_nc = store.extract_ego_subgraph(probe_non_cycle)
    assert count_directed_transfer_cycles(sub_nc.graph, "account:a1", "account:a3") == 0

    # Closing edge A3 -> A1 DOES form a true time-ordered directed cycle
    probe_cycle = TransactionEvent(
        transaction_id="c_yes",
        timestamp=t0 + timedelta(minutes=15),
        account_id="a3",
        target_account_id="a1",
        amount=90.0,
        channel=ChannelType.P2P_TRANSFER,
    )
    sub_yes = store.extract_ego_subgraph(probe_cycle)
    assert (
        count_directed_transfer_cycles(
            sub_yes.graph,
            "account:a3",
            "account:a1",
            strict_time_order=True,
            reference_time=probe_cycle.timestamp,
        )
        == 1
    )


def test_hetero_and_rgcn_models_handle_missing_device_and_zero_tabular() -> None:
    store = InMemorySlidingGraphStore(GraphConfig(window_hours=72.0))
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    ev1 = TransactionEvent(
        transaction_id="h1",
        timestamp=t0,
        account_id="a1",
        target_account_id="a2",
        device_id=None,
        amount=100.0,
        channel=ChannelType.P2P_TRANSFER,
    )
    store.add_transaction(ev1)
    ev2 = TransactionEvent(
        transaction_id="h2",
        timestamp=t0 + timedelta(minutes=5),
        account_id="a2",
        merchant_id="m1",
        device_id=None,
        amount=50.0,
        channel=ChannelType.ECOMMERCE,
    )
    sub = store.extract_ego_subgraph(ev2)

    pyg_dir = subgraph_to_directed_typed_pyg(sub)
    pyg_dir.data.acc_idx = torch.tensor([pyg_dir.account_idx])
    pyg_dir.data.dev_idx = torch.tensor([pyg_dir.device_idx])
    pyg_dir.data.cp_idx = torch.tensor([pyg_dir.counterparty_idx])
    assert pyg_dir.device_idx == -1

    rgcn = RGCNTransactionGNN(
        node_in_channels=pyg_dir.data.x.shape[1], hidden_channels=16, embedding_dim=8
    )
    assert not rgcn.uses_tabular
    assert rgcn(Batch.from_data_list([pyg_dir.data])).shape == (1,)

    pure = PureGraphSAGEClassifier(
        node_in_channels=pyg_dir.data.x.shape[1], hidden_channels=16, embedding_dim=8
    )
    assert not pure.uses_tabular
    assert pure(Batch.from_data_list([pyg_dir.data])).shape == (1,)

    het = subgraph_to_hetero_pyg(sub)
    het.data.acc_idx = torch.tensor([het.account_idx])
    het.data.dev_idx = torch.tensor([het.device_idx])
    het.data.cp_idx = torch.tensor([het.counterparty_idx])
    het.data.cp_is_account = torch.tensor([1 if het.cp_is_account else 0])
    het_model = HeteroTransactionGNN(
        node_in_channels=11, hidden_channels=16, embedding_dim=8, use_tabular=False
    )
    assert not het_model.uses_tabular
    out = het_model(Batch.from_data_list([het.data]))
    assert out.shape == (1,)
    assert torch.isfinite(out).all()


def test_ring_discovery_and_splitters_and_calibration() -> None:
    cfg = DataPipelineConfig(
        seed=5,
        num_accounts=120,
        num_merchants=20,
        num_devices=100,
        num_benign_transactions=400,
        num_shared_device_rings=3,
        num_mule_chains=3,
        num_merchant_collusion_rings=2,
        include_hard_negatives=True,
    )
    df, gt = generate_hard_negative_dataset(cfg)
    rd = ring_disjoint_split(df)
    tr_r = set(rd.train["ring_id"].dropna())
    va_r = set(rd.val["ring_id"].dropna())
    te_r = set(rd.test["ring_id"].dropna())
    assert tr_r.isdisjoint(va_r) and tr_r.isdisjoint(te_r) and va_r.isdisjoint(te_r)

    ed = entity_disjoint_split(df)
    assert set(ed.train["account_id"]).isdisjoint(set(ed.test["account_id"]))
    assert len(rolling_origin_splits(df, n_folds=2)) == 2

    store = InMemorySlidingGraphStore(GraphConfig(window_hours=168.0))
    from graphguard.data.generator import events_from_dataframe

    store.replay_transactions(events_from_dataframe(df))
    cands = RingCandidateGenerator().discover(store)
    assert len(cands) >= 3
    report = evaluate_ring_candidates(cands, gt, score_threshold=0.0)
    assert report["ring_recall"] > 0.5

    # Calibration & bootstrap CI helpers
    rng = np.random.default_rng(0)
    y = np.array([0] * 40 + [1] * 15)
    p = np.clip(y * 0.6 + rng.uniform(0.05, 0.35, size=len(y)), 0.01, 0.99)
    cal = fit_calibrator(p, y, method="platt")
    assert cal.status == "calibrated_platt"
    assert 0.0 <= compute_calibration_metrics(y, cal.transform(p))["brier_score"] <= 1.0
    assert 0.0 <= select_threshold_for_alert_budget(p, alerts_per_1k=100.0) <= 1.0
    ci = ring_bootstrap_ci(y, p, [None] * 40 + ["r1"] * 5 + ["r2"] * 5 + ["r3"] * 5, n_boot=50)
    assert ci["low"] <= ci["high"]


def test_sqlite_durability_auth_and_checksum_enforcement(tmp_path: Path) -> None:
    cfg = AppConfig(
        data=DataPipelineConfig(
            seed=17,
            num_accounts=80,
            num_merchants=15,
            num_devices=60,
            num_benign_transactions=400,
            num_shared_device_rings=3,
            num_mule_chains=3,
            num_merchant_collusion_rings=3,
        ),
        model=ModelConfig(
            gnn_arch="hetero_sage",
            gnn_hidden_dim=24,
            gnn_embedding_dim=12,
            gnn_epochs=4,
            xgb_n_estimators=25,
            oof_folds=2,
        ),
    )
    art_dir = tmp_path / "het_artifacts"
    train_and_evaluate(cfg, artifact_dir=art_dir)
    assert len(verify_artifact_checksums(art_dir)) >= 4

    # Production mode must fail closed without API key
    with pytest.raises(RuntimeError, match="GRAPHGUARD_API_KEY"):
        create_app(artifact_dir=art_dir, env="production", api_key="")

    db_path = tmp_path / "state.db"
    alert_log = tmp_path / "alerts.jsonl"
    app = create_app(
        artifact_dir=art_dir,
        alert_log_path=alert_log,
        state_db_path=db_path,
        api_key="test-secret-key",
        risk_threshold=0.2,
    )
    t0 = datetime(2026, 1, 8, 12, 0, tzinfo=UTC)
    with TestClient(app) as client:
        # Missing API key -> 401
        r_unauth = client.get("/v1/metrics")
        assert r_unauth.status_code == 401
        headers = {"X-API-Key": "test-secret-key"}

        for k in range(3):
            r = client.post(
                "/v1/transactions/score",
                headers=headers,
                json={
                    "transaction_id": f"dur_tx_{k}",
                    "timestamp": (t0 + timedelta(minutes=k * 2)).isoformat(),
                    "account_id": f"dur_acc_{k}",
                    "merchant_id": "dur_mer_1",
                    "device_id": "dur_dev_shared",
                    "amount": 120.0,
                    "channel": "ecommerce",
                },
            )
            assert r.status_code == 200
            assert r.headers["X-Content-Type-Options"] == "nosniff"
            assert r.json()["explanation"]["edge_saliency_source"] == "auxiliary_hetero_sage"

        rings = client.get("/v1/rings", headers=headers)
        assert rings.status_code == 200
        ring_list = rings.json()
        assert len(ring_list) >= 1
        cid = ring_list[0]["candidate_id"]

        disp = client.post(
            f"/v1/rings/{cid}/disposition",
            headers=headers,
            json={
                "disposition": RingDisposition.NEEDS_REVIEW.value,
                "analyst_id": "analyst_1",
                "note": "Escalated for check",
            },
        )
        assert disp.status_code == 200

    # Restart service pointing at same SQLite DB -> graph & ring disposition must survive
    restarted = GraphGuardInferenceService.from_artifact_dir(art_dir, state_db_path=db_path)
    try:
        assert restarted.store.stats()["nodes"] == 5  # 3 accounts + 1 merchant + 1 device
        cand = restarted.get_ring_candidate(cid)
        assert cand is not None
        assert cand.disposition == RingDisposition.NEEDS_REVIEW
        # Perturbation helper executes against exact final XGBoost model
        impacts = compute_hybrid_perturbation_impact(
            restarted.artifacts,
            np.zeros(len(restarted.artifacts.hybrid_feature_names), dtype=np.float32),
        )
        assert "dev_shared_accounts" in impacts
    finally:
        restarted.close()

    # Tampering artifact file must raise ValueError on load
    (art_dir / "metadata.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_artifacts(art_dir)

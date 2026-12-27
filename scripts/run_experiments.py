"""Run Blueprint Experiments 1-4 (shortcut ablation, hetero graph, ring eval, adapters)."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from graphguard.config import DataPipelineConfig, ModelConfig
from graphguard.data.adapters import load_amlsim_csv, load_paysim_csv
from graphguard.data.generator import events_from_dataframe, generate_synthetic_transactions
from graphguard.data.scenarios import generate_hard_negative_dataset
from graphguard.data.splitter import ring_disjoint_split, temporal_split
from graphguard.graph.features import (
    CHANNEL_FEATURE_INDICES,
    DEVICE_STRUCTURAL_FEATURE_NAMES,
    TABULAR_FEATURE_NAMES,
    TX_GRAPH_FEATURE_NAMES,
)
from graphguard.graph.store import InMemorySlidingGraphStore
from graphguard.models.dataset import prepare_causal_splits
from graphguard.models.eval import compute_classification_metrics
from graphguard.models.pipeline import (
    _apply_node_scaler,
    _build_xgb_classifier,
    _fit_node_scaler,
    _fit_xgb_with_val,
    _set_seed,
    _train_gnn,
    predict_gnn_probs,
)
from graphguard.models.provenance import get_environment_versions, get_git_commit
from graphguard.rings import (
    RingCandidateGenerator,
    RingCandidateRanker,
    evaluate_ring_candidates,
    match_candidate_labels,
)
from graphguard.schemas import GraphConfig


def _run_experiment_1_shortcut_ablation(seed: int = 42) -> dict[str, Any]:
    """Compare tabular & graph-feature XGBoost across channel/device/structure ablations."""
    cfg_legacy = DataPipelineConfig(
        seed=seed,
        num_accounts=300,
        num_merchants=45,
        num_devices=250,
        num_benign_transactions=2000,
        num_shared_device_rings=6,
        num_mule_chains=5,
        num_merchant_collusion_rings=4,
    )
    cfg_hn = cfg_legacy.model_copy(update={"include_hard_negatives": True})
    model_cfg = ModelConfig(xgb_n_estimators=120, xgb_max_depth=4, xgb_early_stopping_rounds=20)

    results: dict[str, Any] = {}
    for name, df in (
        ("legacy_simulator", generate_synthetic_transactions(cfg_legacy)),
        ("hard_negative_channel_diversified", generate_hard_negative_dataset(cfg_hn)[0]),
    ):
        split = temporal_split(df)
        tr_p, va_p, te_p = prepare_causal_splits(split, GraphConfig())

        tab_no_ch = [
            i for i in range(len(TABULAR_FEATURE_NAMES)) if i not in CHANNEL_FEATURE_INDICES
        ]
        full_no_ch = [
            i for i in range(len(TX_GRAPH_FEATURE_NAMES)) if i not in CHANNEL_FEATURE_INDICES
        ]
        full_no_dev = [
            i
            for i, fname in enumerate(TX_GRAPH_FEATURE_NAMES)
            if fname not in DEVICE_STRUCTURAL_FEATURE_NAMES
        ]
        full_no_struct = list(range(len(TABULAR_FEATURE_NAMES)))

        ablation_sets = {
            "tabular_all": (tr_p.tabular_x, va_p.tabular_x, te_p.tabular_x),
            "tabular_no_channel": (
                tr_p.tabular_x[:, tab_no_ch],
                va_p.tabular_x[:, tab_no_ch],
                te_p.tabular_x[:, tab_no_ch],
            ),
            "full_all": (tr_p.graph_x, va_p.graph_x, te_p.graph_x),
            "full_no_channel": (
                tr_p.graph_x[:, full_no_ch],
                va_p.graph_x[:, full_no_ch],
                te_p.graph_x[:, full_no_ch],
            ),
            "full_no_device": (
                tr_p.graph_x[:, full_no_dev],
                va_p.graph_x[:, full_no_dev],
                te_p.graph_x[:, full_no_dev],
            ),
            "full_no_graph_struct": (
                tr_p.graph_x[:, full_no_struct],
                va_p.graph_x[:, full_no_struct],
                te_p.graph_x[:, full_no_struct],
            ),
        }

        ds_res: dict[str, Any] = {}
        for abl_name, (xtr, xva, xte) in ablation_sets.items():
            clf = _build_xgb_classifier(tr_p.y, model_cfg, seed=seed, use_early_stopping=True)
            _fit_xgb_with_val(clf, xtr, tr_p.y, xva, va_p.y)
            probs = clf.predict_proba(xte)[:, 1]
            m = compute_classification_metrics(te_p.y, probs)
            ds_res[abl_name] = {
                "pr_auc": m["pr_auc"],
                "roc_auc": m["roc_auc"],
                "recall_at_1pct_fpr": m["recall_at_1pct_fpr"],
                "brier_score": m["brier_score"],
            }

        # Diagnostic: shuffled channel one-hot columns
        rng = np.random.default_rng(seed)
        xtr_shuf = tr_p.tabular_x.copy()
        xte_shuf = te_p.tabular_x.copy()
        xtr_shuf[:, list(CHANNEL_FEATURE_INDICES)] = xtr_shuf[rng.permutation(len(xtr_shuf))][
            :, list(CHANNEL_FEATURE_INDICES)
        ]
        xte_shuf[:, list(CHANNEL_FEATURE_INDICES)] = xte_shuf[rng.permutation(len(xte_shuf))][
            :, list(CHANNEL_FEATURE_INDICES)
        ]
        shuf_clf = _build_xgb_classifier(tr_p.y, model_cfg, seed=seed, use_early_stopping=True)
        _fit_xgb_with_val(shuf_clf, xtr_shuf, tr_p.y, va_p.tabular_x, va_p.y)
        sm = compute_classification_metrics(te_p.y, shuf_clf.predict_proba(xte_shuf)[:, 1])
        ds_res["tabular_shuffled_channel_diag"] = {
            "pr_auc": sm["pr_auc"],
            "roc_auc": sm["roc_auc"],
            "recall_at_1pct_fpr": sm["recall_at_1pct_fpr"],
            "brier_score": sm["brier_score"],
        }
        results[name] = ds_res
    return results


def _run_experiment_2_graph_representations(seed: int = 42, epochs: int = 12) -> dict[str, Any]:
    """Compare true graph-only homogeneous bidirectional vs directed R-GCN vs HeteroConv."""
    cfg_hn = DataPipelineConfig(
        seed=seed,
        num_accounts=220,
        num_merchants=35,
        num_devices=180,
        num_benign_transactions=1200,
        num_shared_device_rings=6,
        num_mule_chains=6,
        num_merchant_collusion_rings=5,
        include_hard_negatives=True,
    )
    df, _ = generate_hard_negative_dataset(cfg_hn)
    split = ring_disjoint_split(df, seed=seed)
    tr_p, va_p, te_p = prepare_causal_splits(
        split, GraphConfig(), build_directed_pyg=True, build_hetero_pyg=True
    )
    model_cfg = ModelConfig(
        gnn_hidden_dim=32, gnn_embedding_dim=16, gnn_epochs=epochs, gnn_lr=0.005
    )
    device = torch.device("cpu")
    out: dict[str, Any] = {}

    for arch, key in (
        ("graphsage_graph_only", "homog_bidir_graphsage_graph_only"),
        ("rgcn", "homog_directed_rgcn_graph_only"),
        ("hetero_sage", "hetero_typed_directed_sage_graph_only"),
    ):
        _set_seed(seed)
        if arch == "hetero_sage":
            raw_tr, raw_va, raw_te = (
                tr_p.hetero_pyg_data_list,
                va_p.hetero_pyg_data_list,
                te_p.hetero_pyg_data_list,
            )
        elif arch == "rgcn":
            raw_tr, raw_va, raw_te = (
                tr_p.directed_pyg_data_list,
                va_p.directed_pyg_data_list,
                te_p.directed_pyg_data_list,
            )
        else:
            raw_tr, raw_va, raw_te = tr_p.pyg_data_list, va_p.pyg_data_list, te_p.pyg_data_list

        mean, std = _fit_node_scaler(raw_tr)
        tr_s = _apply_node_scaler(raw_tr, mean, std)
        va_s = _apply_node_scaler(raw_va, mean, std)
        te_s = _apply_node_scaler(raw_te, mean, std)
        model = _train_gnn(tr_s, va_s, va_p.y, model_cfg, device=device, arch=arch)
        probs = predict_gnn_probs(model, te_s, device=device)
        out[key] = compute_classification_metrics(te_p.y, probs)
    return out


def _run_experiment_3_ring_discovery(seed: int = 42) -> dict[str, Any]:
    """Evaluate Stage 1 motif discovery + Stage 2 ranker on hard-negative scenarios."""
    cfg_hn = DataPipelineConfig(
        seed=seed,
        num_accounts=260,
        num_merchants=40,
        num_devices=220,
        num_benign_transactions=1800,
        num_shared_device_rings=8,
        num_mule_chains=6,
        num_merchant_collusion_rings=6,
        include_hard_negatives=True,
    )
    df, gt_rings = generate_hard_negative_dataset(cfg_hn)
    split = ring_disjoint_split(df, seed=seed)
    gen = RingCandidateGenerator()

    def _collect_candidates_in_partition(part_df, store: InMemorySlidingGraphStore):
        evs = events_from_dataframe(part_df)
        seen_by_id: dict[str, Any] = {}
        # Scan periodically so discovery_time reflects earliest detection, not end-of-stream
        step = max(len(evs) // 12, 1)
        for i, ev in enumerate(evs):
            store.add_transaction(ev)
            if (i + 1) % step == 0 or i == len(evs) - 1:
                for cand in gen.discover(store, discovery_time=ev.timestamp):
                    existing = seen_by_id.get(cand.candidate_id)
                    if existing is None:
                        seen_by_id[cand.candidate_id] = cand
                    else:
                        seen_by_id[cand.candidate_id] = cand.model_copy(
                            update={"discovery_time": existing.discovery_time}
                        )
        return gen._deduplicate(list(seen_by_id.values()))

    store = InMemorySlidingGraphStore(GraphConfig(window_hours=72.0))
    tr_cands = _collect_candidates_in_partition(split.train, store)
    va_cands = _collect_candidates_in_partition(split.val, store)
    te_cands = _collect_candidates_in_partition(split.test, store)

    tr_gt_ids = set(split.train["ring_id"].dropna().astype(str))
    va_gt_ids = set(split.val["ring_id"].dropna().astype(str))
    te_gt_ids = set(split.test["ring_id"].dropna().astype(str))

    tr_gt = [r for r in gt_rings if r.ring_id in tr_gt_ids or not r.is_fraud]
    va_gt = [r for r in gt_rings if r.ring_id in va_gt_ids or not r.is_fraud]
    te_tx_set = set(split.test["transaction_id"].astype(str))
    te_gt = [
        r
        for r in gt_rings
        if (r.ring_id in te_gt_ids) or (not r.is_fraud and len(r.transaction_ids & te_tx_set) >= 2)
    ]

    tr_y, _ = match_candidate_labels(tr_cands, tr_gt)
    va_y, _ = match_candidate_labels(va_cands, va_gt)

    ranker = RingCandidateRanker(seed=seed)
    heur_scored = ranker.score_candidates(te_cands)
    heur_eval = evaluate_ring_candidates(heur_scored, te_gt, score_threshold=0.35)

    cal_status = ranker.fit(
        tr_cands, np.array(tr_y), val_candidates=va_cands, val_labels=np.array(va_y)
    )
    # Choose supervised threshold on validation candidates (max F1), never on test
    va_scored = ranker.score_candidates(va_cands)
    va_probs = np.array([c.risk_score for c in va_scored])
    va_y_sorted = np.array(match_candidate_labels(va_scored, va_gt)[0])
    best_thr, best_f1 = 0.5, -1.0
    if len(va_probs) > 0 and len(np.unique(va_y_sorted)) > 1:
        for cand_thr in np.linspace(0.05, 0.90, 18):
            preds = (va_probs >= cand_thr).astype(np.int64)
            tp = int(((preds == 1) & (va_y_sorted == 1)).sum())
            fp = int(((preds == 1) & (va_y_sorted == 0)).sum())
            fn = int(((preds == 0) & (va_y_sorted == 1)).sum())
            f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
            if f1 > best_f1:
                best_f1 = f1
                best_thr = float(cand_thr)

    sup_scored = ranker.score_candidates(te_cands)
    te_y_sup, _ = match_candidate_labels(sup_scored, te_gt)
    te_p_sup = np.array([c.risk_score for c in sup_scored])
    sup_cls = compute_classification_metrics(np.array(te_y_sup), te_p_sup, threshold=best_thr)
    sup_eval = evaluate_ring_candidates(sup_scored, te_gt, score_threshold=best_thr)
    sup_eval["val_selected_threshold"] = round(best_thr, 4)
    sup_eval["candidate_pr_auc"] = sup_cls["pr_auc"]
    sup_eval["candidate_roc_auc"] = sup_cls["roc_auc"]

    return {
        "train_candidates": len(tr_cands),
        "train_positive_candidates": int(sum(tr_y)),
        "val_candidates": len(va_cands),
        "val_positive_candidates": int(sum(va_y)),
        "ranker_calibration_status": cal_status,
        "heuristic_stage1_only": heur_eval,
        "supervised_stage2_ranker": sup_eval,
    }


def _run_experiment_4_adapter_validation() -> dict[str, Any]:
    """Validate PaySim and AMLSim adapter capability/missingness contracts on schema fixtures."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        paysim_csv = tmp / "paysim_fixture.csv"
        paysim_csv.write_text(
            "step,type,amount,nameOrig,nameDest,isFraud,isFlaggedFraud\n"
            "1,TRANSFER,1200.0,C100,C200,1,0\n"
            "2,CASH_OUT,1200.0,C200,C300,1,0\n"
            "3,PAYMENT,45.5,C101,M500,0,0\n"
            "4,CASH_IN,300.0,C102,C103,0,0\n",
            encoding="utf-8",
        )
        amlsim_tx = tmp / "amlsim_tx.csv"
        amlsim_tx.write_text(
            "TX_ID,SENDER_ACCOUNT_ID,RECEIVER_ACCOUNT_ID,TX_TYPE,TX_AMOUNT,TIMESTAMP,IS_FRAUD\n"
            "1,A1,A2,TRANSFER,500.0,2026-01-01T10:00:00Z,1\n"
            "2,A2,A3,TRANSFER,475.0,2026-01-01T11:00:00Z,1\n"
            "3,A3,A1,TRANSFER,450.0,2026-01-01T12:00:00Z,1\n"
            "4,A10,A11,TRANSFER,80.0,2026-01-02T09:00:00Z,0\n",
            encoding="utf-8",
        )
        amlsim_alerts = tmp / "amlsim_alerts.csv"
        amlsim_alerts.write_text(
            "TX_ID,ALERT_ID,ALERT_TYPE\n1,99,cycle\n2,99,cycle\n3,99,cycle\n",
            encoding="utf-8",
        )

        ps = load_paysim_csv(paysim_csv)
        am = load_amlsim_csv(amlsim_tx, alerts_path=amlsim_alerts)

        return {
            "paysim_fixture_report": ps.report.model_dump(mode="json"),
            "amlsim_fixture_report": am.report.model_dump(mode="json"),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GraphGuard blueprint experiments 1-4.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--output", type=str, default="docs/experiments_report.json")
    args = parser.parse_args()

    print("Running Experiment 1: shortcut ablation...", flush=True)
    exp1 = _run_experiment_1_shortcut_ablation(args.seed)
    print("Running Experiment 2: graph representations...", flush=True)
    exp2 = _run_experiment_2_graph_representations(args.seed, epochs=args.epochs)
    print("Running Experiment 3: ring candidate discovery...", flush=True)
    exp3 = _run_experiment_3_ring_discovery(args.seed)
    print("Running Experiment 4: external adapter validation...", flush=True)
    exp4 = _run_experiment_4_adapter_validation()
    report = {
        "git_commit": get_git_commit(),
        "environment": get_environment_versions(),
        "seed": args.seed,
        "scope_note": (
            "Experiments use internal synthetic generators (legacy and hard-negative) plus "
            "schema-fidelity adapter fixtures; NOT real-world bank datasets."
        ),
        "experiment_1_shortcut_ablation": exp1,
        "experiment_2_graph_representations": exp2,
        "experiment_3_ring_discovery": exp3,
        "experiment_4_adapter_validation": exp4,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

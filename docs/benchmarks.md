# GraphGuard Benchmarks & Blueprint Experiments

> **Scope Warning:** All metrics below were measured on **internal synthetic generators**
> (legacy fixture and channel-diversified hard-negative scenarios) and **schema-fidelity
> adapter fixtures**. They do **not** establish real-world banking fraud performance.
> Full JSON output lives in [`docs/experiments_report.json`](experiments_report.json).

- **Branch:** `deep_signal_leaps_21h32` (base commit `6f94b23`, isolated from `main`)
- **Environment:** Python `3.11.17`, `torch 2.5.1`, `torch-geometric 2.8.1`, `xgboost 3.2.0`, `scikit-learn 1.9.1`, `pandas 2.3.3`, `numpy 2.4.6`, `networkx 3.6.1`
- **Seed:** `42` (Experiments 1–3)

---

## Experiment 1 — Channel & Simulator Shortcut Ablation

Tests whether performance depends on simulator-specific channel assignments or graph structure (XGBoost with early stopping on validation PR-AUC, chronological 60/20/20 split).

| Feature Set | Legacy PR-AUC | Legacy ROC-AUC | Legacy R@1%FPR | Hard-Neg PR-AUC | Hard-Neg ROC-AUC | Hard-Neg R@1%FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `tabular_all` | 0.1650 | 0.7038 | 0.0000 | 0.0706 | 0.5273 | 0.0000 |
| `tabular_no_channel` | 0.1366 | 0.6209 | 0.0000 | 0.1217 | 0.5368 | 0.0667 |
| `tabular_shuffled_channel_diag` | 0.1516 | 0.6341 | 0.0790 | 0.1002 | 0.5683 | 0.0333 |
| `full_all` (tab + graph struct) | 0.9867 | 0.9986 | 0.9211 | 0.9989 | 0.9999 | 1.0000 |
| `full_no_channel` | 0.9781 | 0.9976 | 0.9211 | 1.0000 | 1.0000 | 1.0000 |
| `full_no_device` | 0.9290 | 0.9860 | 0.7105 | 0.9844 | 0.9984 | 0.9667 |
| `full_no_graph_struct` | 0.1650 | 0.7038 | 0.0000 | 0.0706 | 0.5273 | 0.0000 |

**Takeaway:** Removing `channel` does not collapse graph-feature models (`full_no_channel` retains `0.9781` legacy and `1.0000` hard-negative PR-AUC). Removing **graph structural features** collapses performance back to the weak tabular baseline (`0.1650` / `0.0706`), and removing **device-sharing features** drops legacy Recall@1%FPR by **21.1 pp** (`0.9211` → `0.7105`).

---

## Experiment 2 — True Graph-Only Representation Ablation

All three models exclude `tab_x` completely (true graph-only heads), trained for 8 epochs on CPU on the **channel-diversified hard-negative dataset** (`1,200` benign tx, `ring_disjoint_split`, seed `42`, hidden dim `32`, embedding dim `16`).

| Architecture | ROC-AUC | PR-AUC | F1 | Recall@1%FPR | Recall@5%FPR | Brier | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `homog_bidir_graphsage_graph_only` | 0.9982 | 0.9876 | 0.9067 | 0.9500 | 1.0000 | 0.0136 | 0.0317 |
| `homog_directed_rgcn_graph_only` | 0.9949 | 0.9687 | 0.8800 | 0.8250 | 1.0000 | 0.0202 | 0.0411 |
| `hetero_typed_directed_sage_graph_only` | 0.9957 | 0.9746 | 0.8831 | 0.8500 | 0.9750 | 0.0187 | **0.0235** |

**Takeaway:** Under this small CPU budget (8 epochs, synthetic hard-negative fixture), `hetero_typed_directed_sage_graph_only` achieved the **lowest ECE (`0.0235`)** while `homog_bidir_graphsage_graph_only` achieved slightly higher PR-AUC (`0.9876`) and Recall@1%FPR (`0.9500`). We do **not** claim the heterogeneous model dominates here; it requires broader external multi-simulator benchmarks (AMLSim/PaySim) and longer training to justify replacing simpler baselines.

---

## Experiment 3 — Ring Candidate Discovery & Ranking (Distinct from Tx Classification)

Evaluated on `ring_disjoint_split` of the hard-negative dataset (`4` test fraud rings, `4` legitimate coordinated hard negatives: household shared devices & fixed-amount treasury settlement cycles). Cross-snapshot deduplication reduced generated candidates from `852` (raw unmerged snapshots) to `283`. Stage 2 threshold (`0.20`) was selected on the validation split (`276` candidates, `9` positive), never on test.

| Stage | Raised | Ring Recall | Ring Precision | Member P / R | Tx Coverage | Mean TTFD (min) | Dup Rate | False Cands (Hard Negs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `heuristic_stage1_only` (`thr=0.35`) | 47 | **0.7500** | 0.1489 | 0.790 / 0.810 | 0.690 | 145.4 | 0.571 | 40 (**3**) |
| `supervised_stage2_ranker` (`val thr=0.20`, `calibrated_platt`) | 16 | 0.5000 | **0.1875** | **1.000** / **0.833** | **0.833** | **107.8** | **0.333** | 13 (**0**) |

- Stage 2 candidate ranking metrics: **`ROC-AUC = 0.9358`**, **`PR-AUC = 0.2070`**.
- **Takeaway:** Ring-level detection is substantially harder than transaction classification. The Stage 2 ranker eliminated **all** false candidates on the legitimate household and settlement hard negatives (`3` → `0`) and achieved `1.000` member-entity precision on matched rings, while missing 2/4 test rings at `thr=0.20` and still raising `13` background-coincidence false candidates. Expanding labelled ring diversity (e.g., AMLSim multi-configuration runs) is the primary lever for improving candidate PR-AUC.

---

## Experiment 4 — External Adapter Schema & Missingness Validation

Verified against schema-faithful PaySim and AMLSim fixture CSVs:

| Fixture | `graph_capable` | `has_device_id` | `has_ring_labels` | `has_real_timestamps` | `device_id` Missing | `currency_unknown` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `paysim` | `true` | `false` | `false` | `false` (relative hour steps) | **100%** (never fabricated) | **100%** (`UNK`) |
| `amlsim` | `true` | `false` | `true` (`ALERT_ID` eval-only) | `true` | **100%** (never fabricated) | **100%** (`UNK`) |

---

## Historical Baseline Reference (Commit `6f94b23`, Prior Simulator Run)

The following numbers are reproduced from the **pre-blueprint** `docs/benchmarks.md` (seeds `[42, 7, 99]`, `configs/default.yaml`, **not re-executed** in this run). In that historical run, the row previously labelled `gnn_only` actually used `TransactionGNNClassifier`, which **concatenated `tab_x` into its MLP head**; it is relabelled accurately below as `graphsage_plus_tabular`.

| Historical Model Label | ROC-AUC | PR-AUC | F1 | Recall@1%FPR | Recall@5%FPR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `tabular_xgboost` | 0.5991 ± 0.0744 | 0.0460 ± 0.0289 | 0.0795 ± 0.0669 | 0.0543 ± 0.0561 | 0.1294 ± 0.1075 |
| `graphsage_plus_tabular` *(formerly `gnn_only`)* | 1.0000 ± 0.0000 | 0.9987 ± 0.0018 | 0.9856 ± 0.0124 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| `gnn_xgboost` *(in-sample embeddings, uncalibrated)* | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9095 ± 0.0310 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

- Prior local CPU latency (single-process, warmed sliding graph): `12.02 ms` p50, `14.99 ms` p95 (not a concurrent load test).

# GraphGuard: Fraud Ring Detection with Graph Neural Networks

GraphGuard is an end-to-end graph-based fraud detection engine that models financial transactions as a dynamic network of **accounts, merchants, and devices**, combining an inductive **PyTorch Geometric GraphSAGE** encoder with **XGBoost** (inspired by NVIDIA’s Fraud Detection blueprint) to catch collusive fraud rings in near real time.

---

## Why Graph ML for Fraud?

Single-transaction tabular classifiers inspect payment attributes in isolation, missing coordinated fraud networks where individual transaction amounts and channels appear normal:
- **Shared-Device Account Takeover (ATO) Rings:** Multiple victim accounts suddenly transact from shared attacker devices within tight time windows.
- **Mule Transfer Chains:** Layered P2P transfers cycling funds across mule accounts (`A1 → A2 → A3 → A4 → A1`).
- **Collusive Merchant Bust-Out:** Coordinated accounts repeatedly transacting with shell merchants over shared devices.

GraphGuard models these multi-hop interactions dynamically using a **time-windowed transaction graph** and inductive GraphSAGE message passing.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Ingestion["1. Streaming & Synthetic Data"]
        Raw["Synthetic Ring Generator / CSV Adapter"] --> Validator["Pydantic Event Validator"]
    end

    subgraph GraphEngine["2. Sliding-Window Graph Engine"]
        Validator --> Store["InMemorySlidingGraphStore (72h Window)"]
        Store --> Subgraph["Bounded k-Hop Ego Subgraph + Structural Features"]
    end

    subgraph HybridML["3. Inductive GNN + XGBoost & Explainability"]
        Subgraph --> GNN["2-Layer GraphSAGE Encoder (PyG)"]
        GNN --> Fusion["Feature Fusion (Tabular + Graph Stats + Triplet Emb)"]
        Fusion --> XGB["XGBoost Risk Classifier"]
        GNN --> Explainer["Gradient Edge Saliency + TreeSHAP"]
        XGB --> Explainer
    end

    subgraph Serving["4. API, Alerts & Investigator UI"]
        XGB --> API["FastAPI Inference Service"]
        Explainer --> API
        API --> Alerts["JSONL Alert Sink"]
        API --> UI["Streamlit + Plotly Ring Explorer"]
    end
```

### Graph Schema & Inductive Design
- **Node Types (`EntityType`):** `account`, `merchant`, `device`
- **Edge Types (`EdgeType`):** `transacted_at` (`account → merchant`), `used_device` (`account → device`), `transferred_to` (`account → account`)
- **Inductive Node Features (9 dims):** entity type one-hot, log degree, log unique neighbors, window transaction count/amount, 1-hour burst velocity, and mean log amount (no transductive node-ID embeddings, enabling zero-retraining inference on unseen nodes).
- **Super-Node Protection:** Ego-subgraph expansion is bounded (`k_hops=2`, `max_neighbors_per_hop=25` sorted by recency) so high-degree legitimate merchants do not cause latency spikes.
- **Leakage-Free Temporal Splits:** Training, validation, and test datasets are partitioned strictly chronologically (`60% / 20% / 20%`) with causal graph advancement.

---

## Verified Benchmarks

Evaluated across 3 random seeds (`42, 7, 99`) on strictly chronological splits (see full report in [`docs/benchmarks.md`](docs/benchmarks.md)):

| Model | ROC-AUC | PR-AUC | F1 | Recall@1%FPR | Recall@5%FPR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `tabular_xgboost` (single-tx baseline) | `0.5991 ± 0.0744` | `0.0460 ± 0.0289` | `0.0795 ± 0.0669` | `0.0543 ± 0.0561` | `0.1294 ± 0.1075` |
| `gnn_only` (2-layer GraphSAGE) | `1.0000 ± 0.0000` | `0.9987 ± 0.0018` | `0.9856 ± 0.0124` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` |
| `gnn_xgboost` (GraphSAGE + Structural + XGBoost) | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `0.9095 ± 0.0310` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` |

- **Online CPU Scoring Latency (Warmed Sliding Graph):** `12.02 ms` median (`p50`), `14.99 ms` (`p95`) per transaction.

---

## Quickstart

### 1. Install Dependencies (`uv`, Python 3.11)
```bash
uv sync --extra dev --extra ui
```

### 2. Train & Benchmark Models
```bash
uv run python scripts/train.py --config configs/default.yaml --artifact-dir artifacts/latest
```

### 3. Run Real-Time Inference API
```bash
uv run uvicorn graphguard.api.app:app --host 0.0.0.0 --port 8000
```

Test scoring a transaction:
```bash
curl -X POST "http://127.0.0.1:8000/v1/transactions/score" \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "tx_demo_001",
    "timestamp": "2026-01-07T16:00:00Z",
    "account_id": "acc_demo_1",
    "merchant_id": "mer_0003",
    "device_id": "dev_demo_shared",
    "amount": 175.0,
    "channel": "ecommerce"
  }'
```

### 4. Stream Replay & Latency Check
```bash
uv run python scripts/replay_stream.py --in-process --limit 2000
```

### 5. Launch Interactive Fraud Ring Explorer (Streamlit)
```bash
uv run streamlit run src/graphguard/ui/dashboard.py
```

### 6. Explore the Walkthrough Notebook
Open [`notebooks/graphguard_walkthrough.ipynb`](notebooks/graphguard_walkthrough.ipynb) (or regenerate & execute via `uv run python scripts/build_notebook.py`).

---

## API Endpoints

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Liveness check, loaded model version, active graph node/edge counts |
| `POST /v1/transactions/score` | Incrementally score a transaction with optional `RingExplanation` (idempotent by `transaction_id`) |
| `POST /v1/transactions/batch` | Chronologically score a batch of transactions |
| `GET /v1/entities/{entity_type}/{entity_id}/subgraph` | Inspect active k-hop neighborhood for an `account`, `merchant`, or `device` |
| `GET /v1/alerts` | List recent flagged fraud alerts persisted to `logs/alerts.jsonl` |
| `GET /v1/metrics` | Offline benchmark metrics + live p50/p95 inference latency |

---

## Testing & Quality Checks

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

---

## Project Structure

```text
├── configs/default.yaml              # Pipeline, graph window, model, and API config
├── docs/benchmarks.md                # Multi-seed benchmark & latency report
├── notebooks/graphguard_walkthrough.ipynb
├── scripts/
│   ├── generate_data.py              # Synthetic dataset CLI generator
│   ├── train.py                      # End-to-end training & artifact export
│   ├── replay_stream.py              # Stream replay & latency benchmark
│   ├── benchmark.py                  # Multi-seed benchmark suite
│   └── build_notebook.py             # Reproducible notebook builder/executor
├── src/graphguard/
│   ├── schemas.py                    # Pydantic domain models & invariants
│   ├── config.py                     # YAML + environment settings
│   ├── data/                         # Synthetic ring generator, temporal splitter, CSV adapter
│   ├── graph/                        # Sliding-window GraphStore, structural features, PyG converter
│   ├── models/                       # GraphSAGE, GNN+XGBoost pipeline, eval, TreeSHAP/saliency explainer
│   ├── api/                          # Thread-safe inference service & FastAPI app
│   └── ui/                           # Streamlit dashboard & Plotly subgraph visualizer
├── tests/                            # Unit, anti-leakage, ML, explainer, API, and UI tests
├── Dockerfile
└── docker-compose.yml
```

# GraphGuard Benchmarks

Evaluated across seeds `[42, 7, 99]` on strictly chronological splits (train 60% / val 20% / test 20%).

## Model Comparison (Mean ± Std across seeds)

| Model | ROC-AUC | PR-AUC | F1 | Recall@1%FPR | Recall@5%FPR |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `tabular_xgboost` | 0.5991 ± 0.0744 | 0.0460 ± 0.0289 | 0.0795 ± 0.0669 | 0.0543 ± 0.0561 | 0.1294 ± 0.1075 |
| `gnn_only` | 1.0000 ± 0.0000 | 0.9987 ± 0.0018 | 0.9856 ± 0.0124 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| `gnn_xgboost` | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9095 ± 0.0310 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |

## Online Inference Latency (CPU, Warmed Sliding Graph)

- **p50 latency:** `12.02 ms / tx`
- **p95 latency:** `14.99 ms / tx`

## Per-Seed Breakdown

```json
[
  {
    "seed": 42,
    "models": {
      "tabular_xgboost": {
        "roc_auc": 0.58165,
        "pr_auc": 0.02557,
        "f1": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "recall_at_1pct_fpr": 0.0,
        "recall_at_5pct_fpr": 0.0,
        "threshold": 0.5,
        "by_ring_type": {
          "merchant_collusion": {
            "count": 14,
            "detected": 0,
            "recall": 0.0
          },
          "mule_chain": {
            "count": 12,
            "detected": 0,
            "recall": 0.0
          },
          "none": {
            "count": 1604,
            "false_positives": 58,
            "false_positive_rate": 0.03616
          },
          "shared_device_ato": {
            "count": 12,
            "detected": 0,
            "recall": 0.0
          }
        }
      },
      "gnn_only": {
        "roc_auc": 1.0,
        "pr_auc": 1.0,
        "f1": 1.0,
        "precision": 1.0,
        "recall": 1.0,
        "recall_at_1pct_fpr": 1.0,
        "recall_at_5pct_fpr": 1.0,
        "threshold": 0.5,
        "by_ring_type": {
          "merchant_collusion": {
            "count": 14,
            "detected": 14,
            "recall": 1.0
          },
          "mule_chain": {
            "count": 12,
            "detected": 12,
            "recall": 1.0
          },
          "none": {
            "count": 1604,
            "false_positives": 0,
            "false_positive_rate": 0.0
          },
          "shared_device_ato": {
            "count": 12,
            "detected": 12,
            "recall": 1.0
          }
        }
      },
      "gnn_xgboost": {
        "roc_auc": 1.0,
        "pr_auc": 1.0,
        "f1": 0.86567,
        "precision": 1.0,
        "recall": 0.76316,
        "recall_at_1pct_fpr": 1.0,
        "recall_at_5pct_fpr": 1.0,
        "threshold": 0.5,
        "by_ring_type": {
          "merchant_collusion": {
            "count": 14,
            "detected": 10,
            "recall": 0.71429
          },
          "mule_chain": {
            "count": 12,
            "detected": 11,
            "recall": 0.91667
          },
          "none": {
            "count": 1604,
            "false_positives": 0,
            "false_positive_rate": 0.0
          },
          "shared_device_ato": {
            "count": 12,
            "detected": 8,
            "recall": 0.66667
          }
        }
      }
    },
    "p50_latency_ms": 11.744,
    "p95_latency_ms": 14.817
  },
  {
    "seed": 7,
    "models": {
      "tabular_xgboost": {
        "roc_auc": 0.51798,
        "pr_auc": 0.02565,
        "f1": 0.07477,
        "precision": 0.05333,
        "recall": 0.125,
        "recall_at_1pct_fpr": 0.03125,
        "recall_at_5pct_fpr": 0.125,
        "threshold": 0.5,
        "by_ring_type": {
          "merchant_collusion": {
            "count": 14,
            "detected": 0,
            "recall": 0.0
          },
          "mule_chain": {
            "count": 8,
            "detected": 4,
            "recall": 0.5
          },
          "none": {
            "count": 1609,
            "false_positives": 71,
            "false_positive_rate": 0.04413
          },
          "shared_device_ato": {
            "count": 10,
            "detected": 0,
            "recall": 0.0
          }
        }
      },
      "gnn_only": {
        "roc_auc": 0.99992,
        "pr_auc": 0.99618,
        "f1": 0.9697,
        "precision": 0.94118,
        "recall": 1.0,
        "recall_at_1pct_fpr": 1.0,
        "recall_at_5pct_fpr": 1.0,
        "threshold": 0.5,
        "by_ring_type": {
          "merchant_collusion": {
            "count": 14,
            "detected": 14,
            "recall": 1.0
          },
          "mule_chain": {
            "count": 8,
            "detected": 8,
            "recall": 1.0
          },
          "none": {
            "count": 1609,
            "false_positives": 2,
            "false_positive_rate": 0.00124
          },
          "shared_device_ato": {
            "count": 10,
            "detected": 10,
            "recall": 1.0
          }
        }
      },
      "gnn_xgboost": {
        "roc_auc": 1.0,
        "pr_auc": 1.0,
        "f1": 0.93333,
        "precision": 1.0,
        "recall": 0.875,
        "recall_at_1pct_fpr": 1.0,
        "recall_at_5pct_fpr": 1.0,
        "threshold": 0.5,
        "by_ring_type": {
          "merchant_collusion": {
            "count": 14,
            "detected": 13,
            "recall": 0.92857
          },
          "mule_chain": {
            "count": 8,
            "detected": 7,
            "recall": 0.875
          },
          "none": {
            "count": 1609,
            "false_positives": 0,
            "false_positive_rate": 0.0
          },
          "shared_device_ato": {
            "count": 10,
            "detected": 8,
            "recall": 0.8
          }
        }
      }
    },
    "p50_latency_ms": 12.187,
    "p95_latency_ms": 15.23
  },
  {
    "seed": 99,
    "models": {
      "tabular_xgboost": {
        "roc_auc": 0.69772,
        "pr_auc": 0.08687,
        "f1": 0.16364,
        "precision": 0.125,
        "recall": 0.23684,
        "recall_at_1pct_fpr": 0.13158,
        "recall_at_5pct_fpr": 0.26316,
        "threshold": 0.5,
        "by_ring_type": {
          "merchant_collusion": {
            "count": 14,
            "detected": 0,
            "recall": 0.0
          },
          "mule_chain": {
            "count": 12,
            "detected": 6,
            "recall": 0.5
          },
          "none": {
            "count": 1601,
            "false_positives": 63,
            "false_positive_rate": 0.03935
          },
          "shared_device_ato": {
            "count": 12,
            "detected": 3,
            "recall": 0.25
          }
        }
      },
      "gnn_only": {
        "roc_auc": 1.0,
        "pr_auc": 1.0,
        "f1": 0.98701,
        "precision": 0.97436,
        "recall": 1.0,
        "recall_at_1pct_fpr": 1.0,
        "recall_at_5pct_fpr": 1.0,
        "threshold": 0.5,
        "by_ring_type": {
          "merchant_collusion": {
            "count": 14,
            "detected": 14,
            "recall": 1.0
          },
          "mule_chain": {
            "count": 12,
            "detected": 12,
            "recall": 1.0
          },
          "none": {
            "count": 1601,
            "false_positives": 1,
            "false_positive_rate": 0.00062
          },
          "shared_device_ato": {
            "count": 12,
            "detected": 12,
            "recall": 1.0
          }
        }
      },
      "gnn_xgboost": {
        "roc_auc": 1.0,
        "pr_auc": 1.0,
        "f1": 0.92958,
        "precision": 1.0,
        "recall": 0.86842,
        "recall_at_1pct_fpr": 1.0,
        "recall_at_5pct_fpr": 1.0,
        "threshold": 0.5,
        "by_ring_type": {
          "merchant_collusion": {
            "count": 14,
            "detected": 9,
            "recall": 0.64286
          },
          "mule_chain": {
            "count": 12,
            "detected": 12,
            "recall": 1.0
          },
          "none": {
            "count": 1601,
            "false_positives": 0,
            "false_positive_rate": 0.0
          },
          "shared_device_ato": {
            "count": 12,
            "detected": 12,
            "recall": 1.0
          }
        }
      }
    },
    "p50_latency_ms": 12.137,
    "p95_latency_ms": 14.918
  }
]
```

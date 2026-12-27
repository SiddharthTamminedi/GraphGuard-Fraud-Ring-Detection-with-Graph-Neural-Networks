"""Dataset generation, splitting, scenario fixtures, and external ingestion adapters."""

from graphguard.data.adapters import (
    AdapterResult,
    load_amlsim_csv,
    load_paysim_csv,
    load_snapshot_with_manifest,
    save_snapshot_with_manifest,
    sha256_file,
)
from graphguard.data.csv_adapter import (
    build_data_quality_report,
    load_tabular_csv_with_report,
    load_transactions_from_csv,
)
from graphguard.data.generator import (
    dataframe_from_events,
    events_from_dataframe,
    generate_synthetic_transactions,
    summarize_dataset,
)
from graphguard.data.scenarios import (
    GroundTruthRing,
    generate_hard_negative_dataset,
    ground_truth_rings_from_df,
    summarize_scenarios,
)
from graphguard.data.splitter import (
    TemporalSplit,
    entity_disjoint_split,
    ring_disjoint_split,
    rolling_origin_splits,
    temporal_split,
)

__all__ = [
    "AdapterResult",
    "GroundTruthRing",
    "TemporalSplit",
    "build_data_quality_report",
    "dataframe_from_events",
    "entity_disjoint_split",
    "events_from_dataframe",
    "generate_hard_negative_dataset",
    "generate_synthetic_transactions",
    "ground_truth_rings_from_df",
    "load_amlsim_csv",
    "load_paysim_csv",
    "load_snapshot_with_manifest",
    "load_tabular_csv_with_report",
    "load_transactions_from_csv",
    "ring_disjoint_split",
    "rolling_origin_splits",
    "save_snapshot_with_manifest",
    "sha256_file",
    "summarize_dataset",
    "summarize_scenarios",
    "temporal_split",
]

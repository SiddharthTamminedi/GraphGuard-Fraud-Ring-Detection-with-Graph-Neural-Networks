"""External dataset ingestion adapters with explicit capability reporting."""

from graphguard.data.adapters.amlsim import load_amlsim_csv
from graphguard.data.adapters.base import (
    AdapterResult,
    load_snapshot_with_manifest,
    save_snapshot_with_manifest,
    sha256_file,
)
from graphguard.data.adapters.paysim import load_paysim_csv

__all__ = [
    "AdapterResult",
    "load_amlsim_csv",
    "load_paysim_csv",
    "load_snapshot_with_manifest",
    "save_snapshot_with_manifest",
    "sha256_file",
]

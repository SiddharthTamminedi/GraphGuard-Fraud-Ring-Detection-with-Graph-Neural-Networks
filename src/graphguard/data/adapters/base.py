"""Shared dataset adapter helpers and immutable Parquet snapshot manifests."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from graphguard.data.generator import dataframe_from_events, events_from_dataframe
from graphguard.schemas import DataQualityReport, TransactionEvent


@dataclass
class AdapterResult:
    """Validated canonical events paired with an explicit capability/quality report."""

    events: list[TransactionEvent]
    report: DataQualityReport
    manifest: dict[str, Any]


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 checksum of a file using bounded reads."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_snapshot_with_manifest(
    events: list[TransactionEvent],
    report: DataQualityReport,
    output_dir: str | Path,
    *,
    dataset_name: str,
    source_url: str = "local",
    license_note: str = "verify_source_license_before_redistribution",
    raw_file_checksums: dict[str, str] | None = None,
) -> Path:
    """Write normalized Parquet snapshot alongside an immutable JSON manifest."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    parquet_path = out / f"{dataset_name}.parquet"
    df = dataframe_from_events(events)
    df.to_parquet(parquet_path, index=False)

    manifest = {
        "dataset_name": dataset_name,
        "source_system": report.source_system,
        "source_url": source_url,
        "license_note": license_note,
        "created_at_utc": datetime.now(tz=UTC).isoformat(),
        "parquet_file": parquet_path.name,
        "parquet_sha256": sha256_file(parquet_path),
        "raw_file_checksums": dict(raw_file_checksums or {}),
        "row_count": int(len(df)),
        "report": report.model_dump(mode="json"),
    }
    manifest_path = out / f"{dataset_name}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def load_snapshot_with_manifest(
    manifest_path: str | Path,
    *,
    verify_checksum: bool = True,
) -> AdapterResult:
    """Reload a Parquet snapshot and verify its SHA-256 integrity against the manifest."""
    mpath = Path(manifest_path)
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    parquet_path = mpath.parent / manifest["parquet_file"]
    if not parquet_path.exists():
        raise FileNotFoundError(f"Snapshot Parquet missing: {parquet_path}")
    if verify_checksum:
        actual = sha256_file(parquet_path)
        expected = manifest.get("parquet_sha256")
        if expected and actual != expected:
            raise ValueError(
                f"Snapshot checksum mismatch for {parquet_path}: expected {expected}, got {actual}"
            )
    df = pd.read_parquet(parquet_path)
    events = events_from_dataframe(df)
    report = DataQualityReport.model_validate(manifest["report"])
    return AdapterResult(events=events, report=report, manifest=manifest)

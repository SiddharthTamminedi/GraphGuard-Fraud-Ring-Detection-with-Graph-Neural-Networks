"""Immutable experiment manifests, environment metadata, and artifact SHA-256 checks."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from graphguard.data.adapters.base import sha256_file

FEATURE_SCHEMA_VERSION = "2.0.0"


def get_git_commit() -> str:
    """Return current HEAD git commit hash, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def get_environment_versions() -> dict[str, str]:
    """Capture Python and core ML dependency versions for reproducibility."""
    packages = (
        "torch",
        "torch-geometric",
        "xgboost",
        "scikit-learn",
        "pandas",
        "numpy",
        "networkx",
    )
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_run_manifest(
    artifact_dir: Path,
    *,
    model_version: str,
    gnn_arch: str,
    seed: int,
    config_dict: dict[str, Any],
    data_source: str,
    split_sizes: dict[str, int],
    calibration_status: str,
    threshold: float,
    artifact_files: list[str],
    data_sha256: str | None = None,
) -> dict[str, Any]:
    """Construct an immutable provenance manifest with SHA-256 checksums for all artifacts."""
    checksums: dict[str, str] = {}
    for fname in artifact_files:
        fpath = artifact_dir / fname
        if fpath.exists():
            checksums[fname] = sha256_file(fpath)

    return {
        "model_version": model_version,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "gnn_arch": gnn_arch,
        "created_at_utc": datetime.now(tz=UTC).isoformat(),
        "git_commit": get_git_commit(),
        "environment": get_environment_versions(),
        "seed": seed,
        "data_source": data_source,
        "data_sha256": data_sha256,
        "config_sha256": sha256_text(json.dumps(config_dict, sort_keys=True)),
        "split_sizes": split_sizes,
        "calibration_status": calibration_status,
        "frozen_threshold": float(threshold),
        "artifact_checksums": checksums,
    }


def verify_artifact_checksums(artifact_dir: str | Path) -> list[str]:
    """Verify SHA-256 checksums recorded in ``manifest.json`` if present.

    Returns the list of verified filenames; raises ``ValueError`` on mismatch or missing file.
    """
    root = Path(artifact_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checksums: dict[str, str] = manifest.get("artifact_checksums", {})
    verified: list[str] = []
    for fname, expected in checksums.items():
        fpath = root / fname
        if not fpath.exists():
            raise ValueError(f"Artifact file missing for checksum check: {fpath}")
        actual = sha256_file(fpath)
        if actual != expected:
            raise ValueError(
                f"Artifact checksum mismatch for {fpath}: expected {expected}, got {actual}"
            )
        verified.append(fname)
    return verified

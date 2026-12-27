"""Logging setup and keyed HMAC-SHA256 pseudonymization utilities."""

from __future__ import annotations

import hashlib
import hmac
import logging
import sys


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Create or return a formatted console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    return logger


def hash_entity_id(raw_id: str, salt: str, prefix: str = "") -> str:
    """Return a deterministic keyed HMAC-SHA256 pseudonymized entity identifier.

    Re-identification mappings must remain outside the model-serving process.
    """
    digest = hmac.new(
        salt.encode("utf-8"),
        raw_id.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:16]
    return f"{prefix}{digest}" if prefix else digest


pseudonymize_entity_id = hash_entity_id

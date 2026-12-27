"""Durable SQLite event ledger, idempotency cache, alerts, ring candidates, and dispositions."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from graphguard.schemas import (
    FraudAlert,
    RingCandidate,
    RingDisposition,
    RingDispositionRecord,
    RiskScoreResponse,
    TransactionEvent,
)


class SQLiteStateStore:
    """Single-node durable ledger backing deterministic replay and restart survival."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS events (
                    transaction_id TEXT PRIMARY KEY,
                    timestamp_utc TEXT NOT NULL,
                    ingested_at_utc TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_ts ON events(timestamp_utc);

                CREATE TABLE IF NOT EXISTS idempotency_cache (
                    transaction_id TEXT PRIMARY KEY,
                    response_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    transaction_id TEXT NOT NULL,
                    timestamp_utc TEXT NOT NULL,
                    account_id TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(timestamp_utc DESC);

                CREATE TABLE IF NOT EXISTS ring_candidates (
                    candidate_id TEXT PRIMARY KEY,
                    discovery_time_utc TEXT NOT NULL,
                    first_seen_utc TEXT NOT NULL,
                    last_seen_utc TEXT NOT NULL,
                    ring_type_hypothesis TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    disposition TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ring_dispositions (
                    disposition_id TEXT PRIMARY KEY,
                    candidate_id TEXT NOT NULL,
                    disposition TEXT NOT NULL,
                    analyst_id TEXT NOT NULL,
                    note TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def record_event(self, event: TransactionEvent) -> None:
        now = datetime.now(tz=UTC).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO events
                    (transaction_id, timestamp_utc, ingested_at_utc, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (event.transaction_id, event.timestamp.isoformat(), now, event.model_dump_json()),
            )

    def load_events_since(self, cutoff: datetime | None = None) -> list[TransactionEvent]:
        with self._lock:
            if cutoff is None:
                rows = self._conn.execute(
                    "SELECT payload_json FROM events ORDER BY timestamp_utc ASC, transaction_id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT payload_json FROM events WHERE timestamp_utc >= ? "
                    "ORDER BY timestamp_utc ASC, transaction_id ASC",
                    (cutoff.astimezone(UTC).isoformat(),),
                ).fetchall()
        return [TransactionEvent.model_validate_json(r[0]) for r in rows]

    def get_latest_event_time(self) -> datetime | None:
        with self._lock:
            row = self._conn.execute("SELECT MAX(timestamp_utc) FROM events").fetchone()
        if not row or row[0] is None:
            return None
        return datetime.fromisoformat(row[0]).astimezone(UTC)

    def get_cached_response(self, transaction_id: str) -> RiskScoreResponse | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT response_json FROM idempotency_cache WHERE transaction_id = ?",
                (transaction_id,),
            ).fetchone()
        return RiskScoreResponse.model_validate_json(row[0]) if row else None

    def put_cached_response(self, response: RiskScoreResponse) -> None:
        now = datetime.now(tz=UTC).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO idempotency_cache
                    (transaction_id, response_json, created_at_utc)
                VALUES (?, ?, ?)
                """,
                (response.transaction_id, response.model_dump_json(), now),
            )

    def record_alert(self, alert: FraudAlert) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO alerts
                    (alert_id, transaction_id, timestamp_utc, account_id, risk_score, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    alert.alert_id,
                    alert.transaction_id,
                    alert.timestamp.isoformat(),
                    alert.account_id,
                    alert.risk_score,
                    alert.model_dump_json(),
                ),
            )

    def list_alerts(self, limit: int = 50) -> list[FraudAlert]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM alerts ORDER BY timestamp_utc DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [FraudAlert.model_validate_json(r[0]) for r in rows]

    def upsert_ring_candidate(self, candidate: RingCandidate) -> None:
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT disposition FROM ring_candidates WHERE candidate_id = ?",
                (candidate.candidate_id,),
            ).fetchone()
            disp = existing[0] if existing else candidate.disposition.value
            stored = candidate.model_copy(update={"disposition": RingDisposition(disp)})
            self._conn.execute(
                """
                INSERT OR REPLACE INTO ring_candidates
                    (candidate_id, discovery_time_utc, first_seen_utc, last_seen_utc,
                     ring_type_hypothesis, risk_score, disposition, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stored.candidate_id,
                    stored.discovery_time.isoformat(),
                    stored.first_seen.isoformat(),
                    stored.last_seen.isoformat(),
                    stored.ring_type_hypothesis,
                    stored.risk_score,
                    stored.disposition.value,
                    stored.model_dump_json(),
                ),
            )

    def list_ring_candidates(self, limit: int = 50) -> list[RingCandidate]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM ring_candidates "
                "ORDER BY risk_score DESC, discovery_time_utc DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [RingCandidate.model_validate_json(r[0]) for r in rows]

    def get_ring_candidate(self, candidate_id: str) -> RingCandidate | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM ring_candidates WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
        return RingCandidate.model_validate_json(row[0]) if row else None

    def record_disposition(self, rec: RingDispositionRecord) -> bool:
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT payload_json FROM ring_candidates WHERE candidate_id = ?",
                (rec.candidate_id,),
            ).fetchone()
            if row is None:
                return False
            payload = json.loads(row[0])
            payload["disposition"] = rec.disposition.value
            self._conn.execute(
                "UPDATE ring_candidates SET disposition = ?, payload_json = ? "
                "WHERE candidate_id = ?",
                (rec.disposition.value, json.dumps(payload), rec.candidate_id),
            )
            self._conn.execute(
                """
                INSERT INTO ring_dispositions
                    (disposition_id, candidate_id, disposition, analyst_id, note, created_at_utc)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.disposition_id,
                    rec.candidate_id,
                    rec.disposition.value,
                    rec.analyst_id,
                    rec.note,
                    rec.created_at.isoformat(),
                ),
            )
            return True

    def count_events(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM events").fetchone()
        return int(row[0]) if row else 0

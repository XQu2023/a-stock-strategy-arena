"""Rebuildable SQLite index. Event files remain the source of truth."""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from app.research.forward_evidence.constants import (
    INDEX_FILENAME,
    INDEX_ROLE,
    SOURCE_OF_TRUTH,
)
from app.research.forward_evidence.events import natural_key

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
  content_sha256 TEXT PRIMARY KEY,
  event_id TEXT NOT NULL,
  event_type TEXT NOT NULL,
  created_at TEXT NOT NULL,
  session_id TEXT,
  signal_date TEXT,
  symbol TEXT,
  spec_id TEXT,
  spec_hash TEXT,
  source_snapshot_hash TEXT,
  observation_time TEXT,
  previous_event_id TEXT,
  code_hash TEXT,
  git_head TEXT,
  status TEXT,
  relpath TEXT NOT NULL,
  accepted INTEGER NOT NULL DEFAULT 0,
  event_type_k TEXT NOT NULL,
  signal_date_k TEXT NOT NULL,
  symbol_k TEXT NOT NULL,
  spec_id_k TEXT NOT NULL,
  observation_time_k TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_events_natural
  ON events(event_type_k, signal_date_k, symbol_k, spec_id_k, observation_time_k);
CREATE INDEX IF NOT EXISTS ix_events_session ON events(session_id);
CREATE INDEX IF NOT EXISTS ix_events_pending ON events(accepted, session_id);
CREATE TABLE IF NOT EXISTS sessions (
  session_id TEXT PRIMARY KEY,
  relpath TEXT,
  status TEXT NOT NULL,
  committed_at TEXT,
  commit_relpath TEXT
);
"""


class IndexInconsistentError(RuntimeError):
    """SQLite drifted from event files. Caller must rebuild from files."""


def connect(vault_root: Path) -> sqlite3.Connection:
    path = Path(vault_root) / INDEX_FILENAME
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    conn.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?), (?, ?)",
        ("source_of_truth", SOURCE_OF_TRUTH, "index_role", INDEX_ROLE),
    )
    conn.commit()
    return conn


def insert_event_ref(conn: sqlite3.Connection, event: dict[str, Any], relpath: str, *, accepted: bool) -> None:
    key = natural_key(event)
    conn.execute(
        """
        INSERT INTO events(
          content_sha256, event_id, event_type, created_at, session_id,
          signal_date, symbol, spec_id, spec_hash, source_snapshot_hash,
          observation_time, previous_event_id, code_hash, git_head, status,
          relpath, accepted,
          event_type_k, signal_date_k, symbol_k, spec_id_k, observation_time_k
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            event["content_sha256"],
            event["event_id"],
            event["event_type"],
            event["created_at"],
            event.get("session_id"),
            event.get("signal_date"),
            event.get("symbol"),
            event.get("spec_id"),
            event.get("spec_hash"),
            event.get("source_snapshot_hash"),
            event.get("observation_time"),
            event.get("previous_event_id"),
            event.get("code_hash"),
            event.get("git_head"),
            event.get("status"),
            relpath,
            1 if accepted else 0,
            *key,
        ),
    )


def lookup_natural_key(conn: sqlite3.Connection, key: tuple[str, str, str, str, str]) -> dict[str, Any] | None:
    row = conn.execute(
        """
        SELECT * FROM events
        WHERE event_type_k=? AND signal_date_k=? AND symbol_k=?
          AND spec_id_k=? AND observation_time_k=?
        """,
        key,
    ).fetchone()
    return dict(row) if row else None


def pending_sessions(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT session_id FROM sessions WHERE status != 'ACCEPTED' ORDER BY session_id"
    ).fetchall()
    return [row["session_id"] for row in rows]


def wipe(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM events")
    conn.execute("DELETE FROM sessions")
    conn.commit()

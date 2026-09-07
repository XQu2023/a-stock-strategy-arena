"""Forward Evidence vault. Immutable event files are the source of truth."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.research.forward_evidence.atomic import SimulatedCrash, atomic_write_bytes, is_partial_name
from app.research.forward_evidence.citations import write_citation
from app.research.forward_evidence.constants import (
    COMMIT_FILENAME,
    EVENT_ACCEPTED,
    EVENT_STAGED,
    INDEX_FILENAME,
    INDEX_ROLE,
    SESSION_ACCEPTED,
    SESSION_UNCOMMITTED,
    SOURCE_OF_TRUTH,
    VAULT_DIRS,
)
from app.research.forward_evidence.events import (
    DuplicateNaturalKeyError,
    content_sha256_of,
    natural_key,
    normalize_event,
)
from app.research.forward_evidence.index import (
    connect,
    insert_event_ref,
    lookup_natural_key,
    wipe,
)
from app.research.forward_evidence.isolation import assert_forward_evidence_write, assert_vault_root_legal
from app.research.forward_evidence.paths import is_under

# Documented rule: never treat SQLite as the only truth.
SOURCE_OF_TRUTH_RULE = (
    "IMMUTABLE EVENT FILES = SOURCE OF TRUTH; "
    "index.sqlite = REBUILDABLE INDEX ONLY. "
    "If DB and files disagree, event files win and the DB is rebuilt."
)


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


class VaultIntegrityError(RuntimeError):
    """Vault state is not safe to accept."""


class ForwardEvidenceVault:
    def __init__(self, root: Path, *, repo: Path | None = None) -> None:
        self.root = assert_vault_root_legal(Path(root), repo=repo)
        self.repo = repo
        assert_forward_evidence_write(self.root, self.root, repo=repo)

    def ensure_layout(self) -> None:
        assert_forward_evidence_write(self.root, self.root, repo=self.repo)
        for name in VAULT_DIRS:
            dest = self.root / name
            dest.mkdir(parents=True, exist_ok=True)
            assert_forward_evidence_write(dest, self.root, repo=self.repo)

    def index_path(self) -> Path:
        return self.root / INDEX_FILENAME

    def _guard(self, path: Path) -> Path:
        return assert_forward_evidence_write(path, self.root, repo=self.repo)

    def event_relpath(self, event: dict[str, Any]) -> str:
        stamp = str(event.get("signal_date") or event["created_at"])[:10]
        year, month = stamp.split("-")[0], stamp.split("-")[1]
        return f"events/{year}/{month}/{event['content_sha256']}.json"

    def event_path(self, event: dict[str, Any]) -> Path:
        return self.root / self.event_relpath(event)

    def _write_json(self, dest: Path, payload: dict[str, Any], *, crash_before_rename: bool = False) -> bool:
        self._guard(dest)
        text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        return atomic_write_bytes(dest, text.encode("utf-8"), crash_before_rename=crash_before_rename)

    def iter_event_files(self) -> list[Path]:
        root = self.root / "events"
        if not root.is_dir():
            return []
        out: list[Path] = []
        for path in sorted(root.rglob("*.json")):
            if is_partial_name(path.name):
                continue
            out.append(path)
        return out

    def load_event_file(self, path: Path) -> dict[str, Any]:
        event = json.loads(path.read_text(encoding="utf-8"))
        digest = content_sha256_of(event)
        if event.get("content_sha256") != digest:
            raise VaultIntegrityError(f"content_sha256 mismatch: {path}")
        if path.stem != digest:
            raise VaultIntegrityError(f"filename is not content hash: {path}")
        return normalize_event(event)

    def find_event_by_natural_key(self, key: tuple[str, str, str, str, str]) -> dict[str, Any] | None:
        for path in self.iter_event_files():
            event = self.load_event_file(path)
            if natural_key(event) == key:
                return event
        return None

    def append_event(
        self,
        payload: dict[str, Any],
        *,
        crash_before_rename: bool = False,
        crash_after_event_before_index: bool = False,
    ) -> dict[str, Any]:
        event = normalize_event(payload)
        dest = self.event_path(event)
        self._guard(dest)
        existing = self.find_event_by_natural_key(natural_key(event))
        if existing is not None:
            if existing["content_sha256"] == event["content_sha256"]:
                return existing
            raise DuplicateNaturalKeyError(
                "same natural key with different payload; revision path required"
            )
        if dest.exists():
            on_disk = self.load_event_file(dest)
            if on_disk["content_sha256"] == event["content_sha256"]:
                self._index_event(event, accepted=False)
                return on_disk
            raise VaultIntegrityError(f"hash collision with different payload: {dest}")
        self._write_json(dest, event, crash_before_rename=crash_before_rename)
        if crash_after_event_before_index:
            raise SimulatedCrash("crash after event file before index")
        self._index_event(event, accepted=False)
        return event

    def _index_event(self, event: dict[str, Any], *, accepted: bool) -> None:
        conn = connect(self.root)
        try:
            found = lookup_natural_key(conn, natural_key(event))
            if found:
                if found["content_sha256"] == event["content_sha256"]:
                    return
                raise DuplicateNaturalKeyError(
                    "index natural key conflict; event files remain authoritative"
                )
            already = conn.execute(
                "SELECT 1 FROM events WHERE content_sha256=?",
                (event["content_sha256"],),
            ).fetchone()
            if already:
                return
            insert_event_ref(conn, event, self.event_relpath(event), accepted=accepted)
            conn.commit()
        finally:
            conn.close()

    def session_dir(self, session_id: str, session_date: str) -> Path:
        return self.root / "sessions" / session_date / session_id

    def commit_path(self, session_id: str, session_date: str) -> Path:
        return self.session_dir(session_id, session_date) / COMMIT_FILENAME

    def load_commit(self, path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))

    def iter_commits(self) -> list[dict[str, Any]]:
        root = self.root / "sessions"
        if not root.is_dir():
            return []
        out: list[dict[str, Any]] = []
        for path in sorted(root.rglob(COMMIT_FILENAME)):
            if is_partial_name(path.name):
                continue
            out.append(self.load_commit(path))
        return out

    def session_status(self, session_id: str, session_date: str) -> str:
        if self.commit_path(session_id, session_date).is_file():
            return SESSION_ACCEPTED
        return SESSION_UNCOMMITTED

    def accepted_hashes(self) -> set[str]:
        hashes: set[str] = set()
        for commit in self.iter_commits():
            hashes.update(commit.get("event_hashes") or [])
        return hashes

    def is_accepted(self, event: dict[str, Any]) -> bool:
        return event["content_sha256"] in self.accepted_hashes()

    def write_commit(
        self,
        payload: dict[str, Any],
        *,
        crash_before_commit: bool = False,
    ) -> dict[str, Any]:
        required = (
            "session_id",
            "event_hashes",
            "source_snapshot_hashes",
            "spec_hashes",
            "code_hash",
            "git_head",
            "committed_at",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise VaultIntegrityError(f"COMMIT missing {missing}")
        session_date = payload["session_date"]
        dest = self.commit_path(payload["session_id"], session_date)
        if crash_before_commit:
            raise SimulatedCrash("crash before COMMIT")
        if dest.exists():
            existing = self.load_commit(dest)
            if existing == payload:
                return existing
            raise VaultIntegrityError("COMMIT.json already exists with different payload")
        dest.parent.mkdir(parents=True, exist_ok=True)
        self._write_json(dest, payload)
        self.rebuild_index_from_events()
        return payload

    def rebuild_index_from_events(self) -> dict[str, Any]:
        """Rebuild SQLite from immutable event files. Files always win."""
        events = [self.load_event_file(path) for path in self.iter_event_files()]
        accepted = self.accepted_hashes()
        commits = {row["session_id"]: row for row in self.iter_commits()}
        conn = connect(self.root)
        try:
            wipe(conn)
            for event in events:
                insert_event_ref(
                    conn,
                    event,
                    self.event_relpath(event),
                    accepted=event["content_sha256"] in accepted,
                )
            seen_sessions = {event.get("session_id") for event in events if event.get("session_id")}
            for session_id in sorted(seen_sessions):
                commit = commits.get(session_id)
                status = SESSION_ACCEPTED if commit else SESSION_UNCOMMITTED
                rel = None
                commit_rel = None
                if commit:
                    session_date = commit["session_date"]
                    rel = f"sessions/{session_date}/{session_id}"
                    commit_rel = f"{rel}/{COMMIT_FILENAME}"
                conn.execute(
                    """
                    INSERT INTO sessions(session_id, relpath, status, committed_at, commit_relpath)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        rel,
                        status,
                        None if commit is None else commit.get("committed_at"),
                        commit_rel,
                    ),
                )
            conn.commit()
        finally:
            conn.close()
        return {
            "source_of_truth": SOURCE_OF_TRUTH,
            "index_role": INDEX_ROLE,
            "n_events": len(events),
            "n_accepted": sum(1 for event in events if event["content_sha256"] in accepted),
            "n_commits": len(commits),
        }

    def reconcile_index(self) -> dict[str, Any]:
        """If DB disagrees with files, files win and DB is rebuilt."""
        file_hashes = {self.load_event_file(path)["content_sha256"] for path in self.iter_event_files()}
        if not self.index_path().is_file():
            rebuilt = self.rebuild_index_from_events()
            rebuilt["action"] = "REBUILT_MISSING_INDEX"
            return rebuilt
        conn = connect(self.root)
        try:
            db_hashes = {
                row["content_sha256"]
                for row in conn.execute("SELECT content_sha256 FROM events")
            }
        finally:
            conn.close()
        if db_hashes != file_hashes:
            rebuilt = self.rebuild_index_from_events()
            rebuilt["action"] = "REBUILT_FILES_WIN"
            return rebuilt
        return {"action": "OK", "n_events": len(file_hashes), "source_of_truth": SOURCE_OF_TRUTH}

    def record_citation(self, citation: dict[str, Any]) -> Path:
        dest = self.root / "citations" / f"{citation['citation_id']}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        return write_citation(dest, citation, vault_root=self.root, repo=self.repo)

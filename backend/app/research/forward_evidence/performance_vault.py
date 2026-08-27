"""File-only Performance Evidence vault. No SQLite. Never writes into FE."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.research.forward_evidence.atomic import atomic_write_bytes
from app.research.forward_evidence.events import DuplicateNaturalKeyError, natural_key
from app.research.forward_evidence.hashes import canonical_json
from app.research.forward_evidence.paths import is_under, production_vault_root
from app.research.forward_evidence.performance_events import (
    identity_sha256,
    normalize_perf_event,
    require_perf_session_id,
)
from app.research.forward_evidence.performance_paths import (
    assert_perf_root_isolated,
    production_performance_root,
)

COMMIT_NAME = "COMMIT.json"


class ProductionPerformanceWriteBlockedError(RuntimeError):
    """This phase must not write production PERF or FE vaults."""


class PerfCommitConflictError(RuntimeError):
    """Existing PERF COMMIT has a different payload."""


def _dump(payload: dict[str, Any]) -> bytes:
    return (canonical_json(payload) + "\n").encode("utf-8")


class PerformanceEvidenceVault:
    def __init__(self, root: Path, *, fe_root: Path | None = None, repo: Path | None = None) -> None:
        self.root = assert_perf_root_isolated(Path(root), fe_root=fe_root, repo=repo)
        self.fe_root = (fe_root or production_vault_root(repo=repo)).resolve()
        self.repo = repo
        self._assert_not_production()

    def _assert_not_production(self) -> None:
        if self.root == production_performance_root(repo=self.repo).resolve():
            raise ProductionPerformanceWriteBlockedError("write to production performance vault is not authorized")
        if self.root == production_vault_root(repo=self.repo).resolve() or is_under(self.root, production_vault_root(repo=self.repo)):
            raise ProductionPerformanceWriteBlockedError("PERF writes must not target the Forward Evidence vault")

    def event_path(self, event: dict[str, Any]) -> Path:
        stamp = str(event.get("signal_date") or event["created_at"])[:10]
        year, month = stamp.split("-")[0], stamp.split("-")[1]
        return self.root / "events" / year / month / f"{event['content_sha256']}.json"

    def commit_path(self, observation_session: str, session_id: str) -> Path:
        require_perf_session_id(session_id, observation_session)
        return self.root / "sessions" / observation_session / session_id / COMMIT_NAME

    def iter_event_files(self) -> list[Path]:
        events_dir = self.root / "events"
        if not events_dir.is_dir():
            return []
        return sorted(path for path in events_dir.rglob("*.json") if path.is_file())

    def load_event_file(self, path: Path) -> dict[str, Any]:
        event = json.loads(path.read_text(encoding="utf-8"))
        return normalize_perf_event(event)

    def find_by_natural_key(self, key: tuple[str, str, str, str, str]) -> dict[str, Any] | None:
        for path in self.iter_event_files():
            event = self.load_event_file(path)
            if natural_key(event) == key:
                return event
        return None

    def append_event(self, payload: dict[str, Any]) -> dict[str, Any]:
        event = normalize_perf_event(payload)
        existing = self.find_by_natural_key(natural_key(event))
        if existing is not None:
            if identity_sha256(existing) == identity_sha256(event):
                return existing
            raise DuplicateNaturalKeyError(
                "same natural key with different payload; revision path required"
            )
        dest = self.event_path(event)
        if dest.exists():
            on_disk = self.load_event_file(dest)
            if on_disk["content_sha256"] == event["content_sha256"]:
                return on_disk
            raise DuplicateNaturalKeyError("hash collision with different payload")
        atomic_write_bytes(dest, _dump(event))
        return event

    def write_commit(self, payload: dict[str, Any]) -> dict[str, Any]:
        session_id = str(payload["perf_session_id"])
        observation_session = str(payload["observation_session"])
        dest = self.commit_path(observation_session, session_id)
        if dest.exists():
            existing = json.loads(dest.read_text(encoding="utf-8"))
            if _commit_equivalent(existing, payload):
                return existing
            raise PerfCommitConflictError("PERF COMMIT.json already exists with different payload")
        atomic_write_bytes(dest, _dump(payload))
        return payload

    def load_commit(self, observation_session: str, session_id: str | None = None) -> dict[str, Any] | None:
        sid = session_id or f"PERF-{observation_session}"
        path = self.commit_path(observation_session, sid)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def iter_commits(self) -> list[dict[str, Any]]:
        root = self.root / "sessions"
        if not root.is_dir():
            return []
        out: list[dict[str, Any]] = []
        for path in sorted(root.rglob(COMMIT_NAME)):
            out.append(json.loads(path.read_text(encoding="utf-8")))
        return out


def _commit_equivalent(existing: dict[str, Any], incoming: dict[str, Any]) -> bool:
    keys = (
        "schema",
        "perf_session_id",
        "observation_session",
        "performance_event_hashes",
        "event_hashes",
        "source_fe_session_ids",
        "source_signal_event_ids",
        "source_entry_event_ids",
        "source_snapshot_hashes",
        "spec_id",
        "spec_hash",
        "expected_observation_keys",
        "skipped",
        "code_hash",
    )
    return all(existing.get(key) == incoming.get(key) for key in keys)

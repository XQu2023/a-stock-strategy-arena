"""Read-only Forward Evidence access. Never opens index.sqlite."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.research.forward_evidence.events import content_sha256_of

COMMIT_NAME = "COMMIT.json"


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected object: {path.name}")
    return payload


def iter_event_paths(vault_root: Path) -> list[Path]:
    events_dir = Path(vault_root) / "events"
    if not events_dir.is_dir():
        return []
    return sorted(path for path in events_dir.rglob("*.json") if path.is_file())


def iter_commit_paths(vault_root: Path) -> list[Path]:
    sessions_dir = Path(vault_root) / "sessions"
    if not sessions_dir.is_dir():
        return []
    return sorted(path for path in sessions_dir.rglob(COMMIT_NAME) if path.is_file())


def load_event_file(path: Path) -> dict[str, Any]:
    event = load_json(path)
    digest = content_sha256_of(event)
    stored = str(event.get("content_sha256") or "")
    stem = path.stem
    event_id = str(event.get("event_id") or "")
    if stored != digest or stem != digest or event_id not in {"", digest}:
        raise EventFileMismatch(path, stored=stored, digest=digest, stem=stem, event_id=event_id)
    return event


class EventFileMismatch(ValueError):
    def __init__(self, path: Path, **details: str) -> None:
        self.path = path
        self.details = details
        super().__init__(f"event file mismatch: {path.name}")


def load_all_events(vault_root: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    mismatches: list[EventFileMismatch] = []
    for path in iter_event_paths(vault_root):
        try:
            event = load_event_file(path)
        except EventFileMismatch as exc:
            mismatches.append(exc)
            continue
        out[event["content_sha256"]] = event
    if mismatches:
        raise EventFileMismatch(mismatches[0].path, **mismatches[0].details)
    return out


def load_commits(vault_root: Path) -> list[dict[str, Any]]:
    commits: list[dict[str, Any]] = []
    for path in iter_commit_paths(vault_root):
        payload = load_json(path)
        payload["_commit_path"] = str(path.as_posix())
        commits.append(payload)
    commits.sort(key=lambda row: str(row.get("session_date") or ""))
    return commits


def load_daily_report(vault_root: Path, session_date: str) -> dict[str, Any] | None:
    reports_dir = Path(vault_root) / "daily_reports"
    if not reports_dir.is_dir():
        return None
    preferred = reports_dir / f"{session_date}_manual_live.json"
    if preferred.is_file():
        return load_json(preferred)
    matches = sorted(reports_dir.glob(f"{session_date}*.json"))
    if not matches:
        return None
    if len(matches) > 1:
        bodies = [load_json(path) for path in matches]
        statuses = {(row.get("completeness"), row.get("run_status")) for row in bodies}
        if len(statuses) > 1:
            raise ReportConflict(session_date)
        return bodies[0]
    return load_json(matches[0])


class ReportConflict(ValueError):
    def __init__(self, session_date: str) -> None:
        super().__init__(f"conflicting daily reports for {session_date}")

"""Read-only PERF acceptance. COMMIT membership only. No event.status. No SQLite."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.research.forward_evidence.performance import peak_from_observations
from app.research.forward_evidence.performance_events import normalize_perf_event
from app.research.forward_evidence.performance_vault import COMMIT_NAME


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected object: {path}")
    return payload


def iter_perf_commits(perf_root: Path) -> list[dict[str, Any]]:
    root = Path(perf_root) / "sessions"
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(root.rglob(COMMIT_NAME)):
        out.append(_load_json(path))
    return out


def iter_perf_events(perf_root: Path) -> dict[str, dict[str, Any]]:
    events_dir = Path(perf_root) / "events"
    if not events_dir.is_dir():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(events_dir.rglob("*.json")):
        event = normalize_perf_event(_load_json(path))
        out[event["content_sha256"]] = event
    return out


def is_performance_accepted(event_id: str, *, perf_root: Path) -> bool:
    digest = str(event_id)
    for commit in iter_perf_commits(perf_root):
        hashes = [str(item) for item in commit.get("performance_event_hashes") or []]
        if digest in hashes:
            return True
    return False


def accepted_performance_events(
    perf_root: Path,
    *,
    through_observation_session: str | None = None,
) -> list[dict[str, Any]]:
    events = iter_perf_events(perf_root)
    accepted: dict[str, dict[str, Any]] = {}
    for commit in iter_perf_commits(perf_root):
        session = str(commit.get("observation_session") or "")
        if through_observation_session and session > through_observation_session:
            continue
        for digest in commit.get("performance_event_hashes") or []:
            event = events.get(str(digest))
            if event is None:
                continue
            if event.get("event_type") != "PERFORMANCE_OBSERVED":
                continue
            accepted[str(digest)] = event
    rows = list(accepted.values())
    rows.sort(key=lambda event: (str(event.get("values", {}).get("observation_session") or ""), event.get("symbol") or ""))
    return rows


def accepted_peak(perf_root: Path, *, symbol: str, through_observation_session: str | None = None) -> dict[str, Any] | None:
    rows = [
        event
        for event in accepted_performance_events(perf_root, through_observation_session=through_observation_session)
        if event.get("symbol") == symbol
    ]
    return peak_from_observations(rows)

"""Per-Shanghai-date attempt markers. AUTO_RETRY=NO."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.research.duji_auto_daily_v1.constants import (
    AUTO_RETRY,
    CLOSED_STATUSES,
    KIND_CLOSED,
    KIND_FAILED,
    KIND_SUCCESS,
    MARKERS_REL,
    STATE_REL,
    SUCCESS_STATUSES,
)
from app.research.duji_daily_pipeline.receipt import strip_secrets


def state_dir(repo: Path) -> Path:
    return repo / STATE_REL


def markers_dir(repo: Path) -> Path:
    return repo / MARKERS_REL


def marker_path(repo: Path, shanghai_date: str) -> Path:
    return markers_dir(repo) / f"{shanghai_date}.json"


def load_marker(repo: Path, shanghai_date: str) -> dict[str, Any] | None:
    path = marker_path(repo, shanghai_date)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def latest_marker(repo: Path) -> dict[str, Any] | None:
    root = markers_dir(repo)
    if not root.is_dir():
        return None
    files = sorted(root.glob("????-??-??.json"))
    if not files:
        return None
    return load_marker(repo, files[-1].stem)


def classify_status(final_status: str) -> str:
    status = str(final_status or "").strip()
    if status in SUCCESS_STATUSES:
        return KIND_SUCCESS
    if status in CLOSED_STATUSES:
        return KIND_CLOSED
    return KIND_FAILED


def write_marker(
    repo: Path,
    *,
    shanghai_date: str,
    final_status: str,
    exit_code: int,
    deployment_id: str | None = None,
    invoked: bool,
    now: datetime | None = None,
) -> dict[str, Any]:
    kind = classify_status(final_status)
    payload = strip_secrets(
        {
            "schema": "duji_auto_daily_marker.v1",
            "shanghai_date": shanghai_date,
            "kind": kind,
            "final_status": final_status,
            "exit_code": int(exit_code),
            "deployment_id": deployment_id,
            "invoked": bool(invoked),
            "auto_retry": AUTO_RETRY,
            "attempted_at": (now or datetime.now(timezone.utc)).replace(microsecond=0).isoformat(),
        }
    )
    dest = marker_path(repo, shanghai_date)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload

"""Explicit human recovery of a FAILED auto marker. Never used by launchd."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.research.duji_auto_daily_v1.constants import AUTO_RETRY, KIND_FAILED
from app.research.duji_auto_daily_v1.markers import classify_status, load_marker, markers_dir
from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.duji_daily_pipeline.receipt import strip_secrets

RECOVERY_SCHEMA = "duji_auto_daily_recovery.v1"
AUTHORIZED_BY = "duji-daily --resume-auto-failure"


def recovery_path(repo: Path, shanghai_date: str) -> Path:
    return markers_dir(repo) / f"{shanghai_date}.recovery.json"


def load_recovery(repo: Path, shanghai_date: str) -> dict[str, Any] | None:
    path = recovery_path(repo, shanghai_date)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def authorize_resume_auto_failure(repo: Path, shanghai_date: str) -> dict[str, Any]:
    marker = load_marker(repo, shanghai_date)
    if marker is None:
        raise PipelineStop("RESUME_AUTO_FAILURE_MISSING", f"no auto marker for {shanghai_date}")
    if str(marker.get("kind") or "") != KIND_FAILED:
        raise PipelineStop(
            "RESUME_AUTO_FAILURE_NOT_FAILED",
            f"marker {shanghai_date} kind={marker.get('kind')} is not FAILED",
        )
    if AUTO_RETRY:
        raise PipelineStop("RESUME_AUTO_FAILURE_CONTRACT", "AUTO_RETRY must remain NO")
    return marker


def write_recovery_marker(
    repo: Path,
    *,
    shanghai_date: str,
    original: dict[str, Any],
    final_status: str,
    exit_code: int,
    deployment_id: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    original_path = markers_dir(repo) / f"{shanghai_date}.json"
    payload = strip_secrets(
        {
            "schema": RECOVERY_SCHEMA,
            "shanghai_date": shanghai_date,
            "authorized_by": AUTHORIZED_BY,
            "auto_retry": AUTO_RETRY,
            "original_marker_path": str(original_path),
            "original_kind": original.get("kind"),
            "original_final_status": original.get("final_status"),
            "original_attempted_at": original.get("attempted_at"),
            "original_preserved": original_path.is_file(),
            "kind": classify_status(final_status),
            "final_status": final_status,
            "exit_code": int(exit_code),
            "deployment_id": deployment_id,
            "recovered_at": (now or datetime.now(timezone.utc)).replace(microsecond=0).isoformat(),
        }
    )
    dest = recovery_path(repo, shanghai_date)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload

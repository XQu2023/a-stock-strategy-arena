"""Exclusive local lock. Never kills another process."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.duji_daily_pipeline.receipt import audit_root, utc_now
from app.research.forward_evidence.atomic import atomic_write_bytes


def lock_path(repo: Path) -> Path:
    return audit_root(repo) / "pipeline.lock"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def read_lock(repo: Path) -> dict[str, Any] | None:
    path = lock_path(repo)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"pid": None, "unreadable": True}
    return payload if isinstance(payload, dict) else {"pid": None, "unreadable": True}


def acquire_lock(repo: Path, *, run_id: str) -> dict[str, Any]:
    path = lock_path(repo)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = read_lock(repo)
    if existing:
        raw_pid = existing.get("pid")
        try:
            pid = int(raw_pid) if raw_pid is not None else 0
        except (TypeError, ValueError):
            pid = 0
        if _pid_alive(pid):
            raise PipelineStop(
                "PIPELINE_LOCKED",
                f"daily pipeline already running pid={pid}",
                pid=pid,
            )
        raise PipelineStop(
            "STALE_LOCK",
            f"stale lock classified pid={pid}; not stolen",
            pid=pid,
            lock_path=str(path),
        )
    payload = {
        "pid": os.getpid(),
        "run_id": run_id,
        "acquired_at": utc_now(),
        "host": os.uname().nodename if hasattr(os, "uname") else "",
    }
    atomic_write_bytes(path, (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return payload


def release_lock(repo: Path, *, run_id: str) -> None:
    path = lock_path(repo)
    existing = read_lock(repo)
    if not existing:
        return
    if str(existing.get("run_id") or "") != run_id:
        return
    if int(existing.get("pid") or 0) != os.getpid():
        return
    try:
        path.unlink()
    except OSError:
        return

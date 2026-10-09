"""Shared mkdir execution lock for auto and manual duji-daily."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.research.duji_auto_daily_v1.constants import LOCK_REL, STALE_LOCK_SECONDS
from app.research.duji_daily_pipeline.receipt import strip_secrets


@dataclass
class LockHandle:
    path: Path
    owned: bool
    recovered: bool
    blocked: bool
    reason: str
    pid: int | None = None


def lock_path(repo: Path) -> Path:
    return repo / LOCK_REL


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def inspect_lock(repo: Path, *, now: datetime | None = None) -> dict[str, Any]:
    path = lock_path(repo)
    if not path.exists():
        return {"exists": False, "held_live": False, "stale": False}
    meta = _read_meta(path)
    pid = int(meta.get("pid") or 0)
    started = str(meta.get("started_at") or "")
    age = _age_seconds(started, now=now)
    live = _pid_alive(pid)
    stale = (not live) or age >= STALE_LOCK_SECONDS
    return {
        "exists": True,
        "held_live": live and not stale,
        "stale": stale,
        "pid": pid or None,
        "started_at": started,
        "age_seconds": age,
        "holder": meta.get("holder"),
    }


def recover_stale_lock(repo: Path, *, now: datetime | None = None) -> bool:
    info = inspect_lock(repo, now=now)
    if not info.get("exists") or not info.get("stale"):
        return False
    _remove_lock(lock_path(repo))
    return True


def acquire_execution_lock(
    repo: Path,
    *,
    holder: str = "manual",
    now: datetime | None = None,
) -> LockHandle:
    path = lock_path(repo)
    path.parent.mkdir(parents=True, exist_ok=True)
    recovered = recover_stale_lock(repo, now=now)
    try:
        os.mkdir(path)
    except FileExistsError:
        info = inspect_lock(repo, now=now)
        if info.get("stale"):
            recover_stale_lock(repo, now=now)
            try:
                os.mkdir(path)
            except FileExistsError:
                return LockHandle(path=path, owned=False, recovered=True, blocked=True, reason="RUNNING_LOCK")
        else:
            return LockHandle(
                path=path,
                owned=False,
                recovered=recovered,
                blocked=True,
                reason="RUNNING_LOCK",
                pid=info.get("pid"),
            )
    stamp = (now or datetime.now(timezone.utc)).replace(microsecond=0).isoformat()
    (path / "meta.json").write_text(
        json.dumps(
            strip_secrets({"pid": os.getpid(), "started_at": stamp, "holder": holder}),
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return LockHandle(path=path, owned=True, recovered=recovered, blocked=False, reason="ACQUIRED", pid=os.getpid())


def release_execution_lock(handle: LockHandle | None) -> None:
    if handle is None or not handle.owned:
        return
    _remove_lock(handle.path)


def _read_meta(path: Path) -> dict[str, Any]:
    meta = path / "meta.json"
    if not meta.is_file():
        return {}
    try:
        payload = json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _age_seconds(started_at: str, *, now: datetime | None = None) -> float:
    if not started_at:
        return STALE_LOCK_SECONDS
    try:
        started = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
    except ValueError:
        return STALE_LOCK_SECONDS
    current = now or datetime.now(timezone.utc)
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    return max(0.0, (current - started).total_seconds())


def _remove_lock(path: Path) -> None:
    if not path.exists():
        return
    for child in path.iterdir():
        if child.is_file():
            child.unlink()
    path.rmdir()

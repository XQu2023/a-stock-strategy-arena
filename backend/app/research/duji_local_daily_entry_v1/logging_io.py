"""Local per-run logs. Never records secrets."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from app.research.duji_daily_pipeline.receipt import strip_secrets
from app.research.duji_local_daily_entry_v1.constants import LOG_REL


def default_log_dir(repo: Path) -> Path:
    return repo / LOG_REL


def new_log_path(log_dir: Path, *, run_id: str, now: datetime | None = None) -> Path:
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f"{stamp}_{run_id}.log"


def write_log_line(handle: TextIO, payload: dict[str, Any]) -> None:
    handle.write(json.dumps(strip_secrets(payload), ensure_ascii=False) + "\n")
    handle.flush()


def read_log_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.is_file() else ""

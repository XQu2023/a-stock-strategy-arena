"""Auto-daily logs. Separate from duji_daily. No secrets."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from app.research.duji_auto_daily_v1.constants import LOG_REL
from app.research.duji_daily_pipeline.receipt import strip_secrets


def default_log_dir(repo: Path) -> Path:
    return repo / LOG_REL


def new_log_path(log_dir: Path, *, run_id: str, now: datetime | None = None) -> Path:
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f"{stamp}_{run_id}.log"


def write_log_line(handle: TextIO, payload: dict[str, Any]) -> None:
    handle.write(json.dumps(strip_secrets(payload), ensure_ascii=False) + "\n")
    handle.flush()

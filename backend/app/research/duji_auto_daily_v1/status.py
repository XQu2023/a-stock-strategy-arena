"""Read-only auto-daily status. Does not touch Production."""

from __future__ import annotations

import subprocess
from pathlib import Path

from app.research.duji_auto_daily_v1.constants import AUTO_RETRY, LAUNCHD_LABEL
from app.research.duji_auto_daily_v1.decide import target_label
from app.research.duji_auto_daily_v1.markers import latest_marker


def launchd_loaded(uid: int | None = None) -> bool:
    user = uid if uid is not None else _uid()
    proc = subprocess.run(
        ["launchctl", "print", f"gui/{user}/{LAUNCHD_LABEL}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0


def launchd_state(uid: int | None = None) -> str:
    user = uid if uid is not None else _uid()
    proc = subprocess.run(
        ["launchctl", "print", f"gui/{user}/{LAUNCHD_LABEL}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return "NOT_LOADED"
    text = proc.stdout or ""
    if "state = running" in text:
        return "RUNNING"
    if "state = idle" in text or "not running" in text.lower() or "state =" in text:
        for line in text.splitlines():
            if "state =" in line:
                return line.split("=", 1)[1].strip().strip(";")
        return "LOADED"
    return "LOADED"


def format_status(repo: Path, *, uid: int | None = None) -> str:
    loaded = launchd_loaded(uid)
    marker = latest_marker(repo)
    last_date = (marker or {}).get("shanghai_date") or "—"
    last_status = (marker or {}).get("final_status") or "—"
    last_deploy = (marker or {}).get("deployment_id") or "—"
    next_action = "WAITING"
    if marker and str(marker.get("kind") or "") == "FAILED":
        next_action = "MANUAL_REVIEW"
    return "\n".join(
        [
            "DUJI AUTO DAILY",
            f"Scheduler          {'LOADED' if loaded else 'NOT_LOADED'}",
            f"Target Time        {target_label()}",
            f"Last Attempt       {last_date}",
            f"Last Status        {last_status}",
            f"Last Deployment    {last_deploy}",
            f"Auto Retry         {'NO' if AUTO_RETRY is False else 'YES'}",
            f"Next Action        {next_action}",
        ]
    )


def _uid() -> int:
    import os

    return int(os.getuid())

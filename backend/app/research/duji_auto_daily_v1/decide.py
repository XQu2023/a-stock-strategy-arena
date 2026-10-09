"""WHEN-to-invoke. Does not implement daily research semantics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from app.research.duji_auto_daily_v1.clock import ClockSnapshot, snapshot
from app.research.duji_auto_daily_v1.constants import AUTO_RETRY, SHANGHAI_TZ, TARGET_HOUR, TARGET_MINUTE
from app.research.duji_auto_daily_v1.execution_lock import inspect_lock, recover_stale_lock
from app.research.duji_auto_daily_v1.markers import load_marker


@dataclass(frozen=True)
class Decision:
    invoke: bool
    reason: str
    shanghai_date: str
    recovered_stale_lock: bool
    clocks: ClockSnapshot
    marker_kind: str | None


def decide(
    repo: Path,
    *,
    now: datetime | None = None,
    recover_stale: bool = True,
) -> Decision:
    clocks = snapshot(now)
    marker = load_marker(repo, clocks.shanghai_date)
    if not clocks.window_reached:
        return Decision(
            invoke=False,
            reason="BEFORE_TARGET_WINDOW",
            shanghai_date=clocks.shanghai_date,
            recovered_stale_lock=False,
            clocks=clocks,
            marker_kind=None if marker is None else str(marker.get("kind") or ""),
        )
    if marker is not None:
        kind = str(marker.get("kind") or "")
        return Decision(
            invoke=False,
            reason="ALREADY_ATTEMPTED" if AUTO_RETRY is False else "ALREADY_ATTEMPTED",
            shanghai_date=clocks.shanghai_date,
            recovered_stale_lock=False,
            clocks=clocks,
            marker_kind=kind,
        )
    recovered = False
    info = inspect_lock(repo, now=now)
    if info.get("stale") and recover_stale:
        recovered = recover_stale_lock(repo, now=now)
        info = inspect_lock(repo, now=now)
    if info.get("held_live"):
        return Decision(
            invoke=False,
            reason="RUNNING_LOCK",
            shanghai_date=clocks.shanghai_date,
            recovered_stale_lock=recovered,
            clocks=clocks,
            marker_kind=None,
        )
    return Decision(
        invoke=True,
        reason="TARGET_WINDOW_REACHED",
        shanghai_date=clocks.shanghai_date,
        recovered_stale_lock=recovered,
        clocks=clocks,
        marker_kind=None,
    )


def target_label() -> str:
    return f"{TARGET_HOUR:02d}:{TARGET_MINUTE:02d} {SHANGHAI_TZ}"

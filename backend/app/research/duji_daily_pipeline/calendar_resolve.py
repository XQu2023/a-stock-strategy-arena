"""Official calendar target resolution. No weekday guessing."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from app.research.arena.s9_forward_oos_cache_update import latest_completed_session_as_of
from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.manual_live_session import (
    SessionDateError,
    load_official_trade_calendar,
    require_official_session_date,
    resolve_session_date,
)


def load_calendar(repo: Path) -> TradingCalendar:
    calendar = load_official_trade_calendar(repo)
    if calendar is None or not calendar.trading_days:
        raise PipelineStop("CALENDAR_NOT_AUTHORITATIVE", "official trade calendar is unavailable")
    return calendar


def completed_bound(*, now: Any = None) -> date:
    return latest_completed_session_as_of(now=now)


def resolve_target_session(
    repo: Path,
    *,
    explicit: str | None = None,
    calendar: TradingCalendar | None = None,
    completed_as_of: date | None = None,
    now: Any = None,
) -> dict[str, Any]:
    cal = calendar if calendar is not None else load_calendar(repo)
    bound = completed_as_of if completed_as_of is not None else completed_bound(now=now)
    if not cal.trading_days:
        raise PipelineStop("CALENDAR_NOT_AUTHORITATIVE", "official trade calendar has no trading sessions")
    known = set(cal.trading_days) | set(getattr(cal, "_open", {}) or {})
    if explicit:
        try:
            target = resolve_session_date(explicit, calendar=cal, completed_as_of=bound, repo=repo)
            require_official_session_date(target, cal, completed_as_of=bound)
        except SessionDateError as exc:
            raise PipelineStop(exc.code, str(exc)) from exc
    else:
        if bound in known and cal.is_trading(bound) is None:
            raise PipelineStop("CALENDAR_NOT_AUTHORITATIVE", f"official calendar is unknown for {bound.isoformat()}")
        try:
            target = resolve_session_date(None, calendar=cal, completed_as_of=bound, repo=repo)
        except SessionDateError as exc:
            raise PipelineStop(exc.code, str(exc)) from exc
    return {
        "target_session": target.isoformat(),
        "latest_completed": bound.isoformat(),
        "calendar_max": cal.trading_days[-1].isoformat(),
        "calendar": cal,
    }


def trading_sessions_through(calendar: TradingCalendar, target: date) -> list[date]:
    return [day for day in calendar.trading_days if day <= target]


def missing_sessions(
    calendar: TradingCalendar,
    *,
    target: date,
    ready_through: date | None,
) -> list[date]:
    start = ready_through
    out: list[date] = []
    for day in trading_sessions_through(calendar, target):
        if start is not None and day <= start:
            continue
        out.append(day)
    return out

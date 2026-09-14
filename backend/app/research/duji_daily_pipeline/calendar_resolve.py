"""Official calendar target resolution. No weekday guessing."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from app.market_time import CN_TZ, cn_now
from app.research.arena.s9_forward_oos_cache_update import latest_completed_session_as_of
from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.manual_live_session import (
    SessionDateError,
    load_official_trade_calendar,
    require_official_session_date,
    resolve_session_date,
)

CalendarExtender = Callable[[], dict[str, Any]]
_TARGET_WALK_DAYS = 31


def load_calendar(repo: Path) -> TradingCalendar:
    calendar = load_official_trade_calendar(repo)
    if calendar is None or not calendar.trading_days:
        raise PipelineStop("CALENDAR_NOT_AUTHORITATIVE", "official trade calendar is unavailable")
    return calendar


def completed_bound(*, now: Any = None) -> date:
    return latest_completed_session_as_of(now=now)


def natural_date(*, now: Any = None) -> date:
    current = now if now is not None else cn_now()
    if isinstance(current, datetime):
        current = current.replace(tzinfo=CN_TZ) if current.tzinfo is None else current.astimezone(CN_TZ)
        return current.date()
    if isinstance(current, date):
        return current
    raise PipelineStop("CALENDAR_NOT_AUTHORITATIVE", f"cannot determine natural date from {now!r}")


def calendar_known_dates(calendar: TradingCalendar) -> set[date]:
    return set(calendar.trading_days) | set(getattr(calendar, "_open", {}) or {}) | set(
        getattr(calendar, "_unknown", {}) or {}
    )


def calendar_known_max(calendar: TradingCalendar) -> date | None:
    known = calendar_known_dates(calendar)
    return max(known) if known else None


def is_calendar_authoritative(
    calendar: TradingCalendar,
    *,
    natural: date,
    bound: date,
) -> bool:
    """True only when the official calendar can classify today and the target session."""
    if calendar is None or not calendar.trading_days:
        return False
    if calendar.is_trading(natural) is None:
        return False
    cursor = bound
    for _ in range(_TARGET_WALK_DAYS):
        flag = calendar.is_trading(cursor)
        if flag is None:
            return False
        if flag is True:
            return True
        cursor = cursor - timedelta(days=1)
    return False


def default_calendar_extend() -> dict[str, Any]:
    from app.research.forward_exit_evidence.calendar_extend import run_extend

    return run_extend()


def ensure_natural_calendar_authoritative(
    repo: Path,
    *,
    now: Any = None,
    extender: CalendarExtender | None = None,
    calendar: TradingCalendar | None = None,
) -> TradingCalendar:
    """Natural-run preflight. Extends canonical trade_cal once if coverage is stale."""
    cal = calendar if calendar is not None else load_calendar(repo)
    natural = natural_date(now=now)
    bound = completed_bound(now=now)
    if is_calendar_authoritative(cal, natural=natural, bound=bound):
        return cal
    run = extender if extender is not None else default_calendar_extend
    try:
        run()
    except PipelineStop:
        raise
    except Exception as exc:
        raise PipelineStop(
            "CALENDAR_NOT_AUTHORITATIVE",
            f"canonical calendar extender failed: {exc}",
        ) from exc
    cal = load_calendar(repo)
    if not is_calendar_authoritative(cal, natural=natural, bound=bound):
        raise PipelineStop(
            "CALENDAR_NOT_AUTHORITATIVE",
            (
                f"canonical trade_cal is not authoritative for natural {natural.isoformat()} "
                f"bound {bound.isoformat()} known_max {calendar_known_max(cal)}"
            ),
        )
    return cal


def resolve_target_session(
    repo: Path,
    *,
    explicit: str | None = None,
    calendar: TradingCalendar | None = None,
    completed_as_of: date | None = None,
    now: Any = None,
    extender: CalendarExtender | None = None,
) -> dict[str, Any]:
    if explicit:
        cal = calendar if calendar is not None else load_calendar(repo)
        bound = completed_as_of if completed_as_of is not None else completed_bound(now=now)
        if not cal.trading_days:
            raise PipelineStop("CALENDAR_NOT_AUTHORITATIVE", "official trade calendar has no trading sessions")
        try:
            target = resolve_session_date(explicit, calendar=cal, completed_as_of=bound, repo=repo)
            require_official_session_date(target, cal, completed_as_of=bound)
        except SessionDateError as exc:
            raise PipelineStop(exc.code, str(exc)) from exc
        return {
            "target_session": target.isoformat(),
            "latest_completed": bound.isoformat(),
            "calendar_max": cal.trading_days[-1].isoformat(),
            "calendar": cal,
        }

    cal = ensure_natural_calendar_authoritative(repo, now=now, extender=extender, calendar=calendar)
    bound = completed_as_of if completed_as_of is not None else completed_bound(now=now)
    natural = natural_date(now=now)
    if not is_calendar_authoritative(cal, natural=natural, bound=bound):
        raise PipelineStop(
            "CALENDAR_NOT_AUTHORITATIVE",
            (
                f"official calendar cannot authoritatively resolve natural {natural.isoformat()} "
                f"or target session as of {bound.isoformat()}"
            ),
        )
    try:
        target = resolve_session_date(None, calendar=cal, completed_as_of=bound, repo=repo)
    except SessionDateError as exc:
        raise PipelineStop(exc.code, str(exc)) from exc
    known_max = calendar_known_max(cal)
    if known_max is None or known_max < natural or cal.is_trading(natural) is None:
        raise PipelineStop(
            "CALENDAR_NOT_AUTHORITATIVE",
            (
                f"refusing unauthoritative natural state display={natural.isoformat()} "
                f"target={target.isoformat()} calendar_max={known_max}"
            ),
        )
    return {
        "target_session": target.isoformat(),
        "latest_completed": bound.isoformat(),
        "calendar_max": cal.trading_days[-1].isoformat(),
        "calendar": cal,
        "natural_date": natural.isoformat(),
        "calendar_known_max": known_max.isoformat(),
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

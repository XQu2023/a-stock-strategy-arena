"""Shanghai calendar gate. CLOSED stops before any market access."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Callable

from app.research.duji_daily_pipeline.calendar_resolve import (
    CalendarExtender,
    default_calendar_extend,
    is_calendar_authoritative,
    load_calendar,
    natural_date,
)
from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.duji_local_daily_entry_v1.constants import STATUS_MARKET_CLOSED
from app.research.forward_evidence.calendar_index import TradingCalendar

CalendarLoader = Callable[[Path], TradingCalendar]


def classify_target_session(
    repo: Path,
    *,
    now: Any = None,
    requested_date: date | None = None,
    calendar: TradingCalendar | None = None,
    extender: CalendarExtender | None = None,
    allow_extend: bool = False,
    loader: CalendarLoader | None = None,
) -> dict[str, Any]:
    """TARGET_SESSION = official trade_cal classification of the requested date.

    Normal daily: requested_date is None, so Shanghai natural_date(now) is used.
    Explicit recovery: requested_date is the immutable --resume-auto-failure date.
    """
    load = loader or load_calendar
    cal = calendar if calendar is not None else load(repo)
    wall = natural_date(now=now)
    natural = requested_date if requested_date is not None else wall
    flag = cal.is_trading(natural)
    if flag is None and allow_extend:
        run = extender if extender is not None else default_calendar_extend
        run()
        cal = load(repo)
        flag = cal.is_trading(natural)
    if flag is None:
        raise PipelineStop(
            "CALENDAR_NOT_AUTHORITATIVE",
            f"official trade_cal cannot classify Shanghai date {natural.isoformat()}",
        )
    if not is_calendar_authoritative(cal, natural=natural, bound=natural) and flag is True:
        pass
    payload = {
        "target_session": natural.isoformat(),
        "natural_date": wall.isoformat(),
        "requested_date": natural.isoformat(),
        "calendar": cal,
        "trade_calendar": "CLOSED" if flag is False else "OPEN",
        "is_open": bool(flag),
    }
    if flag is False:
        payload["final_status"] = STATUS_MARKET_CLOSED
        payload["stop_reason"] = STATUS_MARKET_CLOSED
    return payload

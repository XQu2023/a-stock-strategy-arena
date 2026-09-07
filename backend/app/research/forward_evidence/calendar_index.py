"""A-share trading-session index. Never add calendar days."""
from __future__ import annotations

from datetime import date
from typing import Any

from app.research.forward_evidence.dates import is_open_flag, parse_ymd


class CalendarUnknownError(RuntimeError):
    """Required calendar row is missing or conflicting."""


class TradingCalendar:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        flags: dict[date, set[bool]] = {}
        for row in rows:
            day = parse_ymd(row.get("cal_date") or row.get("trade_date"))
            flag = is_open_flag(row.get("is_open"))
            if day is None or flag is None:
                continue
            flags.setdefault(day, set()).add(flag)
        self._open: dict[date, bool] = {}
        self._unknown: set[date] = set()
        for day, values in flags.items():
            if len(values) != 1:
                self._unknown.add(day)
            else:
                self._open[day] = next(iter(values))
        self.trading_days = tuple(sorted(day for day, opened in self._open.items() if opened))

    def is_trading(self, day: date) -> bool | None:
        if day in self._unknown:
            return None
        if day not in self._open:
            return None
        return self._open[day]

    def offset(self, session: date, n: int) -> date | None:
        if n == 0:
            return session if self.is_trading(session) else None
        if session not in self.trading_days:
            return None
        idx = self.trading_days.index(session) + n
        if idx < 0 or idx >= len(self.trading_days):
            return None
        return self.trading_days[idx]

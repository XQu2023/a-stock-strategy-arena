"""Deterministic trading-session resolver. Never guess from weekday or daily bars."""
from __future__ import annotations

from datetime import date
from typing import Any

from app.research.forward_evidence.constants import (
    SESSION_NON_TRADING,
    SESSION_TRADING,
    SESSION_UNKNOWN_CALENDAR,
    SOURCE_COMPLETE,
)
from app.research.forward_evidence.data_provider import SourceSnapshot
from app.research.forward_evidence.dates import is_open_flag, parse_ymd


def resolve_session(target_date: date, trade_cal: SourceSnapshot) -> dict[str, Any]:
    if trade_cal.status != SOURCE_COMPLETE:
        return {
            "kind": SESSION_UNKNOWN_CALENDAR,
            "is_trading_session": False,
            "reason": trade_cal.reason or "TRADE_CAL_NOT_COMPLETE",
        }
    matches: list[dict[str, Any]] = []
    for row in trade_cal.rows:
        parsed = parse_ymd(row.get("cal_date") or row.get("trade_date"))
        if parsed == target_date:
            matches.append(row)
    if not matches:
        return {
            "kind": SESSION_UNKNOWN_CALENDAR,
            "is_trading_session": False,
            "reason": "CALENDAR_ROW_MISSING",
        }
    if len(matches) > 1:
        flags = {is_open_flag(row.get("is_open")) for row in matches}
        if len(flags) > 1 or None in flags:
            return {
                "kind": SESSION_UNKNOWN_CALENDAR,
                "is_trading_session": False,
                "reason": "CALENDAR_ROW_CONFLICT",
            }
    flag = is_open_flag(matches[0].get("is_open"))
    if flag is None:
        return {
            "kind": SESSION_UNKNOWN_CALENDAR,
            "is_trading_session": False,
            "reason": "CALENDAR_IS_OPEN_UNKNOWN",
        }
    if flag:
        return {"kind": SESSION_TRADING, "is_trading_session": True, "reason": ""}
    return {"kind": SESSION_NON_TRADING, "is_trading_session": False, "reason": "NON_TRADING_DAY"}

"""Frozen D+3 diagnostics. Identification only. Never an exit action."""
from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np

from app.research.autonomous.day2_engine import compute_feature
from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.constants import DIAGNOSTIC_HORIZON, SPEC_D2_03, SPEC_D2_10
from app.research.forward_evidence.market_view import TemporaryScoringView
from app.research.forward_evidence.specs.freeze import load_official_spec


def _path_px(view: TemporaryScoringView, symbol: str, days: list[date], field: str) -> np.ndarray:
    out = np.full(len(days), np.nan)
    for i, day in enumerate(days):
        val = view.adj_px(symbol, day, field)
        if val is not None:
            out[i] = val
    return out


def compute_d3_diagnostics(
    *,
    symbol: str,
    signal_date: date,
    calendar: TradingCalendar,
    view: TemporaryScoringView,
) -> list[dict[str, Any]] | None:
    path_days: list[date] = []
    for n in range(1, DIAGNOSTIC_HORIZON + 1):
        day = calendar.offset(signal_date, n)
        if day is None:
            return None
        path_days.append(day)
    pre_days: list[date] = []
    for n in range(4, -1, -1):
        day = calendar.offset(signal_date, -n)
        if day is not None:
            pre_days.append(day)
    high = _path_px(view, symbol, path_days, "high")[None, :]
    low = _path_px(view, symbol, path_days, "low")[None, :]
    close = _path_px(view, symbol, path_days, "close")[None, :]
    rng = high - low
    pre_ranges = []
    for day in pre_days:
        hi = view.adj_px(symbol, day, "high")
        lo = view.adj_px(symbol, day, "low")
        if hi is not None and lo is not None:
            pre_ranges.append(hi - lo)
    pre = np.array([np.nanmean(pre_ranges) if pre_ranges else np.nan])
    pack = {"rng": rng, "pre_range": pre, "high": high, "close": close}
    out: list[dict[str, Any]] = []
    for spec_id in (SPEC_D2_10, SPEC_D2_03):
        spec = load_official_spec(spec_id)
        value = compute_feature(
            pack,
            {"code": spec["source_code"], "decision_day": int(spec["decision_day"])},
        )[0]
        out.append(
            {
                "spec_id": spec_id,
                "spec_hash": spec["spec_hash"],
                "value": None if not np.isfinite(value) else float(value),
                "expected_direction": spec["expected_direction"],
                "exit_action": False,
            }
        )
    return out

"""Historical Performance V0 formulas. Peak is derived, never written back."""
from __future__ import annotations

import math
from datetime import date
from typing import Any

import numpy as np

from app.research.arena.trading_run import _adj
from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.constants import SPEC_PERF_DAILY
from app.research.forward_evidence.hashes import canonical_json, sha256_canonical
from app.research.forward_evidence.performance_events import require_perf_session_id

PERF_CONTRACT = {
    "spec_id": SPEC_PERF_DAILY,
    "adj_close": "raw_close * observation_day_adj_factor",
    "adj_high": "raw_high * observation_day_adj_factor",
    "return_from_entry_close": "adj_close / frozen_entry_adj_open - 1",
    "return_from_entry_high": "adj_high / frozen_entry_adj_open - 1",
    "baseline": "ENTRY_RECORDED.values.adj_open",
    "entry_session_observation": "trading_days_since_entry = 0",
    "public_wording": "截至 YYYY-MM-DD 收盘",
}
SPEC_PERF_DAILY_HASH = sha256_canonical(PERF_CONTRACT)
PERF_CODE_HASH = "forward-evidence-perf-v0"
OBSERVATION_CLOCK = "15:00:00+08:00"

REQUIRED_VALUE_KEYS = (
    "observation_session",
    "entry_session",
    "signal_event_id",
    "entry_event_id",
    "entry_adj_open",
    "raw_close",
    "adj_close",
    "raw_high",
    "adj_high",
    "return_from_entry_close",
    "return_from_entry_high",
    "trading_days_since_entry",
    "source_snapshot_hash",
)

FORBIDDEN_VALUE_KEYS = frozenset(
    {
        "current_return",
        "today_return",
        "d20",
        "d20_return",
        "mfe20",
        "path_highs",
        "retrospective_label",
        "EARLY",
        "LATE",
        "win_rate",
        "胜率",
        "交易建议",
        "peak_return_from_entry",
        "peak_session",
    }
)

FORBIDDEN_VALUE_SUBSTRINGS = (
    "d+20",
    "d+0",
    "d+1",
    "current_return",
    "today_return",
    "mfe20",
    "今日收益",
)


class PerformanceContractError(ValueError):
    """Observation payload violates the frozen PERFORMANCE contract."""


def observation_time_for(session: date) -> str:
    return f"{session.isoformat()}T{OBSERVATION_CLOCK}"


def adj_price(raw: float, adj_factor: float) -> float | None:
    val = _adj(np.array([raw], dtype=np.float64), np.array([adj_factor], dtype=np.float64))[0]
    if not np.isfinite(val):
        return None
    return float(val)


def return_from_entry(adj_px: float, entry_adj_open: float) -> float | None:
    if not math.isfinite(adj_px) or not math.isfinite(entry_adj_open) or entry_adj_open == 0:
        return None
    return float(adj_px / entry_adj_open - 1.0)


def trading_days_since_entry(
    *,
    entry_session: date,
    observation_session: date,
    calendar: TradingCalendar | None,
) -> int | None:
    if observation_session == entry_session:
        return 0
    if calendar is None:
        return None
    if calendar.is_trading(entry_session) is not True:
        return None
    if calendar.is_trading(observation_session) is not True:
        return None
    try:
        entry_idx = calendar.trading_days.index(entry_session)
        obs_idx = calendar.trading_days.index(observation_session)
    except ValueError:
        return None
    if obs_idx < entry_idx:
        return None
    return int(obs_idx - entry_idx)


def assert_observation_values(values: dict[str, Any]) -> None:
    missing = [key for key in REQUIRED_VALUE_KEYS if key not in values]
    if missing:
        raise PerformanceContractError(f"missing values: {missing}")
    keys = {str(key) for key in values}
    forbidden = keys & FORBIDDEN_VALUE_KEYS
    if forbidden:
        raise PerformanceContractError(f"forbidden values: {sorted(forbidden)}")
    blob = canonical_json(values).lower()
    for token in FORBIDDEN_VALUE_SUBSTRINGS:
        if token.lower() in blob:
            raise PerformanceContractError(f"forbidden token: {token}")
    if int(values["trading_days_since_entry"]) < 0:
        raise PerformanceContractError("trading_days_since_entry must be >= 0")


def observation_values(
    *,
    observation_session: date,
    entry_session: date,
    signal_event_id: str,
    entry_event_id: str,
    entry_adj_open: float,
    raw_close: float,
    raw_high: float,
    adj_factor: float,
    trading_days_since_entry: int,
    source_snapshot_hash: str,
) -> dict[str, Any]:
    adj_close = adj_price(raw_close, adj_factor)
    adj_high = adj_price(raw_high, adj_factor)
    if adj_close is None or adj_high is None:
        raise PerformanceContractError("nonfinite adjusted price")
    close_ret = return_from_entry(adj_close, entry_adj_open)
    high_ret = return_from_entry(adj_high, entry_adj_open)
    if close_ret is None or high_ret is None:
        raise PerformanceContractError("nonfinite return_from_entry")
    values = {
        "observation_session": observation_session.isoformat(),
        "entry_session": entry_session.isoformat(),
        "signal_event_id": str(signal_event_id),
        "entry_event_id": str(entry_event_id),
        "entry_adj_open": float(entry_adj_open),
        "raw_close": float(raw_close),
        "adj_close": adj_close,
        "raw_high": float(raw_high),
        "adj_high": adj_high,
        "return_from_entry_close": close_ret,
        "return_from_entry_high": high_ret,
        "trading_days_since_entry": int(trading_days_since_entry),
        "source_snapshot_hash": str(source_snapshot_hash),
        "adj_factor": float(adj_factor),
    }
    assert_observation_values(values)
    return values


def performance_payload(
    *,
    signal_date: str,
    symbol: str,
    observation_session: date,
    values: dict[str, Any],
    source_snapshot_hash: str,
    session_id: str,
    created_at: str,
    git_head: str = "",
) -> dict[str, Any]:
    assert_observation_values(values)
    stamp = observation_time_for(observation_session)
    if str(created_at) == stamp:
        raise PerformanceContractError("created_at must not equal observation_time")
    require_perf_session_id(session_id, observation_session)
    return {
        "event_type": "PERFORMANCE_OBSERVED",
        "created_at": str(created_at),
        "session_id": session_id,
        "signal_date": str(signal_date),
        "symbol": str(symbol),
        "spec_id": SPEC_PERF_DAILY,
        "spec_hash": SPEC_PERF_DAILY_HASH,
        "source_snapshot_hash": str(source_snapshot_hash),
        "observation_time": stamp,
        "values": dict(values),
        "previous_event_id": None,
        "code_hash": PERF_CODE_HASH,
        "git_head": str(git_head or ""),
        "status": "STAGED",
    }


def peak_from_observations(observations: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Rebuild peak from accepted observations. Ties keep the earliest session."""

    def _values(row: dict[str, Any]) -> dict[str, Any]:
        inner = row.get("values")
        return inner if isinstance(inner, dict) else row

    best_return: float | None = None
    best_session: str | None = None
    ordered = sorted(observations, key=lambda row: str(_values(row)["observation_session"]))
    for row in ordered:
        values = _values(row)
        session = str(values["observation_session"])
        high_ret = float(values["return_from_entry_high"])
        if best_return is None or high_ret > best_return:
            best_return = high_ret
            best_session = session
    if best_return is None or best_session is None:
        return None
    return {
        "peak_return_from_entry": best_return,
        "peak_session": best_session,
    }

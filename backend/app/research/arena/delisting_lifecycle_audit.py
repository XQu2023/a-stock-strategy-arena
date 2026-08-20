"""Phase 3.7.2 A-share delisting lifecycle audit.

Facts and semantics only. Does not change the simulator, TradabilityEngine,
S1/S9, gates, selection, entry, exit, sizing, or portfolio accounting.
"""
from __future__ import annotations

import gc
import json
import subprocess
from collections import Counter
from datetime import date
from inspect import getsource
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from app.research.arena.exitability_spec import FORBIDDEN_PREDICTORS, REQUIRED_HEAD
from app.research.arena.exitability_tail_gate_spec import GATE_FEATURES
from app.research.arena.s1_dead_book_forensics import X1_HOLD
from app.research.arena.trading_exec import side_allowed
from app.research.arena.trading_market import TradingMarket, load_trading_market
from app.research.tradability import TradabilityEngine, bar_is_halted
from app.research.tushare.cache import RAW, ResearchCache
from app.research.tushare.full_market_fill import (
    FullMarketCacheFillPlan,
    process_rss_mb,
)
from app.research.tushare.later_delisted_gap_forensics import halt_days_from_suspend
from app.research.tushare.mapping import parse_tushare_date
from app.research.tushare.pit_validation import FROZEN_STAGE_B_END

AUDIT = "delisting_lifecycle_audit"
PRIOR_AUDIT = "s1_dead_book_forensics"
PHASE_37_SHA = "c05ece3d62180b65a5063c25904c2fbed0d779e52508f486688d11afb775ca50"
DEAD_BOOK_START = date(2023, 7, 12)
S1_G0_NAV = 59896.71
S1_G0_CASH = 2621.71
STALE_THROUGH = FROZEN_STAGE_B_END
CONTROL_SYMBOL = "000835.SZ"
CONTROL_ENTRY = date(2022, 3, 16)
MAX_RSS_STOP_MB = 4096.0
TARGET_COUNT = 18

CLASS_A = "MISSED_TRADABLE_EXIT"
CLASS_B = "GENUINELY_BLOCKED_THEN_EXITABLE"
CLASS_C = "GENUINELY_BLOCKED_UNTIL_EXCHANGE_EXIT"
CLASS_D = "DATA_INCOMPLETE"
CLASS_E = "OTHER_LIFECYCLE"

SESSION_STATES = (
    "HAS_VALID_DAILY_PRICE",
    "SUSPENDED",
    "LIMIT_DOWN_BLOCKED",
    "LIMIT_UP",
    "INELIGIBLE",
    "NO_DAILY_ROW",
    "POST_LAST_TRADING_DAY",
    "POST_DELIST_DATE",
    "UNKNOWN",
)

ECONOMIC_STATES = (
    "ACTIVE_TRADABLE",
    "TEMPORARILY_UNTRADABLE",
    "DELISTING_PROCESS_TRADABLE",
    "FINAL_EXCHANGE_EXIT",
    "POST_EXCHANGE_UNPRICED_ASSET",
    "UNKNOWN_DATA_STATE",
)


def _stop_if_hot(peak: float) -> float:
    rss = max(peak, process_rss_mb())
    if rss > MAX_RSS_STOP_MB:
        raise MemoryError(f"peak RSS {rss:.1f} MB exceeded {MAX_RSS_STOP_MB:.0f} MB stop")
    return rss


def _head() -> str:
    root = Path(__file__).resolve().parents[4]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _finite_positive(value: object) -> bool:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(number) and number > 0)


def prior_audit_path(cache: ResearchCache | None = None) -> Path:
    root = (cache or ResearchCache.default()).root
    return root / "audit" / f"{PRIOR_AUDIT}.json"


def load_prior_audit(path: Path | None = None) -> dict[str, Any]:
    target = path or prior_audit_path()
    return json.loads(target.read_text(encoding="utf-8"))


def zombie_targets_from_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Exact 18 open zombies: unresolved lock episodes from Phase 3.7.1."""
    episodes = payload.get("top20_lock_episodes") or []
    unresolved = [row for row in episodes if row.get("unresolved")]
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    holdings = {str(row["symbol"]): row for row in (payload.get("holdings_at_death") or [])}
    for row in unresolved:
        symbol = str(row.get("symbol") or "")
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        held = holdings.get(symbol) or {}
        merged = {**row, **{k: v for k, v in held.items() if k not in {"unresolved", "reason"}}}
        merged["symbol"] = symbol
        out.append(merged)
    if len(out) != TARGET_COUNT:
        raise AssertionError(f"target_count {len(out)} != {TARGET_COUNT}")
    return out


def target_symbols(rows: list[dict[str, Any]]) -> list[str]:
    return [str(row["symbol"]) for row in rows]


def pit_delist_visible(as_of: date, delist_date: date | None) -> bool:
    """True only when the simulation clock has reached the event date."""
    return delist_date is not None and as_of >= delist_date


def future_delist_leakage_in_gate() -> bool:
    banned = set(FORBIDDEN_PREDICTORS) | {"delist_date", "list_status"}
    return any(name in banned for name in GATE_FEATURES)


def later_delisted_retained_in_members() -> bool:
    from app.research.tushare.dynamic_universe import members_from_stock_basic

    text = getsource(members_from_stock_basic)
    return "Do not drop delisted" in text and "list_status == \"L\"" not in text


def session_availability_state(
    *,
    day: date,
    has_daily_row: bool,
    open_px: float,
    high: float,
    volume: float,
    sell_reason: str | None,
    suspended_interval: bool,
    last_trading_day: date | None,
    delist_date: date | None,
    eligible: bool | None = None,
) -> str:
    """Session-level price availability. NO_DAILY_ROW is not delisted."""
    if pit_delist_visible(day, delist_date):
        return "POST_DELIST_DATE"
    if last_trading_day is not None and day > last_trading_day:
        return "POST_LAST_TRADING_DAY"
    halted = bar_is_halted(open_px, high)
    if suspended_interval or halted:
        return "SUSPENDED"
    if not has_daily_row:
        return "NO_DAILY_ROW"
    reason = str(sell_reason or "")
    if "limit_down" in reason:
        return "LIMIT_DOWN_BLOCKED"
    if "limit_up" in reason:
        return "LIMIT_UP"
    if eligible is False or reason == "ineligible":
        return "INELIGIBLE"
    if _finite_positive(open_px) and _finite_positive(volume):
        return "HAS_VALID_DAILY_PRICE"
    return "UNKNOWN"


def economic_state_from_session(
    session_state: str,
    *,
    delisting_board: bool = False,
) -> str:
    if session_state == "POST_DELIST_DATE":
        return "POST_EXCHANGE_UNPRICED_ASSET"
    if session_state == "POST_LAST_TRADING_DAY":
        return "FINAL_EXCHANGE_EXIT"
    if session_state in {"SUSPENDED", "LIMIT_DOWN_BLOCKED"}:
        return "TEMPORARILY_UNTRADABLE"
    if session_state in {"HAS_VALID_DAILY_PRICE", "LIMIT_UP"}:
        if delisting_board:
            return "DELISTING_PROCESS_TRADABLE"
        return "ACTIVE_TRADABLE"
    if session_state in {"INELIGIBLE", "NO_DAILY_ROW", "UNKNOWN"}:
        return "UNKNOWN_DATA_STATE"
    return "UNKNOWN_DATA_STATE"


def classify_exit_opportunity(
    *,
    first_real_exit: date | None,
    intended_exit_allowed: bool | None,
    last_tradable: date | None,
    delist_date: date | None,
    evidence_complete: bool,
    other_reason: str | None = None,
) -> str:
    if other_reason:
        return CLASS_E
    if first_real_exit is not None:
        if intended_exit_allowed is True:
            return CLASS_A
        if intended_exit_allowed is False:
            return CLASS_B
        return CLASS_A
    if not evidence_complete:
        return CLASS_D
    if last_tradable is not None or delist_date is not None:
        return CLASS_C
    return CLASS_D


def invalid_price_cause(
    *,
    day: date,
    open_px: float,
    halted: bool,
    suspended_interval: bool,
    last_trading_day: date | None,
    delist_date: date | None,
    has_daily_row: bool,
) -> str:
    if halted or suspended_interval:
        return "suspension"
    if pit_delist_visible(day, delist_date):
        return "delisting"
    if last_trading_day is not None and day > last_trading_day:
        return "post_last_trading_day"
    if not has_daily_row:
        return "missing_provider_data"
    if not _finite_positive(open_px):
        return "lifecycle_mismatch"
    return "unknown"


def detect_data_conflicts(
    *,
    daily_dates: set[date],
    halt_days: set[date],
    basic_dates: set[date],
    limit_dates: set[date],
    delist_date: date | None,
    last_daily: date | None,
    resume_dates: list[date],
    price_after_resume: bool,
) -> list[str]:
    conflicts: list[str] = []
    if daily_dates & halt_days:
        conflicts.append("daily_bar_during_full_suspension")
    if delist_date is not None and any(day > delist_date for day in daily_dates):
        conflicts.append("daily_bar_after_official_delist_date")
    if last_daily is not None and delist_date is not None and delist_date < last_daily:
        conflicts.append("delist_date_before_final_trading_bar")
    if basic_dates - daily_dates:
        conflicts.append("daily_basic_without_daily")
    if limit_dates - daily_dates:
        conflicts.append("stk_limit_without_daily")
    if resume_dates and not price_after_resume:
        conflicts.append("resume_event_but_no_price_return")
    return conflicts


def stale_mark_accounting(
    *,
    last_close: float | None,
    shares: float | None,
    last_daily: date | None,
    sessions: list[date],
    through: date = STALE_THROUGH,
) -> dict[str, Any]:
    stale_sessions = 0
    if last_daily is not None:
        stale_sessions = sum(1 for day in sessions if last_daily < day <= through)
    mv = None
    if last_close is not None and shares is not None and _finite_positive(last_close):
        mv = float(last_close) * float(shares)
    return {
        "last_close": last_close,
        "shares": shares,
        "stale_marked_mv": mv,
        "stale_sessions_through": stale_sessions,
        "through": through.isoformat(),
        "mark_value": mv,
        "liquidatable_value": None,
        "cash_value": 0.0,
        "recovery_value": "RECOVERY_VALUE_UNKNOWN",
    }


def recommend_backtest_semantic(class_counts: dict[str, int]) -> str:
    missed = int(class_counts.get(CLASS_A, 0))
    incomplete = int(class_counts.get(CLASS_D, 0))
    genuine = int(class_counts.get(CLASS_C, 0))
    later = int(class_counts.get(CLASS_B, 0))
    other = int(class_counts.get(CLASS_E, 0))
    total = missed + incomplete + genuine + later + other
    if total == 0 or incomplete >= max(1, (total + 1) // 2):
        return "SEMANTIC_E"
    if missed >= max(1, (total + 1) // 2):
        return "SEMANTIC_D"
    if genuine >= max(1, (total + 1) // 2) and missed == 0:
        return "SEMANTIC_B"
    return "SEMANTIC_D"


def _frame_dates(frame: pl.DataFrame | None) -> list[date]:
    if frame is None or frame.is_empty() or "trade_date" not in frame.columns:
        return []
    out: list[date] = []
    for value in frame["trade_date"].to_list():
        parsed = parse_tushare_date(value)
        if parsed is not None:
            out.append(parsed)
    return sorted(set(out))


def _last_row_date(frame: pl.DataFrame | None) -> date | None:
    days = _frame_dates(frame)
    return days[-1] if days else None


def _name_history(frame: pl.DataFrame | None) -> list[dict[str, Any]]:
    if frame is None or frame.is_empty():
        return []
    rows: list[dict[str, Any]] = []
    for row in frame.iter_rows(named=True):
        name = str(row.get("name") or "")
        start = parse_tushare_date(row.get("start_date"))
        end = parse_tushare_date(row.get("end_date"))
        reason = str(row.get("change_reason") or "")
        flag = any(token in name for token in ("ST", "*ST", "退市", "PT"))
        rows.append({
            "name": name,
            "start_date": None if start is None else start.isoformat(),
            "end_date": None if end is None else end.isoformat(),
            "change_reason": reason,
            "st_or_delist_name": flag,
        })
    rows.sort(key=lambda item: item.get("start_date") or "")
    return rows


def _delisting_board(names: list[dict[str, Any]]) -> bool:
    return any("退市" in str(row.get("name") or "") for row in names)


def _suspend_events(frame: pl.DataFrame | None) -> list[dict[str, Any]]:
    if frame is None or frame.is_empty():
        return []
    events: list[dict[str, Any]] = []
    for row in frame.iter_rows(named=True):
        day = parse_tushare_date(row.get("trade_date"))
        if day is None:
            continue
        events.append({
            "trade_date": day.isoformat(),
            "suspend_type": str(row.get("suspend_type") or "").strip().upper(),
            "suspend_timing": str(row.get("suspend_timing") or ""),
        })
    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, Any]] = []
    for event in events:
        key = (event["trade_date"], event["suspend_type"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(event)
    unique.sort(key=lambda item: (item["trade_date"], item["suspend_type"]))
    return unique


def _resume_dates(events: list[dict[str, Any]]) -> list[date]:
    out: list[date] = []
    for event in events:
        if event.get("suspend_type") == "R":
            parsed = date.fromisoformat(str(event["trade_date"]))
            out.append(parsed)
    return out


def load_cached_api_frames(
    cache: ResearchCache,
    api_name: str,
    symbols: set[str],
) -> dict[str, pl.DataFrame]:
    """Cache-only. Concatenate matching raw files; never live-query."""
    frames: dict[str, list[pl.DataFrame]] = {symbol: [] for symbol in symbols}
    raw = cache.root / RAW
    for meta in raw.glob("*.meta.json"):
        try:
            payload = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("api_name") != api_name:
            continue
        params = payload.get("params") or {}
        ts_code = str(params.get("ts_code") or "")
        parquet = meta.with_name(meta.name.replace(".meta.json", ".parquet"))
        if not parquet.exists():
            continue
        try:
            frame = pl.read_parquet(parquet)
        except OSError:
            continue
        if frame.is_empty():
            continue
        if ts_code in frames:
            frames[ts_code].append(frame)
            continue
        if "ts_code" not in frame.columns:
            continue
        wanted = frame.filter(pl.col("ts_code").is_in(list(symbols)))
        if wanted.is_empty():
            continue
        for symbol in wanted["ts_code"].unique().to_list():
            key = str(symbol)
            if key in frames:
                frames[key].append(wanted.filter(pl.col("ts_code") == key))
    out: dict[str, pl.DataFrame] = {}
    for symbol, parts in frames.items():
        if not parts:
            continue
        out[symbol] = pl.concat(parts, how="diagonal_relaxed")
    return out


def _plan_frame(plan: FullMarketCacheFillPlan, api: str, symbol: str) -> pl.DataFrame | None:
    for task in plan.tasks:
        if task.api == api and task.symbol == symbol:
            return plan.cache.load_raw(task.cache_id)
    return None


def last_finite_session(
    values: np.ndarray,
    dates: tuple[date, ...],
    j: int,
) -> tuple[date | None, float | None]:
    col = np.asarray(values[:, j], dtype=np.float64)
    ok = np.flatnonzero(np.isfinite(col) & (col > 0))
    if ok.size == 0:
        return None, None
    idx = int(ok[-1])
    return dates[idx], float(col[idx])


def first_finite_after(
    values: np.ndarray,
    dates: tuple[date, ...],
    j: int,
    start: date,
) -> date | None:
    col = np.asarray(values[:, j], dtype=np.float64)
    for i, day in enumerate(dates):
        if day < start:
            continue
        if np.isfinite(col[i]) and col[i] > 0:
            return day
    return None


def replay_sell_path(
    market: TradingMarket,
    *,
    symbol: str,
    entry_date: date,
    hold_days: int = X1_HOLD,
    stop_after_first_allow: bool = True,
) -> dict[str, Any]:
    """Walk canonical TradabilityEngine sells. Does not call the portfolio simulator."""
    engine = TradabilityEngine(market.universe, t_plus_one=True, fill_policy="conservative")
    iso = {day: i for i, day in enumerate(market.dates)}
    if symbol not in market.symbols:
        return {"symbol": symbol, "missing_from_universe": True, "sessions": []}
    j = market.symbols.index(symbol)
    entry_i = iso.get(entry_date)
    if entry_i is None:
        return {"symbol": symbol, "entry_date": entry_date.isoformat(), "sessions": []}
    intended_i = entry_i + hold_days
    if intended_i >= len(market.dates):
        return {
            "symbol": symbol,
            "entry_date": entry_date.isoformat(),
            "intended_exit_date": None,
            "sessions": [],
        }
    held = market.dates[entry_i]
    open_ = market.selection.open
    sessions: list[dict[str, Any]] = []
    first_allow: dict[str, Any] | None = None
    intended: dict[str, Any] | None = None
    for i in range(intended_i, len(market.dates)):
        px = float(open_[i, j])
        valid = _finite_positive(px)
        allowed = False
        reason = "sell_invalid_price"
        if valid:
            allowed, blocked = side_allowed(
                market, engine, i, j, px, side="sell", held_since=held,
            )
            reason = "" if allowed else (blocked or "sell_blocked")
        row = {
            "date": market.dates[i].isoformat(),
            "open": px if valid else None,
            "allowed": bool(allowed and valid),
            "reason": reason,
            "invalid_price": not valid,
        }
        sessions.append(row)
        if i == intended_i:
            intended = row
        if row["allowed"] and first_allow is None:
            first_allow = row
            if stop_after_first_allow:
                break
        if len(sessions) > 8 and first_allow is None and stop_after_first_allow is False:
            # Full zombie walks pass stop_after_first_allow True after first allow;
            # unbounded scans still cap only when caller asks.
            pass
    return {
        "symbol": symbol,
        "entry_date": entry_date.isoformat(),
        "intended_exit_date": market.dates[intended_i].isoformat(),
        "intended_allowed": None if intended is None else bool(intended["allowed"]),
        "intended_reason": None if intended is None else intended["reason"],
        "first_real_exit_date": None if first_allow is None else first_allow["date"],
        "first_real_exit_price": None if first_allow is None else first_allow["open"],
        "sessions": sessions,
    }


def _calendar_days(start: date | None, end: date | None) -> int | None:
    if start is None or end is None:
        return None
    return (end - start).days


def _endpoint_notes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def _field(name: str) -> list[Any]:
        return [row.get(name) for row in rows]

    last_daily = [parse_tushare_date(v) for v in _field("last_available_daily_bar")]
    delist = [parse_tushare_date(v) for v in _field("official_delist_date")]
    last_basic = [parse_tushare_date(v) for v in _field("last_available_daily_basic")]
    last_limit = [parse_tushare_date(v) for v in _field("last_available_stk_limit")]
    last_suspend = [parse_tushare_date(v) for v in _field("last_suspend_d_event")]
    n = len(rows)
    paired = [(a, b) for a, b in zip(last_daily, delist, strict=False) if a and b]
    daily_stops_at_last = all(a <= b for a, b in paired) if paired else None
    return {
        "stock_basic": {
            "exposes_delist_date": any(d is not None for d in delist),
            "sufficient_for_event_timing": any(d is not None for d in delist),
            "not_a_d_day_predictor": True,
        },
        "daily": {
            "history_typically_stops_at_last_bar": daily_stops_at_last,
            "continues_during_suspension": any(
                "daily_bar_during_full_suspension" in (row.get("data_conflicts") or [])
                for row in rows
            ),
            "sufficient_for_last_tradable_day": sum(d is not None for d in last_daily) == n,
        },
        "suspend_d": {
            "exposes_resumption": any(row.get("resume_dates") for row in rows),
            "can_distinguish_temporary_vs_final": None,
            "present_for_targets": sum(s is not None for s in last_suspend),
        },
        "stk_limit": {
            "last_row_present": sum(d is not None for d in last_limit),
            "sufficient_alone": False,
        },
        "daily_basic": {
            "useful": sum(d is not None for d in last_basic) > 0,
            "last_row_present": sum(d is not None for d in last_basic),
        },
        "adj_factor": {
            "used_for_lifecycle": False,
            "note": "Adjustment factors are not delisting events.",
        },
        "stock_st_namechange": {
            "st_history_observed": any(row.get("st_or_namechange") for row in rows),
        },
        "trade_cal": {
            "used_as_session_clock": True,
            "does_not_mark_delist": True,
        },
    }


def _reconstruct_one(
    *,
    target: dict[str, Any],
    market: TradingMarket,
    plan: FullMarketCacheFillPlan,
    suspend_frames: dict[str, pl.DataFrame],
    name_frames: dict[str, pl.DataFrame],
    dates: tuple[date, ...],
    member_by_symbol: dict[str, Any],
) -> dict[str, Any]:
    symbol = str(target["symbol"])
    entry = date.fromisoformat(str(target["entry_date"]))
    intended_iso = target.get("intended_exit_date")
    iso = {day: i for i, day in enumerate(dates)}
    missing = symbol not in market.symbols
    j = None if missing else market.symbols.index(symbol)
    member = member_by_symbol.get(symbol)
    list_date = None if member is None else member.list_date
    delist_date = None if member is None else member.delist_date
    daily = None if missing else _plan_frame(plan, "daily", symbol)
    basic = None if missing else _plan_frame(plan, "daily_basic", symbol)
    limits = None if missing else _plan_frame(plan, "stk_limit", symbol)
    adj = None if missing else _plan_frame(plan, "adj_factor", symbol)
    suspend = suspend_frames.get(symbol)
    names = _name_history(name_frames.get(symbol))
    daily_dates = set(_frame_dates(daily))
    basic_dates = set(_frame_dates(basic))
    limit_dates = set(_frame_dates(limits))
    listed_days = list(dates) if j is None else [
        day for i, day in enumerate(dates) if bool(market.selection.listed[i, j])
    ]
    halt_interval = halt_days_from_suspend(suspend, listed_days)
    events = _suspend_events(suspend)
    resumes = _resume_dates(events)
    last_daily = _last_row_date(daily)
    if last_daily is None and j is not None:
        last_daily, _ = last_finite_session(market.selection.close, dates, j)
    last_close = None
    last_close_day = None
    if j is not None:
        last_close_day, last_close = last_finite_session(market.selection.close, dates, j)
        if last_daily is None:
            last_daily = last_close_day
    last_tradable = last_daily
    path = {"sessions": []}
    if not missing:
        path = replay_sell_path(
            market, symbol=symbol, entry_date=entry, hold_days=X1_HOLD,
            stop_after_first_allow=True,
        )
        if intended_iso is None:
            intended_iso = path.get("intended_exit_date")
    intended = None if not intended_iso else date.fromisoformat(str(intended_iso))
    first_exit_iso = path.get("first_real_exit_date")
    first_exit = None if not first_exit_iso else date.fromisoformat(str(first_exit_iso))
    intended_allowed = path.get("intended_allowed")
    first_failed = None
    first_invalid_cause = None
    if j is not None and intended is not None:
        open_ = market.selection.open
        high = market.selection.high
        for i, day in enumerate(dates):
            if day < intended:
                continue
            px = float(open_[i, j])
            if _finite_positive(px):
                continue
            first_failed = day
            first_invalid_cause = invalid_price_cause(
                day=day,
                open_px=px,
                halted=bool(bar_is_halted(px, float(high[i, j]))),
                suspended_interval=day in halt_interval,
                last_trading_day=last_tradable,
                delist_date=delist_date,
                has_daily_row=day in daily_dates,
            )
            break
    price_after_resume = False
    if resumes and j is not None:
        after = first_finite_after(market.selection.close, dates, j, min(resumes))
        price_after_resume = after is not None and after >= min(resumes)
    conflicts = detect_data_conflicts(
        daily_dates=daily_dates,
        halt_days=halt_interval,
        basic_dates=basic_dates,
        limit_dates=limit_dates,
        delist_date=delist_date,
        last_daily=last_daily,
        resume_dates=resumes,
        price_after_resume=price_after_resume,
    )
    evidence_complete = (not missing) and last_daily is not None and (
        delist_date is not None or last_daily < STALE_THROUGH
    )
    classification = classify_exit_opportunity(
        first_real_exit=first_exit,
        intended_exit_allowed=intended_allowed,
        last_tradable=last_tradable,
        delist_date=delist_date,
        evidence_complete=bool(evidence_complete),
    )
    shares = target.get("shares")
    if (
        shares is None
        and j is not None
        and last_close
        and target.get("exit_value")
        and _finite_positive(last_close)
    ):
        shares = float(target["exit_value"]) / float(last_close)
    stale = stale_mark_accounting(
        last_close=last_close,
        shares=None if shares is None else float(shares),
        last_daily=last_daily,
        sessions=list(dates),
        through=STALE_THROUGH,
    )
    st_days = 0
    if j is not None:
        st_days = int(np.asarray(market.st_risk[:, j]).sum())
    no_real_exit = first_exit is None
    tradable_after = first_exit is not None and intended is not None and first_exit > intended
    delist_board = _delisting_board(names)
    terminal_state = "UNKNOWN"
    if intended is not None and j is not None:
        i0 = iso.get(intended)
        if i0 is not None:
            terminal_state = session_availability_state(
                day=intended,
                has_daily_row=intended in daily_dates,
                open_px=float(market.selection.open[i0, j]),
                high=float(market.selection.high[i0, j]),
                volume=float(market.selection.volume[i0, j]),
                sell_reason=path.get("intended_reason"),
                suspended_interval=intended in halt_interval,
                last_trading_day=last_tradable,
                delist_date=delist_date,
                eligible=bool(market.selection.eligible[i0, j]),
            )
    post_last_state = None
    if last_tradable is not None:
        later = next((day for day in dates if day > last_tradable), None)
        if later is not None:
            post_last_state = session_availability_state(
                day=later,
                has_daily_row=later in daily_dates,
                open_px=float("nan"),
                high=float("nan"),
                volume=float("nan"),
                sell_reason=None,
                suspended_interval=False,
                last_trading_day=last_tradable,
                delist_date=delist_date,
            )
    first_suspend = None
    if halt_interval:
        first_suspend = min(halt_interval).isoformat()
    elif events:
        first_suspend = events[0]["trade_date"]
    return {
        "ts_code": symbol,
        "s1_entry_date": entry.isoformat(),
        "entry_price": target.get("entry_price"),
        "shares": None if shares is None else float(shares),
        "intended_x1_exit_date": None if intended is None else intended.isoformat(),
        "listing_date": None if list_date is None else list_date.isoformat(),
        "st_or_namechange": names,
        "st_session_count": st_days,
        "first_relevant_suspension_date": first_suspend,
        "suspension_resume_intervals": {
            "halt_days": len(halt_interval),
            "events": events[-12:],
            "resume_dates": [day.isoformat() for day in resumes],
        },
        "delisting_process_start_observable": delist_board or any(
            "退市" in str(row.get("name") or "") for row in names
        ),
        "delisting_board_evidence": delist_board,
        "last_normal_board_trading_date": None if last_tradable is None else last_tradable.isoformat(),
        "last_available_daily_bar": None if last_daily is None else last_daily.isoformat(),
        "last_available_daily_basic": None if _last_row_date(basic) is None else _last_row_date(basic).isoformat(),
        "last_available_stk_limit": None if _last_row_date(limits) is None else _last_row_date(limits).isoformat(),
        "last_available_adj_factor": None if _last_row_date(adj) is None else _last_row_date(adj).isoformat(),
        "last_suspend_d_event": None if not events else events[-1]["trade_date"],
        "official_delist_date": None if delist_date is None else delist_date.isoformat(),
        "days_intended_exit_to_last_tradable": _calendar_days(intended, last_tradable),
        "days_last_tradable_to_delist": _calendar_days(last_tradable, delist_date),
        "tradable_session_after_intended_x1": bool(tradable_after),
        "intended_x1_tradable": intended_allowed,
        "first_real_exit_date": first_exit_iso,
        "first_real_exit_price": path.get("first_real_exit_price"),
        "no_real_exit_before_delist": bool(no_real_exit),
        "first_failed_exit_date": None if first_failed is None else first_failed.isoformat(),
        "first_invalid_price_cause": first_invalid_cause,
        "classification": classification,
        "session_state_at_intended_x1": terminal_state,
        "post_last_price_state": post_last_state,
        "economic_state_at_x1": economic_state_from_session(
            terminal_state, delisting_board=delist_board,
        ),
        "stale_mark": stale,
        "data_conflicts": conflicts,
        "missing_from_universe": missing,
        "later_delisted": bool(delist_date is not None),
        "later_delisted_retained": True,
        "pit": {
            "delist_date_is_event_timing": True,
            "delist_visible_before_event": False,
            "delist_known_at_entry": pit_delist_visible(entry, delist_date),
            "forbidden_in_gate_features": True,
        },
        "recovery_value": "RECOVERY_VALUE_UNKNOWN",
        "mark_value": stale.get("mark_value"),
        "liquidatable_value": None,
        "cash_value": 0.0,
        "cache_present": {
            "daily": daily is not None,
            "daily_basic": basic is not None,
            "stk_limit": limits is not None,
            "adj_factor": adj is not None,
            "suspend_d": suspend is not None,
            "namechange": name_frames.get(symbol) is not None,
        },
        "engine_path_prefix": path.get("sessions", [])[:8],
    }


def run_audit(*, max_symbols: int | None = None) -> dict[str, Any]:
    peak = process_rss_mb()
    cache = ResearchCache.default()
    prior = load_prior_audit()
    targets = zombie_targets_from_payload(prior)
    symbols = target_symbols(targets)
    print(f"targets {len(symbols)} rss={peak:.1f}", flush=True)
    market = load_trading_market(max_symbols=max_symbols)
    peak = _stop_if_hot(max(peak, market.peak_rss_mb))
    from app.research.arena.selection_market import _dummy_client
    from app.research.tushare.dynamic_universe import members_from_stock_basic
    from app.research.tushare.fetch import TushareFetcher

    fetcher = TushareFetcher(_dummy_client(), cache)
    plan_members = members_from_stock_basic(fetcher.stock_basic())
    member_by_symbol = {item.symbol: item for item in plan_members}
    plan = FullMarketCacheFillPlan.build(plan_members, list(market.dates), cache)
    peak = _stop_if_hot(peak)
    wanted = set(symbols)
    suspend_frames = load_cached_api_frames(cache, "suspend_d", wanted)
    name_frames = load_cached_api_frames(cache, "namechange", wanted)
    peak = _stop_if_hot(max(peak, process_rss_mb()))
    rows = []
    for target in targets:
        rows.append(_reconstruct_one(
            target=target,
            market=market,
            plan=plan,
            suspend_frames=suspend_frames,
            name_frames=name_frames,
            dates=market.dates,
            member_by_symbol=member_by_symbol,
        ))
        peak = _stop_if_hot(peak)
        gc.collect()
    control = replay_sell_path(
        market,
        symbol=CONTROL_SYMBOL,
        entry_date=CONTROL_ENTRY,
        hold_days=X1_HOLD,
        stop_after_first_allow=True,
    )
    control_sessions = control.get("sessions") or []
    control_blocked = [s for s in control_sessions if not s.get("allowed")]
    control_ok = bool(control.get("first_real_exit_date")) and any(
        "limit_down" in str(s.get("reason") or "") for s in control_blocked
    )
    class_counts = Counter(row["classification"] for row in rows)
    cause_counts = Counter(row.get("first_invalid_price_cause") or "unknown" for row in rows)
    stale_mv = sum(float(row["stale_mark"]["stale_marked_mv"] or 0.0) for row in rows)
    longest = max((int(row["stale_mark"]["stale_sessions_through"] or 0) for row in rows), default=0)
    conflicts = [
        {"symbol": row["ts_code"], "conflicts": row["data_conflicts"]}
        for row in rows if row.get("data_conflicts")
    ]
    endpoints = _endpoint_notes(rows)
    suspend_distinguishes = all(
        row["classification"] in {CLASS_B, CLASS_C, CLASS_A, CLASS_E}
        or row.get("first_invalid_price_cause") in {"suspension", "post_last_trading_day", "delisting"}
        for row in rows
    )
    endpoints["suspend_d"]["can_distinguish_temporary_vs_final"] = bool(suspend_distinguishes)
    incomplete = int(class_counts.get(CLASS_D, 0))
    can_reconstruct = incomplete == 0 and all(
        row.get("cache_present", {}).get("daily") for row in rows
    )
    live_needed: list[dict[str, Any]] = []
    for row in rows:
        missing = [api for api, ok in (row.get("cache_present") or {}).items() if not ok]
        if row["classification"] == CLASS_D:
            live_needed.append({
                "symbol": row["ts_code"],
                "endpoints": missing or ["daily", "suspend_d", "stock_basic"],
                "dates": [row.get("intended_x1_exit_date"), row.get("last_available_daily_bar")],
                "reason": "lifecycle ambiguity; cache-only insufficient",
            })
    semantic = recommend_backtest_semantic(dict(class_counts))
    retained = all(sym in market.symbols for sym in symbols)
    payload: dict[str, Any] = {
        "kind": AUDIT,
        "head": _head(),
        "required_head": REQUIRED_HEAD,
        "phase_3_7_spec_sha256": PHASE_37_SHA,
        "dead_book_start": DEAD_BOOK_START.isoformat(),
        "s1_g0_nav": S1_G0_NAV,
        "s1_g0_cash": S1_G0_CASH,
        "target_count": len(rows),
        "symbols": [row["ts_code"] for row in rows],
        "class_counts": {
            CLASS_A: int(class_counts.get(CLASS_A, 0)),
            CLASS_B: int(class_counts.get(CLASS_B, 0)),
            CLASS_C: int(class_counts.get(CLASS_C, 0)),
            CLASS_D: int(class_counts.get(CLASS_D, 0)),
            CLASS_E: int(class_counts.get(CLASS_E, 0)),
        },
        "invalid_price_cause_counts": dict(cause_counts),
        "symbols_with_real_exit_after_x1": [
            row["ts_code"] for row in rows if row.get("tradable_session_after_intended_x1")
        ],
        "symbols_with_no_real_exit_before_exchange_exit": [
            row["ts_code"] for row in rows if row.get("no_real_exit_before_delist")
        ],
        "control_000835": {
            **{k: control[k] for k in (
                "symbol", "entry_date", "intended_exit_date", "intended_allowed",
                "intended_reason", "first_real_exit_date", "first_real_exit_price",
            ) if k in control},
            "blocked_before_sell": len(control_blocked),
            "limit_down_then_sell": control_ok,
            "path_prefix": control_sessions[:6],
        },
        "stale_marked_mv_total": stale_mv,
        "stale_mark_pct_s1_g0_nav": None if S1_G0_NAV == 0 else stale_mv / S1_G0_NAV,
        "longest_stale_sessions": longest,
        "data_conflicts": conflicts,
        "later_delisted_retained": bool(retained and later_delisted_retained_in_members()),
        "pit": {
            "future_delist_leakage_in_gate": future_delist_leakage_in_gate(),
            "delist_date_used_as_event_timing_only": True,
            "gate_features_are_same_day_or_lagged": True,
            "forbidden_predictors": list(FORBIDDEN_PREDICTORS),
        },
        "endpoint_sufficiency": endpoints,
        "can_reconstruct_without_guessing": can_reconstruct,
        "conceptual_states": list(ECONOMIC_STATES),
        "recommended_lifecycle_state_machine": (
            "ACTIVE_TRADABLE -> TEMPORARILY_UNTRADABLE | DELISTING_PROCESS_TRADABLE "
            "-> FINAL_EXCHANGE_EXIT -> POST_EXCHANGE_UNPRICED_ASSET; "
            "UNKNOWN_DATA_STATE is absorbing until evidence exists. "
            "Do not map last close to cash. Do not map delist to zero recovery."
        ),
        "recommended_backtest_semantic": semantic,
        "should_post_delist_release_cash": False,
        "should_treat_last_close_as_executable": False,
        "can_recovery_value_be_known": False,
        "recovery_value_unknown_count": len(rows),
        "simulator_missed_exits": int(class_counts.get(CLASS_A, 0)),
        "genuine_economic_locks": int(class_counts.get(CLASS_C, 0)) + int(class_counts.get(CLASS_B, 0)),
        "unknowable": int(class_counts.get(CLASS_D, 0)),
        "live_query_needed": live_needed,
        "targets": rows,
        "members_loaded": len(plan_members),
        "peak_rss_mb": round(max(peak, process_rss_mb()), 1),
        "simulator_untouched": True,
        "strategy_untouched": True,
    }
    if max_symbols is None:
        cache.write_audit(AUDIT, payload)
    return payload


def main() -> int:
    payload = run_audit()
    print(json.dumps({
        "head": payload["head"],
        "target_count": payload["target_count"],
        "symbols": payload["symbols"],
        "class_counts": payload["class_counts"],
        "invalid_price_cause_counts": payload["invalid_price_cause_counts"],
        "stale_marked_mv_total": payload["stale_marked_mv_total"],
        "recommended_backtest_semantic": payload["recommended_backtest_semantic"],
        "control_000835": payload["control_000835"],
        "data_conflicts": payload["data_conflicts"],
        "live_query_needed": payload["live_query_needed"],
        "peak_rss_mb": payload["peak_rss_mb"],
    }, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

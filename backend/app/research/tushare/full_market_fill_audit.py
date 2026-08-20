"""Streaming post-fill audits. Counts only. Does not load the 5886-symbol panel."""
from __future__ import annotations

import gc
from collections import Counter
from datetime import date
from typing import Any

import polars as pl

from app.research.tushare.audit import pit_poison_test
from app.research.tushare.dynamic_universe import UniverseMember, listed_on
from app.research.tushare.full_market_fill import (
    FILL_APIS,
    DailyBasicExpectedSemantics,
    FillTask,
    FullMarketCacheFillPlan,
)
from app.research.tushare.mapping import (
    RESEARCH_START_DATE,
    adj_factor_events,
    daily_to_raw_ohlcv,
    parse_tushare_date,
    typed_adj_factor_frame,
    typed_daily_basic_frame,
    typed_daily_frame,
)
from app.research.tushare.pit_validation import (
    FROZEN_STAGE_B_END,
    FROZEN_STAGE_B_START,
    independent_pit_verdict,
)

INVENTORY_AUDIT = "full_market_fill_inventory"
COVERAGE_AUDIT = "full_market_fill_coverage"
MARKET_CAP_AUDIT = "full_market_fill_market_cap"
RANKING_AUDIT = "full_market_fill_ranking_readiness"
PIT_AUDIT = "full_market_fill_pit"
SMOKE_AUDIT = "full_market_fill_execution_smoke"
GAP_AUDIT = "full_market_fill_gap_attribution"

PRESSURE_SAMPLE_LIMIT = 24


def _year_of(day: date) -> int:
    return day.year


def _load_task_frame(cache, task: FillTask) -> pl.DataFrame | None:
    return cache.load_raw(task.cache_id)


def inventory_from_plan(plan: FullMarketCacheFillPlan) -> dict[str, Any]:
    """Count cache/state per API. Does not read parquet bodies."""
    complete = plan.state.get("complete") or {}
    failed = plan.state.get("failed") or {}
    cap_hit = plan.state.get("cap_hit") or {}
    retryable = plan.state.get("retryable") or {}
    by_api: dict[str, dict[str, int]] = {
        api: {
            "expected_symbols": 0,
            "complete_symbols": 0,
            "missing_symbols": 0,
            "failed_symbols": 0,
            "incomplete_symbols": 0,
            "api_denied": 0,
            "rows": 0,
        }
        for api in FILL_APIS
    }
    for task in plan.tasks:
        bucket = by_api[task.api]
        bucket["expected_symbols"] += 1
        rec = complete.get(task.task_id) or failed.get(task.task_id) or cap_hit.get(task.task_id) or retryable.get(task.task_id)
        if task.task_id in complete:
            bucket["complete_symbols"] += 1
            bucket["rows"] += int((rec or {}).get("rows") or 0)
        elif task.task_id in cap_hit or task.task_id in retryable:
            bucket["incomplete_symbols"] += 1
        elif task.task_id in failed:
            bucket["failed_symbols"] += 1
            if str((rec or {}).get("code") or "") == "API_DENIED":
                bucket["api_denied"] += 1
        else:
            bucket["missing_symbols"] += 1
    return {
        "kind": INVENTORY_AUDIT,
        "cache_hits": int(plan.run_stats.get("cache_hits") or 0),
        "live_calls": int(plan.run_stats.get("live_calls") or 0),
        "by_api": by_api,
    }


def stream_daily_coverage(
    plan: FullMarketCacheFillPlan,
    *,
    study_start: date = FROZEN_STAGE_B_START,
    study_end: date = FROZEN_STAGE_B_END,
) -> dict[str, Any]:
    """One symbol at a time. Counts present vs listed sessions. Releases frames."""
    members_by = {member.symbol: member for member in plan.members}
    days = [day for day in plan.trading_days if study_start <= day <= study_end]
    year_expected: Counter[int] = Counter()
    year_present: Counter[int] = Counter()
    board_expected: Counter[str] = Counter()
    board_present: Counter[str] = Counter()
    later_expected = 0
    later_present = 0
    ipo_expected = 0
    ipo_present = 0
    cache_missing_symbols = 0
    lifecycle_na = 0
    expected_total = 0
    present_total = 0
    daily_tasks = [task for task in plan.tasks if task.api == "daily"]
    for task in daily_tasks:
        member = members_by.get(task.symbol)
        if member is None:
            continue
        listed_days = [
            day for day in days
            if listed_on(member, day, study_start=study_start, study_end=study_end)
        ]
        if not listed_days:
            lifecycle_na += 1
            continue
        expected_total += len(listed_days)
        is_later = member.later_delisted
        is_ipo = member.list_date is not None and member.list_date >= RESEARCH_START_DATE
        for day in listed_days:
            year_expected[_year_of(day)] += 1
            board_expected[member.board] += 1
            if is_later:
                later_expected += 1
            if is_ipo:
                ipo_expected += 1
        frame = _load_task_frame(plan.cache, task)
        if frame is None or frame.is_empty():
            cache_missing_symbols += 1
            frame = None
            continue
        present_days: set[date] = set()
        col = "trade_date" if "trade_date" in frame.columns else None
        if col is not None:
            for value in frame[col].to_list():
                parsed = parse_tushare_date(value)
                if parsed is None or parsed < study_start or parsed > study_end:
                    continue
                if parsed not in present_days and listed_on(member, parsed, study_start=study_start, study_end=study_end):
                    present_days.add(parsed)
        present_n = len(present_days)
        present_total += present_n
        if is_later:
            later_present += present_n
        if is_ipo:
            ipo_present += present_n
        for day in present_days:
            year_present[_year_of(day)] += 1
            board_present[member.board] += 1
        frame = None
    gc.collect()
    coverage = 0.0 if expected_total == 0 else 100.0 * present_total / expected_total
    years = sorted(set(year_expected) | set(year_present))
    return {
        "kind": COVERAGE_AUDIT,
        "expected_symbol_days": expected_total,
        "present_symbol_days": present_total,
        "coverage_pct": round(coverage, 4),
        "by_year": {
            str(year): {
                "expected": year_expected[year],
                "present": year_present[year],
                "coverage_pct": 0.0 if year_expected[year] == 0 else round(100.0 * year_present[year] / year_expected[year], 4),
            }
            for year in years
        },
        "by_board": {
            board: {
                "expected": board_expected[board],
                "present": board_present[board],
            }
            for board in ("main", "chinext", "star", "bj")
        },
        "later_delisted": {"expected": later_expected, "present": later_present},
        "ipo": {"expected": ipo_expected, "present": ipo_present},
        "cache_missing_symbols": cache_missing_symbols,
        "lifecycle_not_applicable_symbols": lifecycle_na,
        "note": "daily bars may be missing on halt days; coverage is not completeness",
    }


def stream_daily_basic_market_cap(plan: FullMarketCacheFillPlan) -> dict[str, Any]:
    """Stream daily_basic. Halt-day absence is not a provider failure."""
    semantics = DailyBasicExpectedSemantics()
    year_rows: Counter[int] = Counter()
    year_mv: Counter[int] = Counter()
    later_rows = 0
    later_mv = 0
    share_non_null = 0
    mv_non_null = 0
    rows_total = 0
    cache_missing = 0
    members_by = {member.symbol: member for member in plan.members}
    for task in plan.tasks:
        if task.api != "daily_basic":
            continue
        member = members_by.get(task.symbol)
        frame = _load_task_frame(plan.cache, task)
        if frame is None or frame.is_empty():
            cache_missing += 1
            frame = None
            continue
        typed = typed_daily_basic_frame(frame)
        frame = None
        later = bool(member.later_delisted) if member is not None else False
        for row in typed.iter_rows(named=True):
            day = parse_tushare_date(row.get("trade_date"))
            if day is None or day < FROZEN_STAGE_B_START or day > FROZEN_STAGE_B_END:
                continue
            rows_total += 1
            year_rows[_year_of(day)] += 1
            if later:
                later_rows += 1
            if row.get("total_share") is not None and row.get("float_share") is not None:
                share_non_null += 1
            if row.get("total_mv") is not None and row.get("circ_mv") is not None:
                mv_non_null += 1
                year_mv[_year_of(day)] += 1
                if later:
                    later_mv += 1
        typed = None
    gc.collect()
    return {
        "kind": MARKET_CAP_AUDIT,
        "halt_semantics": semantics.halt_day_semantics,
        "independent_of_daily_ohlc": semantics.independent_of_daily_ohlc,
        "use_today_shares_times_history_price": False,
        "rows": rows_total,
        "share_non_null": share_non_null,
        "mv_non_null": mv_non_null,
        "cache_missing_symbols": cache_missing,
        "by_year_rows": {str(year): year_rows[year] for year in sorted(year_rows)},
        "by_year_mv": {str(year): year_mv[year] for year in sorted(year_mv)},
        "later_delisted_rows": later_rows,
        "later_delisted_mv": later_mv,
        "small_cap_ready": mv_non_null > 0 and cache_missing == 0,
    }


def stream_ranking_readiness(
    plan: FullMarketCacheFillPlan,
    *,
    windows: tuple[int, ...] = (20, 60, 120),
) -> dict[str, Any]:
    """Count rankable names at each year-end session. No strategy ranking."""
    members_by = {member.symbol: member for member in plan.members}
    days = [day for day in plan.trading_days if FROZEN_STAGE_B_START <= day <= FROZEN_STAGE_B_END]
    year_end: dict[int, date] = {}
    for day in days:
        year_end[day.year] = day
    counts = {
        str(year): {
            "listed": 0,
            "ret_20": 0,
            "ret_60": 0,
            "ret_120": 0,
            "liquidity": 0,
            "market_cap": 0,
        }
        for year in sorted(year_end)
    }
    daily_by = {task.symbol: task for task in plan.tasks if task.api == "daily"}
    basic_by = {task.symbol: task for task in plan.tasks if task.api == "daily_basic"}
    for symbol, daily_task in daily_by.items():
        member = members_by.get(symbol)
        daily = _load_task_frame(plan.cache, daily_task)
        if daily is None or daily.is_empty() or "trade_date" not in daily.columns:
            daily = None
            continue
        dates = [parse_tushare_date(value) for value in daily["trade_date"].to_list()]
        known = [day for day in dates if day is not None]
        amount_ok: set[date] = set()
        if "amount" in daily.columns:
            for day, amount in zip(dates, daily["amount"].to_list(), strict=False):
                if day is None:
                    continue
                try:
                    if amount is not None and float(amount) > 0:
                        amount_ok.add(day)
                except (TypeError, ValueError):
                    continue
        known_sorted = sorted(set(known))
        index = {day: i for i, day in enumerate(known_sorted)}
        daily = None
        basic_task = basic_by.get(symbol)
        cap_days: set[date] = set()
        if basic_task is not None:
            basic = _load_task_frame(plan.cache, basic_task)
            if basic is not None and not basic.is_empty() and "trade_date" in basic.columns:
                typed = typed_daily_basic_frame(basic)
                basic = None
                for row in typed.iter_rows(named=True):
                    day = parse_tushare_date(row.get("trade_date"))
                    if day is None:
                        continue
                    if row.get("circ_mv") is not None or row.get("total_mv") is not None:
                        cap_days.add(day)
                typed = None
        for year, as_of in year_end.items():
            if member is None or not listed_on(member, as_of, study_start=FROZEN_STAGE_B_START, study_end=FROZEN_STAGE_B_END):
                continue
            bucket = counts[str(year)]
            bucket["listed"] += 1
            pos = index.get(as_of)
            if pos is None:
                continue
            if pos >= 20:
                bucket["ret_20"] += 1
            if pos >= 60:
                bucket["ret_60"] += 1
            if pos >= 120:
                bucket["ret_120"] += 1
            if as_of in amount_ok:
                bucket["liquidity"] += 1
            if as_of in cap_days:
                bucket["market_cap"] += 1
        gc.collect()
    del windows
    return {"kind": RANKING_AUDIT, "by_year": counts, "strategy_ranking_run": False}


def stream_pit_poison(
    plan: FullMarketCacheFillPlan,
    *,
    cutoff: date,
    horizon: date = FROZEN_STAGE_B_END,
    min_symbols: int = 513,
) -> dict[str, Any]:
    """Per-symbol PIT poison. Never concatenates the full market."""
    daily_by = {task.symbol: task for task in plan.tasks if task.api == "daily"}
    adj_by = {task.symbol: task for task in plan.tasks if task.api == "adj_factor"}
    tested = 0
    mismatch_count = 0
    poison_visible = False
    poison_n = 0
    searched = 0
    for symbol, adj_task in adj_by.items():
        daily_task = daily_by.get(symbol)
        if daily_task is None:
            continue
        adj = _load_task_frame(plan.cache, adj_task)
        daily = _load_task_frame(plan.cache, daily_task)
        searched += 1
        if adj is None or daily is None or adj.is_empty() or daily.is_empty():
            adj = None
            daily = None
            continue
        events = adj_factor_events(typed_adj_factor_frame(adj))
        poison = False
        if not events.is_empty():
            for row in events.iter_rows(named=True):
                day = parse_tushare_date(row.get("trade_date"))
                if day is not None and cutoff < day <= horizon:
                    poison = True
                    break
        ohlcv = daily_to_raw_ohlcv(typed_daily_frame(daily))
        factors = events
        result = pit_poison_test(ohlcv, factors, symbols=[symbol], cutoff=cutoff, later=horizon)
        tested += 1
        mismatch_count += len(result.get("mismatches") or [])
        if poison:
            poison_n += 1
            if result.get("poison_visible"):
                poison_visible = True
        adj = None
        daily = None
        ohlcv = None
        factors = None
        if tested >= min_symbols and poison_visible:
            break
        if searched % 25 == 0:
            gc.collect()
    verdict = independent_pit_verdict(
        tested=tested, mismatch_count=mismatch_count, poison_visible=poison_visible,
    )
    return {
        "kind": PIT_AUDIT,
        "cutoff": cutoff.isoformat(),
        "horizon": horizon.isoformat(),
        "searched": searched,
        "tested": tested,
        "poison_symbols": poison_n,
        "mismatch_count": mismatch_count,
        "poison_visible": poison_visible,
        "verdict": verdict,
        "sample_vs_stage_c": tested,
        "exceeds_stage_c_512": tested > 512,
    }


def pick_pressure_sample(members: list[UniverseMember], *, limit: int = PRESSURE_SAMPLE_LIMIT) -> list[str]:
    """Deterministic full-market-derived smoke sample. Not the 5886 panel."""
    wanted: list[str] = []
    seen: set[str] = set()

    def add(pred) -> None:
        for member in members:
            if member.symbol in seen:
                continue
            if pred(member):
                seen.add(member.symbol)
                wanted.append(member.symbol)
                return

    add(lambda m: m.later_delisted and m.board == "main")
    add(lambda m: m.board == "chinext" and m.list_date is not None and m.list_date.year <= 2017)
    add(lambda m: m.board == "star")
    add(lambda m: m.board == "bj")
    add(lambda m: m.list_date is not None and m.list_date.year == 2017)
    add(lambda m: m.list_status == "L" and m.board == "main" and m.list_date is not None and m.list_date.year < 2000)
    for member in members:
        if len(wanted) >= limit:
            break
        if member.symbol not in seen:
            seen.add(member.symbol)
            wanted.append(member.symbol)
    return wanted[:limit]


def gap_attribution(coverage: dict[str, Any], inventory: dict[str, Any]) -> dict[str, Any]:
    daily = (inventory.get("by_api") or {}).get("daily") or {}
    cache_missing = int(coverage.get("cache_missing_symbols") or 0)
    return {
        "kind": GAP_AUDIT,
        "LEGITIMATE_HALT": "counted in coverage gaps; not marked provider failure",
        "LIFECYCLE_NOT_APPLICABLE": int(coverage.get("lifecycle_not_applicable_symbols") or 0),
        "PROVIDER_CONFIRMED_MISSING": 0,
        "API_FAILURE": int(daily.get("failed_symbols") or 0),
        "CACHE_MISSING": cache_missing,
        "UNKNOWN": int(daily.get("incomplete_symbols") or 0),
        "note": "UNKNOWN is not remapped to NORMAL",
    }


def run_post_fill_audits(plan: FullMarketCacheFillPlan, *, pit_cutoff: date | None = None) -> dict[str, Any]:
    inventory = inventory_from_plan(plan)
    plan.cache.write_audit(INVENTORY_AUDIT, inventory)
    coverage = stream_daily_coverage(plan)
    plan.cache.write_audit(COVERAGE_AUDIT, coverage)
    caps = stream_daily_basic_market_cap(plan)
    plan.cache.write_audit(MARKET_CAP_AUDIT, caps)
    ranking = stream_ranking_readiness(plan)
    plan.cache.write_audit(RANKING_AUDIT, ranking)
    cutoff = pit_cutoff or date(2021, 6, 30)
    pit = stream_pit_poison(plan, cutoff=cutoff, min_symbols=2)
    plan.cache.write_audit(PIT_AUDIT, pit)
    gaps = gap_attribution(coverage, inventory)
    plan.cache.write_audit(GAP_AUDIT, gaps)
    sample = pick_pressure_sample(plan.members)
    smoke = {
        "kind": SMOKE_AUDIT,
        "pressure_sample": sample,
        "price_differences": None,
        "full_tradability_differences": None,
        "verdict": "NOT_RUN_UNTIL_SAMPLE_MATRIX",
        "note": "full 5886 matrix is forbidden on 8GB; smoke uses a tiny deterministic sample",
    }
    plan.cache.write_audit(SMOKE_AUDIT, smoke)
    return {
        "inventory": inventory,
        "coverage": coverage,
        "market_cap": caps,
        "ranking": ranking,
        "pit": pit,
        "gaps": gaps,
        "smoke": smoke,
    }

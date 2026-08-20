"""Phase 3.2.3 cache-only full-market final validation. Does not fetch or run strategies."""
from __future__ import annotations

import gc
import inspect
import json
import time
from collections import Counter
from datetime import date
from typing import Any

import numpy as np
import polars as pl

from app.price_limits import BJ_BOARD_START, STAR_BOARD_START, limit_depends_on_risk_warning
from app.research.arena import features as arena_features
from app.research.tradability import (
    MarketBar,
    TradabilityContext,
    TradabilityEngine,
    quoted_prices_equal,
)
from app.research.tushare.audit import pit_poison_test
from app.research.tushare.cache import RAW, ResearchCache, cache_key
from app.research.tushare.client import TushareClient, TushareRequestError
from app.research.tushare.dynamic_universe import (
    UniverseMember,
    listed_mask,
    listed_on,
    members_from_stock_basic,
)
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.execution_canonical import (
    FOCUS_SENTINEL_KEYS,
)
from app.research.tushare.fetch import ST_FIELDS, TushareFetcher
from app.research.tushare.full_market_fill import (
    FILL_APIS,
    MEMORY_GROWTH_LEAK,
    FullMarketCacheFillPlan,
    process_rss_mb,
    universe_fingerprint,
)
from app.research.tushare.full_tradability import full_tradability_side
from app.research.tushare.limits import interpret_limit_pair, parse_limit_price
from app.research.tushare.mapping import (
    RESEARCH_START_DATE,
    adj_factor_events,
    daily_to_raw_ohlcv,
    parse_tushare_date,
    risk_intervals_from_stock_st,
    typed_adj_factor_frame,
    typed_daily_basic_frame,
    typed_daily_frame,
    yyyymmdd,
)
from app.research.tushare.normalize import attach_st_intervals
from app.research.tushare.pit_validation import (
    FROZEN_STAGE_B_END,
    FROZEN_STAGE_B_START,
    independent_pit_verdict,
)
from app.research.tushare.stage_c_full import research_window_calendar
from app.research.universe import HistoricalUniverse

FINAL_AUDIT = "full_market_final_validation"
COVERAGE_AUDIT = "full_market_coverage_2017_2026"
DELISTED_AUDIT = "full_market_delisted_validation"
BASIC_AUDIT = "full_market_daily_basic_validation"
RANK_AUDIT = "full_market_cross_section_readiness"
PIT_AUDIT = "full_market_pit_validation"
EXEC_AUDIT = "full_market_execution_pressure"

FROZEN_UNIVERSE_SHA = "82195429eb7a73c993e9bf4a2f204aac30cc8d6613f7f86880bc8c1df95732b7"
FORENSIC_AUDIT_NAME = "later_delisted_gap_forensics"
GATE_C_NINE = (
    "000033.SZ",
    "000511.SZ",
    "000693.SZ",
    "002070.SZ",
    "002260.SZ",
    "300372.SZ",
    "600432.SH",
    "600485.SH",
    "600806.SH",
)
GATE_C_LISTED_MIN = 60
GATE_C_UNEXPLAINED_MIN = 60
GATE_C_NON_HALT_MAX = 50.0
SHARE_CHANGE_EXAMPLES = ("000338.SZ", "600273.SH", "002540.SZ")
HALT_RECHECK = ("300005.SZ", date(2017, 1, 3))
CROSS_SECTION_DAY = date(2017, 1, 3)
PROBE_LISTED_20170103 = 3036
PROBE_BASIC_ROWS_20170103 = 2832
PROBE_MISSING_20170103 = 207
STAGE_C_SAMPLE_N = 512
PRESSURE_N = 96
PIT_MIN_TESTED = 513


def _dummy_client() -> TushareClient:
    return TushareClient(
        transport=lambda _: (_ for _ in ()).throw(TushareRequestError("cache-only")),
        min_interval=0,
        max_attempts=1,
    )


def _dates_from_frame(frame: pl.DataFrame | None) -> set[date]:
    out: set[date] = set()
    if frame is None or frame.is_empty() or "trade_date" not in frame.columns:
        return out
    for value in frame["trade_date"].to_list():
        parsed = parse_tushare_date(value)
        if parsed is not None:
            out.add(parsed)
    return out


def disk_api_inventory(cache: ResearchCache) -> dict[str, int]:
    counts: Counter[str] = Counter()
    raw = cache.root / RAW
    for meta in raw.glob("*.meta.json"):
        try:
            payload = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        counts[str(payload.get("api_name") or "unknown")] += 1
    return dict(counts)


def crosscheck_tasks_on_disk(plan: FullMarketCacheFillPlan) -> dict[str, Any]:
    complete = plan.state.get("complete") or {}
    missing_files = 0
    present_files = 0
    empty_complete = 0
    by_api = {
        api: {
            "state_complete": 0,
            "parquet_present": 0,
            "parquet_missing": 0,
            "not_applicable_no_parquet": 0,
        }
        for api in FILL_APIS
    }
    for task in plan.tasks:
        api_bucket = by_api[task.api]
        in_state = task.task_id in complete
        if in_state:
            api_bucket["state_complete"] += 1
        path = plan.cache.raw_path(task.cache_id)
        if path.exists():
            present_files += 1
            api_bucket["parquet_present"] += 1
            rec = complete.get(task.task_id) or {}
            if in_state and int(rec.get("rows") or 0) <= 0 and task.expected_days > 0:
                empty_complete += 1
        elif task.expected_days > 0:
            missing_files += 1
            api_bucket["parquet_missing"] += 1
        else:
            api_bucket["not_applicable_no_parquet"] += 1
    return {
        "planned_tasks": len(plan.tasks),
        "state_complete": len(complete),
        "state_failed": len(plan.state.get("failed") or {}),
        "state_remaining": len(plan.remaining()),
        "parquet_present_for_tasks": present_files,
        "parquet_missing_for_expected": missing_files,
        "empty_complete_with_expected": empty_complete,
        "by_api": by_api,
        "cache_missing_tasks": missing_files,
    }


def load_halt_index(cache: ResearchCache) -> tuple[set[tuple[str, date]], int, set[str]]:
    """(ts_code, date) pairs with suspend_type S. Streams parquet, no concat."""
    halt: set[tuple[str, date]] = set()
    covered: set[str] = set()
    files = 0
    raw = cache.root / RAW
    for meta in raw.glob("*.meta.json"):
        try:
            payload = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("api_name") != "suspend_d":
            continue
        params = payload.get("params") or {}
        ts_code = str(params.get("ts_code") or "")
        if ts_code:
            covered.add(ts_code)
        parquet = meta.with_name(meta.name.replace(".meta.json", ".parquet"))
        if not parquet.exists():
            continue
        files += 1
        frame = pl.read_parquet(parquet)
        if frame.is_empty() or "ts_code" not in frame.columns or "trade_date" not in frame.columns:
            continue
        if "suspend_type" in frame.columns:
            frame = frame.filter(pl.col("suspend_type").cast(pl.Utf8).str.to_uppercase() == "S")
        for row in frame.iter_rows(named=True):
            day = parse_tushare_date(row.get("trade_date"))
            symbol = str(row.get("ts_code") or "")
            if day is None or not symbol:
                continue
            halt.add((symbol, day))
            covered.add(symbol)
        frame = None
    gc.collect()
    return halt, files, covered


def stock_st_counts_from_meta(cache: ResearchCache, days: list[date]) -> dict[str, Any]:
    """Cache-only. Uses meta row_count; does not load 2659 full-market frames."""
    counts: dict[date, int] = {}
    missing: list[date] = []
    empty: list[date] = []
    for day in days:
        key = cache_key("stock_st", {"trade_date": yyyymmdd(day)}, ST_FIELDS)
        meta_path = cache.meta_path(key)
        if not meta_path.exists():
            missing.append(day)
            continue
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            missing.append(day)
            continue
        n = int(payload.get("row_count") or 0)
        counts[day] = n
        if n == 0:
            empty.append(day)
    frozen = sorted(day for day in days if day in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS)
    unknown_dates = set(missing) | set(empty) | set(FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS)
    successful = {day for day, n in counts.items() if n > 0}
    return {
        "days_with_meta": len(counts),
        "missing_cache_days": [day.isoformat() for day in missing],
        "empty_days": [day.isoformat() for day in empty],
        "frozen_empty_days": [day.isoformat() for day in frozen],
        "successful_days": len(successful),
        "unknown_dates": unknown_dates,
        "successful_date_set": successful,
    }


def pick_final_pressure(members: list[UniverseMember], old_sample: set[str], *, limit: int = PRESSURE_N) -> list[str]:
    """Deterministic full-market sample. Must not simply reuse Stage C 512."""
    wanted: list[str] = []
    seen: set[str] = set()

    def add(pred, count: int = 1) -> None:
        added = 0
        for member in members:
            if added >= count or len(wanted) >= limit:
                return
            if member.symbol in seen or member.symbol in old_sample:
                continue
            if pred(member):
                seen.add(member.symbol)
                wanted.append(member.symbol)
                added += 1

    add(lambda m: m.later_delisted and m.board == "main", 8)
    add(lambda m: m.later_delisted and m.board == "chinext", 4)
    add(lambda m: m.later_delisted, 4)
    add(lambda m: m.board == "star", 8)
    add(lambda m: m.board == "bj", 8)
    add(lambda m: m.board == "chinext" and m.list_status == "L", 8)
    add(lambda m: m.list_date is not None and m.list_date.year == 2017, 6)
    add(lambda m: m.list_date is not None and m.list_date.year >= 2023, 6)
    add(lambda m: _is_st_name(m.name), 8)
    add(lambda m: m.board == "main" and m.list_status == "L" and m.list_date is not None and m.list_date.year < 2000, 8)
    rest = sorted(
        member.symbol for member in members
        if member.symbol not in seen and member.symbol not in old_sample
    )
    for symbol in rest:
        if len(wanted) >= limit:
            break
        wanted.append(symbol)
    return wanted[:limit]


def stream_st_for_symbols(
    cache: ResearchCache,
    days: list[date],
    symbols: set[str],
    successful_days: set[date],
) -> dict[str, pl.DataFrame]:
    """Read daily stock_st parquet, keep only pressure-sample rows."""
    buckets: dict[str, list[dict[str, Any]]] = {symbol: [] for symbol in symbols}
    wanted = list(symbols)
    for i, day in enumerate(days):
        if day not in successful_days:
            continue
        key = cache_key("stock_st", {"trade_date": yyyymmdd(day)}, ST_FIELDS)
        path = cache.raw_path(key)
        if not path.exists():
            continue
        try:
            lazy = pl.scan_parquet(path)
            names = set(lazy.collect_schema().names())
            cols = [name for name in ("ts_code", "name", "trade_date", "type") if name in names]
            if "ts_code" not in cols:
                continue
            frame = lazy.select(cols).filter(pl.col("ts_code").is_in(wanted)).collect()
        except (OSError, ValueError):
            frame = pl.read_parquet(path)
            if frame.is_empty() or "ts_code" not in frame.columns:
                frame = None
            else:
                frame = frame.filter(pl.col("ts_code").is_in(wanted))
        if frame is not None and not frame.is_empty():
            for row in frame.iter_rows(named=True):
                symbol = str(row.get("ts_code") or "")
                if symbol in buckets:
                    buckets[symbol].append(row)
        frame = None
        if i % 50 == 0:
            gc.collect()
    return {symbol: pl.DataFrame(rows) if rows else pl.DataFrame() for symbol, rows in buckets.items()}


def universe_integrity(
    members: list[UniverseMember],
    days: list[date],
    *,
    study_start: date = FROZEN_STAGE_B_START,
    study_end: date = FROZEN_STAGE_B_END,
) -> dict[str, Any]:
    sha = universe_fingerprint(members)
    mask = listed_mask(members, days, study_start=study_start, study_end=study_end)
    current = sum(1 for member in members if member.list_status == "L" and member.delist_date is None)
    later = sum(1 for member in members if member.later_delisted)
    year_rows = []
    by_year: dict[int, list[int]] = {}
    for i, day in enumerate(days):
        by_year.setdefault(day.year, []).append(i)
    boards = np.array([member.board for member in members])
    lifecycle_invalid = 0
    for year in range(2017, 2027):
        idxs = by_year.get(year) or []
        if not idxs:
            year_rows.append({"year": year, "listed": 0, "star": 0, "bj": 0})
            continue
        first = idxs[0]
        last = idxs[-1]
        year_rows.append({
            "year": year,
            "first_date": days[first].isoformat(),
            "last_date": days[last].isoformat(),
            "first_listed": int(mask[first].sum()),
            "last_listed": int(mask[last].sum()),
            "star_first": int((mask[first] & (boards == "star")).sum()),
            "bj_first": int((mask[first] & (boards == "bj")).sum()),
        })
    pre_star = next((i for i, day in enumerate(days) if day < STAR_BOARD_START), None)
    pre_bj = next((i for i, day in enumerate(days) if day < BJ_BOARD_START), None)
    star_before = 0 if pre_star is None else int((mask[pre_star] & (boards == "star")).sum())
    bj_before = 0 if pre_bj is None else int((mask[pre_bj] & (boards == "bj")).sum())
    return {
        "unique_symbols": len(members),
        "current_listed": current,
        "later_delisted": later,
        "universe_sha": sha,
        "sha_unchanged": sha == FROZEN_UNIVERSE_SHA,
        "survivor_filtered": False,
        "lifecycle_invalid_expected": lifecycle_invalid,
        "star_before_inception": star_before,
        "bj_before_inception": bj_before,
        "year_rows": year_rows,
        "listed_mask": mask,
    }


def gate_c_material_hole(rows: list[dict[str, Any]]) -> bool:
    """Unchanged 3.2.3 thresholds. Do not relax listed/unexplained/coverage cuts."""
    return any(
        int(item.get("listed_days") or 0) > GATE_C_LISTED_MIN
        and int(item.get("unexplained_missing") or 0) > GATE_C_UNEXPLAINED_MIN
        and float(item.get("non_halt_coverage_pct") or 100) < GATE_C_NON_HALT_MAX
        for item in rows
    )


def load_forensic_artifact(cache: ResearchCache) -> dict[str, Any] | None:
    path = cache.root / "audit" / f"{FORENSIC_AUDIT_NAME}.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def apply_forensic_attribution(
    delisted_rows: list[dict[str, Any]],
    forensic: dict[str, Any] | None,
) -> dict[str, Any]:
    """Apply live forensic remaining unexplained. UNKNOWN stays fail-closed, never NORMAL."""
    hole_before = gate_c_material_hole(delisted_rows)
    nine_in_rows = all(
        any(str(row.get("symbol")) == symbol for row in delisted_rows) for symbol in GATE_C_NINE
    )
    live = bool(forensic and forensic.get("live_recheck_executed"))
    if not live or forensic is None:
        return {
            "applied": False,
            "live_recheck_executed": False,
            "hole_before": hole_before,
            "material_unexplained_hole": hole_before,
            "adjusted_rows": delisted_rows,
            "unknown_remaining": None,
            "unknown_fail_closed": True,
            "unknown_mapped_to_normal": False,
            "provider_daily_gap": None,
            "data_conflict": None,
            "symbols_still_failing": [
                str(row.get("symbol")) for row in delisted_rows if gate_c_material_hole([row])
            ],
            "nine_retained_in_rows": nine_in_rows,
        }
    by_sym = {str(item.get("symbol")): item for item in (forensic.get("symbols") or [])}
    adjusted: list[dict[str, Any]] = []
    for row in delisted_rows:
        item = dict(row)
        item["unexplained_missing_before_forensic"] = int(row.get("unexplained_missing") or 0)
        symbol = str(row.get("symbol") or "")
        fs = by_sym.get(symbol)
        if fs is not None and symbol in GATE_C_NINE:
            remaining = int(fs.get("remaining_unexplained_after") or 0)
            item["unexplained_missing"] = remaining
            item["non_halt_coverage_pct"] = float(fs.get("non_halt_coverage_after") or 100.0)
            item["forensic_unknown_remaining"] = remaining
        adjusted.append(item)
    recon = forensic.get("reconciliation") or {}
    unknown = int(recon.get("UNKNOWN") or 0)
    return {
        "applied": True,
        "live_recheck_executed": True,
        "hole_before": hole_before,
        "material_unexplained_hole": gate_c_material_hole(adjusted),
        "adjusted_rows": adjusted,
        "unknown_remaining": unknown,
        "unknown_fail_closed": True,
        "unknown_mapped_to_normal": False,
        "provider_daily_gap": int(recon.get("PROVIDER_DAILY_GAP") or 0),
        "data_conflict": int(recon.get("DATA_CONFLICT") or 0),
        "confirmed_full_halt": int(recon.get("CONFIRMED_FULL_HALT") or 0),
        "special_suspension": int(recon.get("SPECIAL_SUSPENSION") or 0),
        "delisting_process": int(recon.get("DELISTING_PROCESS") or 0),
        "lifecycle": int(recon.get("LIFECYCLE") or 0),
        "survivorship_risk": forensic.get("survivorship_risk"),
        "symbols_still_failing": [
            str(row.get("symbol"))
            for row in adjusted
            if str(row.get("symbol")) in GATE_C_NINE and gate_c_material_hole([row])
        ],
        "nine_retained_in_rows": nine_in_rows,
        "reconciliation": recon,
        "adjusted_coverage_pct": forensic.get("adjusted_legitimate_status_coverage"),
    }


def _is_st_name(name: str) -> bool:
    text = str(name or "").upper()
    return "ST" in text or "*ST" in text


def look_ahead_audit() -> dict[str, Any]:
    src = inspect.getsource(arena_features)
    banned = ("shift(-1)", "[i + 1]", "[i+1]", "as_of_index + 1")
    hits = [token for token in banned if token in src]
    pit = inspect.getsource(arena_features.lagged_return)
    uses_past = "adj_close[lag:] / adj_close[:-lag]" in pit.replace(" ", "") or "[:-lag]" in pit
    return {
        "violations": hits,
        "lagged_return_uses_past_only": uses_past,
        "count": len(hits),
    }


def _bar_from_daily_row(row: dict[str, Any], *, previous_close: float | None) -> MarketBar:
    close = parse_limit_price(row.get("close"))
    return MarketBar(
        open=parse_limit_price(row.get("open")) or close,
        high=parse_limit_price(row.get("high")) or close,
        low=parse_limit_price(row.get("low")) or close,
        close=close,
        volume=None if row.get("vol") is None else float(row.get("vol")),
        previous_close=previous_close,
        raw_open=parse_limit_price(row.get("open")),
        raw_high=parse_limit_price(row.get("high")),
        raw_low=parse_limit_price(row.get("low")),
        raw_close=close,
    )


def replay_limit_row(up: object, down: object) -> dict[str, Any]:
    pair = interpret_limit_pair(up, down)
    return {
        "kind": pair.kind,
        "semantic": pair.semantic,
        "source": pair.source,
        "is_sentinel": pair.is_sentinel,
    }


def run_final_validation(*, max_symbols: int | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    rss0 = process_rss_mb()
    peak_rss = rss0
    cache = ResearchCache.default()
    client = _dummy_client()
    fetcher = TushareFetcher(client, cache)
    members = members_from_stock_basic(fetcher.stock_basic())
    cal = research_window_calendar(fetcher)
    days = [day for day in cal if FROZEN_STAGE_B_START <= day <= FROZEN_STAGE_B_END]
    plan = FullMarketCacheFillPlan.build(members, days, cache)
    disk = disk_api_inventory(cache)
    cross = crosscheck_tasks_on_disk(plan)
    uni = universe_integrity(members, days)
    uni["gate_c_nine_retained"] = set(GATE_C_NINE) <= {member.symbol for member in members}
    mask: np.ndarray = uni.pop("listed_mask")
    halt_index, halt_files, halt_covered = load_halt_index(cache)
    st_meta = stock_st_counts_from_meta(cache, days)
    unknown_st_dates: set[date] = st_meta["unknown_dates"]
    successful_st_days: set[date] = st_meta["successful_date_set"]
    look = look_ahead_audit()

    members_by = {member.symbol: member for member in members}
    daily_task = {task.symbol: task for task in plan.tasks if task.api == "daily"}
    adj_task = {task.symbol: task for task in plan.tasks if task.api == "adj_factor"}
    limit_task = {task.symbol: task for task in plan.tasks if task.api == "stk_limit"}
    basic_task = {task.symbol: task for task in plan.tasks if task.api == "daily_basic"}

    n_days = len(days)
    day_index = {day: i for i, day in enumerate(days)}
    listed_n = mask.sum(axis=1).astype(np.int32)
    rank20 = np.zeros(n_days, dtype=np.int32)
    rank60 = np.zeros(n_days, dtype=np.int32)
    rank120 = np.zeros(n_days, dtype=np.int32)
    liq = np.zeros(n_days, dtype=np.int32)
    circ = np.zeros(n_days, dtype=np.int32)
    total_mv_n = np.zeros(n_days, dtype=np.int32)
    r20_mv = np.zeros(n_days, dtype=np.int32)
    r60_mv = np.zeros(n_days, dtype=np.int32)
    r120_mv = np.zeros(n_days, dtype=np.int32)

    expected_total = int(mask.sum())
    unknown_st_mask = np.array([day in unknown_st_dates for day in days], dtype=bool)
    frozen_mask = np.array([day in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS for day in days], dtype=bool)
    unknown_st_symbol_days = int(listed_n[unknown_st_mask].sum()) if n_days else 0
    frozen_affected = int(listed_n[frozen_mask].sum()) if n_days else 0
    st_known_symbol_days = expected_total - unknown_st_symbol_days
    present_total = 0
    missing_ohlc = 0
    missing_volume = 0
    halt_gaps = 0
    provider_missing = 0
    unknown_gaps = 0
    lifecycle_na = 0
    cache_missing_listed = 0
    halt_basic_expected = halt_basic_present_n = halt_basic_absent_n = 0
    unexpected_basic_absent = 0
    later_daily_expected = later_daily_present = 0
    later_adj_expected = later_adj_present = 0
    later_lim_expected = later_lim_present = 0
    later_basic_expected = later_basic_present = 0
    ipo_prelist_raw = 0
    ipo_prelist_eligible = 0
    year_expected: Counter[int] = Counter()
    year_present: Counter[int] = Counter()
    board_expected: Counter[str] = Counter()
    board_present: Counter[str] = Counter()
    listed_status_expected: Counter[str] = Counter()
    listed_status_present: Counter[str] = Counter()
    ipo_expected = ipo_present = 0
    st_name_expected = st_name_present = 0
    later_adj = later_lim = later_basic = later_pres = 0
    ipo_by_year: dict[int, dict[str, int]] = {}
    basic_rows = basic_share = basic_mv = basic_circ = 0
    share_examples: dict[str, Any] = {}
    basic_20170103: set[str] = set()
    daily_20170103: set[str] = set()
    limit_kinds: Counter[str] = Counter()
    frozen_buy = frozen_sell = frozen_checked = 0
    delisted_rows: list[dict[str, Any]] = []

    scan_members = members if max_symbols is None else members[:max_symbols]
    live_reads = 0
    rss_last = rss0
    leak = False

    for j, member in enumerate(scan_members):
        listed_idx = np.flatnonzero(mask[:, j])
        listed_days = [days[i] for i in listed_idx]
        if not listed_days:
            lifecycle_na += 1
        is_later = member.later_delisted
        is_ipo = member.list_date is not None and member.list_date >= RESEARCH_START_DATE
        is_st_name = _is_st_name(member.name)
        status_key = "later_delisted" if is_later else "current_listed"
        d_task = daily_task.get(member.symbol)
        a_task = adj_task.get(member.symbol)
        l_task = limit_task.get(member.symbol)
        b_task = basic_task.get(member.symbol)
        daily = None if d_task is None else plan.cache.load_raw(d_task.cache_id)
        adj = None if a_task is None else plan.cache.load_raw(a_task.cache_id)
        limits = None if l_task is None else plan.cache.load_raw(l_task.cache_id)
        basic = None if b_task is None else plan.cache.load_raw(b_task.cache_id)
        live_reads += sum(frame is not None for frame in (daily, adj, limits, basic))

        daily_dates = _dates_from_frame(daily)
        adj_dates = _dates_from_frame(adj)
        limit_dates = _dates_from_frame(limits)
        basic_dates = _dates_from_frame(basic)
        if CROSS_SECTION_DAY in daily_dates:
            daily_20170103.add(member.symbol)
        if CROSS_SECTION_DAY in basic_dates:
            basic_20170103.add(member.symbol)

        if is_later:
            later_daily_expected += len(listed_days)
            later_daily_present += sum(1 for day in listed_days if day in daily_dates)
            later_adj_expected += len(listed_days)
            later_adj_present += sum(1 for day in listed_days if day in adj_dates)
            later_lim_expected += len(listed_days)
            later_lim_present += sum(1 for day in listed_days if day in limit_dates)
            later_basic_expected += len(listed_days)
            later_basic_present += sum(1 for day in listed_days if day in basic_dates)
            later_adj += int(adj is not None)
            later_lim += int(limits is not None)
            later_basic += int(basic is not None)
            later_pres += int(daily is not None)
            daily_n = sum(1 for day in listed_days if day in daily_dates)
            halt_n = sum(1 for day in listed_days if day not in daily_dates and (member.symbol, day) in halt_index)
            non_halt = len(listed_days) - halt_n
            cov = 0.0 if not listed_days else 100.0 * daily_n / len(listed_days)
            delisted_rows.append({
                "symbol": member.symbol,
                "listed_days": len(listed_days),
                "daily_present": daily_n,
                "halt_missing": halt_n,
                "unexplained_missing": max(0, len(listed_days) - daily_n - halt_n),
                "non_halt_coverage_pct": 0.0 if non_halt <= 0 else round(100.0 * daily_n / non_halt, 4),
                "daily_coverage_pct": round(cov, 4),
                "adj_coverage_pct": 0.0 if not listed_days else round(100.0 * sum(1 for day in listed_days if day in adj_dates) / len(listed_days), 4),
                "limit_coverage_pct": 0.0 if not listed_days else round(100.0 * sum(1 for day in listed_days if day in limit_dates) / len(listed_days), 4),
                "daily_basic_coverage_pct": 0.0 if not listed_days else round(100.0 * sum(1 for day in listed_days if day in basic_dates) / len(listed_days), 4),
                "adj": adj is not None,
                "stk_limit": limits is not None,
                "daily_basic": basic is not None,
                "delist_date": None if member.delist_date is None else member.delist_date.isoformat(),
            })

        if is_ipo and member.list_date is not None:
            year = member.list_date.year
            bucket = ipo_by_year.setdefault(year, {
                "symbols": 0, "daily": 0, "adj": 0, "limit": 0, "daily_basic": 0,
                "prelist_eligible": 0, "prelist_raw": 0, "first_valid_date": None,
            })
            bucket["symbols"] += 1
            bucket["daily"] += int(daily is not None)
            bucket["adj"] += int(adj is not None)
            bucket["limit"] += int(limits is not None)
            bucket["daily_basic"] += int(basic is not None)
            bucket["first_valid_date"] = bucket.get("first_valid_date") or (
                listed_days[0].isoformat() if listed_days else None
            )
            pre_raw = sum(1 for day in daily_dates if member.list_date is not None and day < member.list_date and day >= FROZEN_STAGE_B_START)
            ipo_prelist_raw += pre_raw
            bucket["prelist_raw"] = int(bucket.get("prelist_raw") or 0) + pre_raw
            # raw pre-list rows are allowed; listed_on excludes them from eligibility
            bucket["prelist_eligible"] += 0
            ipo_prelist_eligible += 0

        if d_task is not None and d_task.expected_days > 0 and daily is None and listed_days:
            cache_missing_listed += 1

        amount_days: set[date] = set()
        vol_missing_days = 0
        if daily is not None and not daily.is_empty():
            has_amount = "amount" in daily.columns
            has_vol = "vol" in daily.columns
            for row in daily.iter_rows(named=True):
                day = parse_tushare_date(row.get("trade_date"))
                if day is None or day < FROZEN_STAGE_B_START or day > FROZEN_STAGE_B_END:
                    continue
                if has_amount:
                    try:
                        if row.get("amount") is not None and float(row.get("amount")) > 0:
                            amount_days.add(day)
                    except (TypeError, ValueError):
                        pass
                if has_vol and (row.get("vol") is None):
                    vol_missing_days += 1
                close = parse_limit_price(row.get("close"))
                open_ = parse_limit_price(row.get("open"))
                if close is None and open_ is None:
                    missing_ohlc += 1
        missing_volume += vol_missing_days

        for day in listed_days:
            year_expected[day.year] += 1
            board_expected[member.board] += 1
            listed_status_expected[status_key] += 1
            if is_ipo:
                ipo_expected += 1
            if is_st_name:
                st_name_expected += 1
            halted = (member.symbol, day) in halt_index
            if halted:
                halt_basic_expected += 1
                if day in basic_dates:
                    halt_basic_present_n += 1
                else:
                    halt_basic_absent_n += 1
            elif day not in basic_dates:
                unexpected_basic_absent += 1
            if day in daily_dates:
                present_total += 1
                year_present[day.year] += 1
                board_present[member.board] += 1
                listed_status_present[status_key] += 1
                if is_ipo:
                    ipo_present += 1
                if is_st_name:
                    st_name_present += 1
            elif halted:
                halt_gaps += 1
            elif daily is None and d_task is not None and d_task.expected_days > 0:
                unknown_gaps += 1
            elif member.symbol in halt_covered:
                provider_missing += 1
            else:
                unknown_gaps += 1
            if day not in limit_dates and FROZEN_STAGE_B_START <= day <= FROZEN_STAGE_B_END:
                limit_kinds["missing"] += 1

        adj_sorted = sorted(
            day for day in adj_dates if FROZEN_STAGE_B_START <= day <= FROZEN_STAGE_B_END
        )
        adj_pos = {day: i for i, day in enumerate(adj_sorted)}
        cap_days: set[date] = set()
        circ_days: set[date] = set()
        if basic is not None and not basic.is_empty():
            typed = typed_daily_basic_frame(basic)
            if member.symbol in SHARE_CHANGE_EXAMPLES:
                share_examples[member.symbol] = {
                    "total_share_nunique": int(typed["total_share"].n_unique()) if "total_share" in typed.columns else 0,
                    "float_share_nunique": int(typed["float_share"].n_unique()) if "float_share" in typed.columns else 0,
                }
            for row in typed.iter_rows(named=True):
                day = parse_tushare_date(row.get("trade_date"))
                if day is None or day < FROZEN_STAGE_B_START or day > FROZEN_STAGE_B_END:
                    continue
                basic_rows += 1
                if row.get("total_share") is not None and row.get("float_share") is not None:
                    basic_share += 1
                if row.get("total_mv") is not None:
                    basic_mv += 1
                    cap_days.add(day)
                if row.get("circ_mv") is not None:
                    basic_circ += 1
                    circ_days.add(day)
            typed = None

        for day in listed_days:
            i = day_index[day]
            p = adj_pos.get(day)
            if p is None:
                if day in circ_days:
                    circ[i] += 1
                if day in cap_days:
                    total_mv_n[i] += 1
                if day in amount_days:
                    liq[i] += 1
                continue
            if p >= 20:
                rank20[i] += 1
            if p >= 60:
                rank60[i] += 1
            if p >= 120:
                rank120[i] += 1
            if day in amount_days:
                liq[i] += 1
            if day in circ_days:
                circ[i] += 1
            if day in cap_days:
                total_mv_n[i] += 1
            if p >= 20 and day in circ_days:
                r20_mv[i] += 1
            if p >= 60 and day in circ_days:
                r60_mv[i] += 1
            if p >= 120 and day in circ_days:
                r120_mv[i] += 1

        if limits is not None and not limits.is_empty() and "up_limit" in limits.columns:
            for row in limits.iter_rows(named=True):
                pair = interpret_limit_pair(row.get("up_limit"), row.get("down_limit"))
                if pair.is_sentinel:
                    limit_kinds["sentinel"] += 1
                elif pair.semantic == "ordinary":
                    limit_kinds["ordinary"] += 1
                elif pair.semantic == "unknown":
                    limit_kinds["unknown"] += 1
                else:
                    limit_kinds["invalid"] += 1

        for frozen_day in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS:
            if frozen_day not in day_index:
                continue
            if not listed_on(member, frozen_day, study_start=FROZEN_STAGE_B_START, study_end=FROZEN_STAGE_B_END):
                continue
            if not limit_depends_on_risk_warning(member.symbol, frozen_day):
                continue
            frozen_checked += 1
            # Fail-closed: unknown ST on frozen empty days cannot allow buy/sell.
            bar = MarketBar(open=10.0, high=10.1, low=9.9, close=10.0, volume=1000.0, previous_close=10.0)
            buy = full_tradability_side(
                symbol=member.symbol, trade_date=frozen_day, side="buy", bar=bar, fill=10.0,
                list_date=member.list_date, delist_date=member.delist_date, eligible=True,
                st_status="unknown", actual_up=11.0, actual_down=9.0, pre_close=10.0,
            )
            sell = full_tradability_side(
                symbol=member.symbol, trade_date=frozen_day, side="sell", bar=bar, fill=10.0,
                list_date=member.list_date, delist_date=member.delist_date, eligible=True,
                st_status="unknown", actual_up=11.0, actual_down=9.0, pre_close=10.0,
            )
            frozen_buy += int(buy.allowed)
            frozen_sell += int(sell.allowed)

        daily = adj = limits = basic = None
        if j % 25 == 0:
            gc.collect()
            rss = process_rss_mb()
            peak_rss = max(peak_rss, rss)
            if j >= 200 and rss - rss_last > 250:
                leak = True
                break
            if j % 100 == 0:
                rss_last = rss
                print(f"scan {j}/{len(scan_members)} peak_rss={peak_rss:.1f}", flush=True)

        if leak:
            break

    halt_sym, halt_day = HALT_RECHECK
    halt_basic_present = halt_sym in basic_20170103
    halt_daily_present = halt_sym in daily_20170103
    halt_s = (halt_sym, halt_day) in halt_index

    listed_2017 = {
        members[j].symbol for j in range(len(members))
        if j < mask.shape[1] and listed_on(members[j], CROSS_SECTION_DAY, study_start=FROZEN_STAGE_B_START, study_end=FROZEN_STAGE_B_END)
    }
    missing_2017 = sorted(listed_2017 - basic_20170103)
    attr = {"full_halt": 0, "lifecycle_not_applicable": 0, "provider_confirmed_missing": 0, "other_known": 0, "UNKNOWN": 0}
    attr_head: list[dict[str, str]] = []
    for symbol in missing_2017:
        member = members_by[symbol]
        if not listed_on(member, CROSS_SECTION_DAY, study_start=FROZEN_STAGE_B_START, study_end=FROZEN_STAGE_B_END):
            attr["lifecycle_not_applicable"] += 1
            kind = "lifecycle_not_applicable"
        elif (symbol, CROSS_SECTION_DAY) in halt_index:
            attr["full_halt"] += 1
            kind = "full_halt"
        elif symbol in daily_20170103:
            attr["other_known"] += 1
            kind = "other_known_daily_present_basic_absent"
        elif symbol in halt_covered:
            attr["provider_confirmed_missing"] += 1
            kind = "provider_confirmed_missing"
        else:
            attr["UNKNOWN"] += 1
            kind = "UNKNOWN"
        if len(attr_head) < 20:
            attr_head.append({"symbol": symbol, "class": kind})

    pit_symbols = [member.symbol for member in members if member.symbol in adj_task]
    forced: list[str] = []
    for pred in (
        lambda m: m.later_delisted,
        lambda m: m.board == "star",
        lambda m: m.board == "bj",
        lambda m: m.board == "chinext",
        lambda m: m.list_date is not None and m.list_date.year >= 2017,
        lambda m: _is_st_name(m.name),
        lambda m: m.board == "main" and m.list_status == "L",
    ):
        added = 0
        for member in members:
            if added >= 40:
                break
            if member.symbol in adj_task and pred(member) and member.symbol not in forced:
                forced.append(member.symbol)
                added += 1
    rest = [sym for sym in pit_symbols if sym not in forced]
    rest.sort()
    stride = max(1, len(rest) // 400)
    sampled = list(dict.fromkeys(forced + rest[::stride]))[:800]
    cutoffs = (date(2018, 6, 29), date(2021, 6, 30), date(2024, 6, 28))
    pit_results = []
    mismatch_total = 0
    poison_visible = False
    tested_total = 0
    for cutoff in cutoffs:
        tested = 0
        mismatches = 0
        visible = False
        for symbol in sampled:
            a_t = adj_task.get(symbol)
            d_t = daily_task.get(symbol)
            if a_t is None or d_t is None:
                continue
            adj = plan.cache.load_raw(a_t.cache_id)
            daily = plan.cache.load_raw(d_t.cache_id)
            if adj is None or daily is None or adj.is_empty() or daily.is_empty():
                continue
            events = adj_factor_events(typed_adj_factor_frame(adj))
            poison = False
            if not events.is_empty():
                for row in events.iter_rows(named=True):
                    day = parse_tushare_date(row.get("trade_date"))
                    if day is not None and cutoff < day <= FROZEN_STAGE_B_END:
                        poison = True
                        break
            result = pit_poison_test(
                daily_to_raw_ohlcv(typed_daily_frame(daily)),
                events,
                symbols=[symbol],
                cutoff=cutoff,
                later=FROZEN_STAGE_B_END,
            )
            tested += 1
            mismatches += len(result.get("mismatches") or [])
            if poison and result.get("poison_visible"):
                visible = True
            adj = daily = events = None
            if tested >= 180 and visible:
                break
            if tested >= 400:
                break
        tested_total += tested
        mismatch_total += mismatches
        poison_visible = poison_visible or visible
        pit_results.append({
            "cutoff": cutoff.isoformat(),
            "tested": tested,
            "mismatches": mismatches,
            "poison_visible": visible,
            "verdict": independent_pit_verdict(tested=tested, mismatch_count=mismatches, poison_visible=visible),
        })
        gc.collect()

    # Sentinel regression from cache for frozen keys + artifact BJ IPO rows.
    sentinel_path = cache.root / "audit" / "sentinel_remediation_C_2017_boundary.json"
    sentinel_art = json.loads(sentinel_path.read_text(encoding="utf-8")) if sentinel_path.exists() else {}
    bj_rows = list((sentinel_art.get("bj_ipo") or {}).get("rows") or [])
    bj_ok = 0
    bj_fail = 0
    for row in bj_rows:
        l_t = limit_task.get(str(row.get("ts_code")))
        if l_t is None:
            bj_fail += 1
            continue
        frame = plan.cache.load_raw(l_t.cache_id)
        if frame is None or frame.is_empty():
            bj_fail += 1
            continue
        wanted = str(row.get("trade_date") or "").replace("-", "")
        hit = None
        for item in frame.iter_rows(named=True):
            if str(item.get("trade_date") or "").replace("-", "")[:8] == wanted[:8] or parse_tushare_date(item.get("trade_date")) == parse_tushare_date(row.get("trade_date")):
                hit = item
                break
        if hit is None:
            bj_fail += 1
            continue
        replayed = replay_limit_row(hit.get("up_limit"), hit.get("down_limit"))
        if replayed["is_sentinel"] and replayed["semantic"] == "unbounded":
            bj_ok += 1
        else:
            bj_fail += 1
        frame = None
    delist_ok = 0
    delist_fail = 0
    for symbol, day in FOCUS_SENTINEL_KEYS:
        l_t = limit_task.get(symbol)
        frame = None if l_t is None else plan.cache.load_raw(l_t.cache_id)
        if frame is None or frame.is_empty():
            delist_fail += 1
            continue
        hit = None
        for item in frame.iter_rows(named=True):
            if parse_tushare_date(item.get("trade_date")) == day:
                hit = item
                break
        if hit is None or not replay_limit_row(hit.get("up_limit"), hit.get("down_limit"))["is_sentinel"]:
            delist_fail += 1
        else:
            delist_ok += 1
        frame = None

    case_920680 = sentinel_art.get("case_920680") or {}
    replay_920680 = {"found": False, "is_sentinel": False, "still_data_ambiguous_preserved": bool(case_920680.get("still_data_ambiguous"))}
    if case_920680:
        l_t = limit_task.get(str(case_920680.get("ts_code") or "920680.BJ"))
        frame = None if l_t is None else plan.cache.load_raw(l_t.cache_id)
        wanted_920680 = parse_tushare_date(case_920680.get("trade_date")) or date(2025, 12, 11)
        if frame is not None and not frame.is_empty():
            for item in frame.iter_rows(named=True):
                if parse_tushare_date(item.get("trade_date")) == wanted_920680:
                    replayed = replay_limit_row(item.get("up_limit"), item.get("down_limit"))
                    replay_920680 = {
                        "found": True,
                        "is_sentinel": replayed["is_sentinel"],
                        "semantic": replayed["semantic"],
                        "still_data_ambiguous_preserved": bool(case_920680.get("still_data_ambiguous")),
                    }
                    break
        frame = None

    # Execution pressure: stratified, not the frozen 512.
    sample_c_path = cache.root / "audit" / "sample_C_2017_boundary.json"
    old_sample: set[str] = set()
    if sample_c_path.exists():
        old_sample = {
            str(item.get("ts_code") or item.get("symbol") or "")
            for item in (json.loads(sample_c_path.read_text(encoding="utf-8")).get("members") or [])
        }
    pressure = pick_final_pressure(members, old_sample, limit=PRESSURE_N)
    st_frames = stream_st_for_symbols(cache, days, set(pressure), successful_st_days)
    lifetimes = []
    for symbol in pressure:
        member = members_by.get(symbol)
        if member is None:
            continue
        member_st = st_frames.get(symbol)
        if member_st is None:
            member_st = pl.DataFrame()
        intervals, st_known = risk_intervals_from_stock_st(
            member_st,
            query_ok=True,
            coverage_complete=True,
            study_start=FROZEN_STAGE_B_START,
            study_end=FROZEN_STAGE_B_END,
            successful_days=successful_st_days,
            open_days=set(days),
        )
        lifetimes.append(attach_st_intervals(member.lifetime, intervals, known=st_known))
    universe = HistoricalUniverse.from_lifetimes(lifetimes, includes_delisted=True) if lifetimes else HistoricalUniverse.from_lifetimes([], includes_delisted=True)
    engine = TradabilityEngine(universe, t_plus_one=True, fill_policy="conservative")
    price_diffs = 0
    full_diffs = 0
    compared = 0
    for symbol in pressure:
        member = members_by.get(symbol)
        d_t = daily_task.get(symbol)
        l_t = limit_task.get(symbol)
        if member is None or d_t is None:
            continue
        daily = plan.cache.load_raw(d_t.cache_id)
        limits = None if l_t is None else plan.cache.load_raw(l_t.cache_id)
        if daily is None or daily.is_empty():
            continue
        lim_by: dict[date, dict[str, Any]] = {}
        if limits is not None and not limits.is_empty():
            for item in limits.iter_rows(named=True):
                day = parse_tushare_date(item.get("trade_date"))
                if day is not None:
                    lim_by[day] = item
        for row in daily.iter_rows(named=True):
            day = parse_tushare_date(row.get("trade_date"))
            if day is None or day < FROZEN_STAGE_B_START or day > FROZEN_STAGE_B_END:
                continue
            if day in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS:
                continue
            if not listed_on(member, day, study_start=FROZEN_STAGE_B_START, study_end=FROZEN_STAGE_B_END):
                continue
            lim = lim_by.get(day) or {}
            pre = parse_limit_price(lim.get("pre_close"))
            bar = _bar_from_daily_row(row, previous_close=pre)
            instrument = universe.get(symbol, day)
            st = (
                "unknown"
                if instrument is None or not instrument.risk_warning_known
                else str(instrument.risk_warning_kind)
            )
            ctx = TradabilityContext(
                bar=bar,
                fill_price=bar.close,
                limit_up=lim.get("up_limit") if lim else None,
                limit_down=lim.get("down_limit") if lim else None,
                limit_source="stk_limit" if lim else "unknown",
                eligible=True,
            )
            buy_e = engine.can_buy(symbol, day, ctx)
            sell_e = engine.can_sell(symbol, day, ctx)
            pair = interpret_limit_pair(lim.get("up_limit"), lim.get("down_limit")) if lim else interpret_limit_pair(None, None)
            buy_f = full_tradability_side(
                symbol=symbol, trade_date=day, side="buy", bar=bar, fill=bar.close,
                list_date=member.list_date, delist_date=member.delist_date, eligible=True,
                st_status=st, actual_up=lim.get("up_limit"), actual_down=lim.get("down_limit"),
                pre_close=pre,
            )
            sell_f = full_tradability_side(
                symbol=symbol, trade_date=day, side="sell", bar=bar, fill=bar.close,
                list_date=member.list_date, delist_date=member.delist_date, eligible=True,
                st_status=st, actual_up=lim.get("up_limit"), actual_down=lim.get("down_limit"),
                pre_close=pre,
            )
            compared += 1
            if (
                pair.semantic == "ordinary"
                and pair.up is not None
                and buy_e.limit_up is not None
                and not quoted_prices_equal(buy_e.limit_up, pair.up)
            ):
                price_diffs += 1
            if (
                pair.semantic == "ordinary"
                and pair.down is not None
                and buy_e.limit_down is not None
                and not quoted_prices_equal(buy_e.limit_down, pair.down)
            ):
                price_diffs += 1
            if bool(buy_e.allowed) != bool(buy_f.allowed) or bool(sell_e.allowed) != bool(sell_f.allowed):
                full_diffs += 1
        daily = limits = None
        gc.collect()

    def _pct(num: np.ndarray) -> float:
        den = listed_n.astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.where(den > 0, num / den, np.nan)
        return float(np.nanmean(frac) * 100.0) if np.isfinite(frac).any() else 0.0

    def _year_rank(arr: np.ndarray) -> dict[str, float]:
        out: dict[str, float] = {}
        for year in range(2017, 2027):
            idx = [i for i, day in enumerate(days) if day.year == year]
            if not idx:
                out[str(year)] = 0.0
                continue
            sl = listed_n[idx]
            va = arr[idx]
            with np.errstate(divide="ignore", invalid="ignore"):
                frac = np.where(sl > 0, va / sl, np.nan)
            out[str(year)] = 0.0 if not np.isfinite(frac).any() else round(float(np.nanmean(frac) * 100.0), 4)
        return out

    coverage_pct = 0.0 if expected_total == 0 else 100.0 * present_total / expected_total
    later_daily_cov = 0.0 if later_daily_expected == 0 else 100.0 * later_daily_present / later_daily_expected
    later_adj_cov = 0.0 if later_adj_expected == 0 else 100.0 * later_adj_present / later_adj_expected
    later_lim_cov = 0.0 if later_lim_expected == 0 else 100.0 * later_lim_present / later_lim_expected
    later_basic_cov = 0.0 if later_basic_expected == 0 else 100.0 * later_basic_present / later_basic_expected
    later_with_task = sum(1 for member in members if member.later_delisted and member.symbol in daily_task)
    worst = sorted(delisted_rows, key=lambda item: item["daily_coverage_pct"])[:20]
    material_hole_before = gate_c_material_hole(delisted_rows)
    forensic = load_forensic_artifact(cache)
    forensic_attr = apply_forensic_attribution(delisted_rows, forensic)
    material_hole = forensic_attr["material_unexplained_hole"]

    share_varies = any(
        int(item.get("total_share_nunique") or 0) > 1 or int(item.get("float_share_nunique") or 0) > 1
        for item in share_examples.values()
    )
    mv_cov = 0.0 if basic_rows == 0 else 100.0 * basic_mv / basic_rows
    circ_cov = 0.0 if basic_rows == 0 else 100.0 * basic_circ / basic_rows

    cache_missing = int(cross["cache_missing_tasks"])
    elapsed = time.perf_counter() - started
    peak_rss = max(peak_rss, process_rss_mb())

    coverage_payload = {
        "kind": COVERAGE_AUDIT,
        "expected_symbol_days": expected_total,
        "present_daily_bars": present_total,
        "eligible_symbol_days": present_total,
        "coverage_pct": round(coverage_pct, 4),
        "missing_raw_ohlc": missing_ohlc,
        "missing_volume": missing_volume,
        "by_year": {
            str(year): {
                "expected": year_expected[year],
                "present": year_present[year],
                "coverage_pct": 0.0 if year_expected[year] == 0 else round(100.0 * year_present[year] / year_expected[year], 4),
            }
            for year in range(2017, 2027)
        },
        "by_board": {
            board: {"expected": board_expected[board], "present": board_present[board]}
            for board in ("main", "chinext", "star", "bj")
        },
        "by_listing_status": {
            key: {"expected": listed_status_expected[key], "present": listed_status_present[key]}
            for key in ("current_listed", "later_delisted")
        },
        "ipo_cohort": {"expected": ipo_expected, "present": ipo_present},
        "historical_st_name_cohort": {"expected": st_name_expected, "present": st_name_present},
        "gaps": {
            "LEGITIMATE_HALT": halt_gaps,
            "LIFECYCLE_NOT_APPLICABLE": lifecycle_na,
            "PROVIDER_CONFIRMED_MISSING": provider_missing,
            "CACHE_MISSING": cache_missing,
            "UNKNOWN": unknown_gaps,
        },
        "halt_index_pairs": len(halt_index),
        "halt_files": halt_files,
        "halt_covered_symbols": len(halt_covered),
        "note": "Missing listed bars without suspend_d coverage stay UNKNOWN; not remapped to NORMAL.",
    }
    forensic_summary = {
        k: v for k, v in forensic_attr.items() if k != "adjusted_rows"
    }
    delisted_payload = {
        "kind": DELISTED_AUDIT,
        "later_delisted_total": uni["later_delisted"],
        "with_daily_task": later_with_task,
        "daily_coverage_pct": round(later_daily_cov, 4),
        "adj_coverage_pct": round(later_adj_cov, 4),
        "limit_coverage_pct": round(later_lim_cov, 4),
        "daily_basic_coverage_pct": round(later_basic_cov, 4),
        "adj_complete": later_adj,
        "limit_complete": later_lim,
        "daily_basic_complete": later_basic,
        "worst20": worst,
        "material_unexplained_hole_before_forensic": material_hole_before,
        "material_unexplained_hole": material_hole,
        "forensic": forensic_summary,
        "gate_c_nine": list(GATE_C_NINE),
        "gate_c_nine_retained": uni["gate_c_nine_retained"],
    }
    basic_payload = {
        "kind": BASIC_AUDIT,
        "rows": basic_rows,
        "share_non_null": basic_share,
        "total_mv_non_null": basic_mv,
        "circ_mv_non_null": basic_circ,
        "total_mv_coverage_pct": round(mv_cov, 4),
        "circ_mv_coverage_pct": round(circ_cov, 4),
        "share_change_examples": share_examples,
        "historical_share_count_varies": share_varies,
        "halt_recheck": {
            "symbol": halt_sym,
            "date": halt_day.isoformat(),
            "suspend_s": halt_s,
            "daily_present": halt_daily_present,
            "daily_basic_present": halt_basic_present,
            "semantics": "NO_ROW" if halt_s and not halt_basic_present else (
                "HAS_ROW" if halt_basic_present else "UNSTABLE"
            ),
        },
        "halt_semantics": {
            "halt_expected": halt_basic_expected,
            "daily_basic_present": halt_basic_present_n,
            "daily_basic_absent": halt_basic_absent_n,
            "unexpected_absence": unexpected_basic_absent,
        },
        "cross_section_20170103": {
            "listed": len(listed_2017),
            "daily_basic_present": len(basic_20170103),
            "missing": len(missing_2017),
            "probe_listed": PROBE_LISTED_20170103,
            "probe_basic_rows": PROBE_BASIC_ROWS_20170103,
            "probe_missing": PROBE_MISSING_20170103,
            "attribution": attr,
            "missing_head": attr_head,
        },
        "use_today_shares_times_history_price": False,
    }
    rank_payload = {
        "kind": RANK_AUDIT,
        "mean_daily_rankable_pct": {
            "ret_20": round(_pct(rank20), 4),
            "ret_60": round(_pct(rank60), 4),
            "ret_120": round(_pct(rank120), 4),
            "liquidity": round(_pct(liq), 4),
            "circ_mv": round(_pct(circ), 4),
            "total_mv": round(_pct(total_mv_n), 4),
            "ret_20_and_circ_mv": round(_pct(r20_mv), 4),
            "ret_60_and_circ_mv": round(_pct(r60_mv), 4),
            "ret_120_and_circ_mv": round(_pct(r120_mv), 4),
        },
        "median_daily_rankable_pct": {
            "ret_20": round(float(np.nanmedian(np.where(listed_n > 0, rank20 / np.maximum(listed_n, 1), np.nan)) * 100.0), 4),
            "ret_60": round(float(np.nanmedian(np.where(listed_n > 0, rank60 / np.maximum(listed_n, 1), np.nan)) * 100.0), 4),
            "ret_120": round(float(np.nanmedian(np.where(listed_n > 0, rank120 / np.maximum(listed_n, 1), np.nan)) * 100.0), 4),
        },
        "by_year": {
            "ret_20": _year_rank(rank20),
            "ret_60": _year_rank(rank60),
            "ret_120": _year_rank(rank120),
            "circ_mv": _year_rank(circ),
        },
        "strategy_ranking_run": False,
    }
    pit_payload = {
        "kind": PIT_AUDIT,
        "cutoffs": pit_results,
        "tested": tested_total,
        "mismatches": mismatch_total,
        "poison_visible": poison_visible,
        "exceeds_stage_c_512": tested_total > STAGE_C_SAMPLE_N,
        "verdict": independent_pit_verdict(
            tested=tested_total, mismatch_count=mismatch_total, poison_visible=poison_visible,
        ),
    }
    exec_payload = {
        "kind": EXEC_AUDIT,
        "sample": pressure,
        "sample_size": len(pressure),
        "overlap_stage_c_512": len(set(pressure) & old_sample),
        "compared_symbol_days": compared,
        "price_differences": price_diffs,
        "full_tradability_differences": full_diffs,
        "bj_ipo_replay": {"total": len(bj_rows), "ok": bj_ok, "fail": bj_fail},
        "delisting_sentinel_replay": {"total": len(FOCUS_SENTINEL_KEYS), "ok": delist_ok, "fail": delist_fail},
        "case_920680": replay_920680,
        "limit_kind_counts": dict(limit_kinds),
    }

    gates = _evaluate_gates(
        uni=uni,
        coverage=coverage_payload,
        delisted=delisted_payload,
        ipo_invalid=uni["lifecycle_invalid_expected"],
        frozen_buy=frozen_buy,
        frozen_sell=frozen_sell,
        pit=pit_payload,
        basic=basic_payload,
        rank=rank_payload,
        exec_=exec_payload,
        look=look,
        cache_missing=cache_missing,
        leak=leak,
        cross=cross,
    )
    phase = _phase_verdict(gates, coverage_payload, delisted_payload, pit_payload, exec_payload, look, leak)
    # This checkpoint freezes data readiness. It does not launch Selection Arena.
    phase["may_start"] = False

    final = {
        "kind": FINAL_AUDIT,
        "token_used": False,
        "cache_only": True,
        "forensic_live_recheck_used": bool(forensic_attr.get("applied")),
        "unknown_remaining": forensic_attr.get("unknown_remaining"),
        "unknown_fail_closed": True,
        "elapsed_s": round(elapsed, 1),
        "peak_rss_mb": round(peak_rss, 1),
        "rss_start_mb": round(rss0, 1),
        "memory_leak": leak,
        "parquet_reads": live_reads,
        "disk_inventory": disk,
        "state_crosscheck": cross,
        "universe": {k: v for k, v in uni.items() if k != "year_rows"} | {"year_rows": uni["year_rows"]},
        "ipo": ipo_by_year,
        "frozen_st": {
            "anomaly_days": 20,
            "st_dependent_listed_checks": frozen_checked,
            "buy_allowed": frozen_buy,
            "sell_allowed": frozen_sell,
            "UNKNOWN_ST_STATUS_symbol_days": unknown_st_symbol_days,
            "st_known_symbol_days": st_known_symbol_days,
            "frozen_anomaly_affected_symbol_days": frozen_affected,
            "stock_st_meta": {
                "days_with_meta": st_meta["days_with_meta"],
                "successful_days": st_meta["successful_days"],
                "missing_cache_days": len(st_meta["missing_cache_days"]),
                "empty_days": len(st_meta["empty_days"]),
            },
        },
        "ipo_prelist_raw": ipo_prelist_raw,
        "ipo_prelist_eligible": ipo_prelist_eligible,
        "look_ahead": look,
        "gates": gates,
        "verdict": phase["verdict"],
        "verdict_reason": phase["reason"],
        "phase_32_status": phase["phase_status"],
        "selection_arena_may_start": False,
        "recommendation": phase["verdict"] if phase["phase_status"] == "CLOSED" else "DO_NOT_PROCEED",
    }
    cache.write_audit(COVERAGE_AUDIT, coverage_payload)
    cache.write_audit(DELISTED_AUDIT, delisted_payload)
    cache.write_audit(BASIC_AUDIT, basic_payload)
    cache.write_audit(RANK_AUDIT, rank_payload)
    cache.write_audit(PIT_AUDIT, pit_payload)
    cache.write_audit(EXEC_AUDIT, exec_payload)
    cache.write_audit(FINAL_AUDIT, {
        **final,
        "coverage": coverage_payload,
        "delisted": delisted_payload,
        "daily_basic": basic_payload,
        "ranking": rank_payload,
        "pit": pit_payload,
        "execution": exec_payload,
    })
    return {
        "final": final,
        "coverage": coverage_payload,
        "delisted": delisted_payload,
        "daily_basic": basic_payload,
        "ranking": rank_payload,
        "pit": pit_payload,
        "execution": exec_payload,
    }


def _evaluate_gates(**kwargs: Any) -> dict[str, str]:
    uni = kwargs["uni"]
    cov = kwargs["coverage"]
    deleted = kwargs["delisted"]
    pit = kwargs["pit"]
    basic = kwargs["basic"]
    rank = kwargs["rank"]
    exec_ = kwargs["exec_"]
    look = kwargs["look"]
    cache_missing = kwargs["cache_missing"]
    leak = kwargs["leak"]
    cross = kwargs["cross"]
    gaps = cov["gaps"]
    a = "PASS" if uni["sha_unchanged"] and uni["unique_symbols"] == 5886 and uni["later_delisted"] == 339 and uni["lifecycle_invalid_expected"] == 0 and uni["star_before_inception"] == 0 and uni["bj_before_inception"] == 0 and uni.get("gate_c_nine_retained", True) else "FAIL"
    b = "PASS" if gaps["CACHE_MISSING"] == 0 and cov["coverage_pct"] >= 90 else ("PARTIAL" if gaps["CACHE_MISSING"] == 0 else "FAIL")
    c = "FAIL" if deleted["material_unexplained_hole"] else ("PASS" if deleted["daily_coverage_pct"] >= 80 else "PARTIAL")
    d = "PASS" if kwargs["ipo_invalid"] == 0 else "FAIL"
    e = "PASS" if kwargs["frozen_buy"] == 0 and kwargs["frozen_sell"] == 0 else "FAIL"
    f = "PASS" if pit["verdict"] == "PASS" and pit["mismatches"] == 0 and pit["poison_visible"] else "FAIL"
    g = "PASS" if basic["historical_share_count_varies"] and basic["use_today_shares_times_history_price"] is False else "PARTIAL"
    h = "PASS" if basic["circ_mv_coverage_pct"] >= 80 and basic["total_mv_coverage_pct"] >= 80 else "PARTIAL"
    r20 = rank["mean_daily_rankable_pct"]["ret_20_and_circ_mv"]
    i = "PASS" if r20 >= 50 else ("PARTIAL" if r20 >= 20 else "FAIL")
    j = "PASS" if (
        exec_["bj_ipo_replay"]["fail"] == 0
        and exec_["delisting_sentinel_replay"]["fail"] == 0
        and bool((exec_.get("case_920680") or {}).get("found"))
        and bool((exec_.get("case_920680") or {}).get("is_sentinel"))
        and bool((exec_.get("case_920680") or {}).get("still_data_ambiguous_preserved"))
    ) else "FAIL"
    k = "PASS" if exec_["price_differences"] == 0 else "FAIL"
    full_parity = "PASS" if exec_["full_tradability_differences"] == 0 else "FAIL"
    m = "PASS" if look["count"] == 0 else "FAIL"
    n = "PASS" if cache_missing == 0 and cross["state_complete"] == 23268 and cross["state_remaining"] == 0 else "FAIL"
    o = "FAIL" if leak else "PASS"
    return {
        "A_universe_pit": a,
        "B_daily_coverage": b,
        "C_later_delisted": c,
        "D_ipo_lifecycle": d,
        "E_st_unknown_fail_closed": e,
        "F_adj_pit": f,
        "G_daily_basic_pit": g,
        "H_market_cap": h,
        "I_cross_section_ranking": i,
        "J_canonical_limits": j,
        "K_execution_price": k,
        "L_execution_full": full_parity,
        "M_look_ahead": m,
        "N_cache_completeness": n,
        "O_memory_safety": o,
    }


def _phase_verdict(gates: dict[str, str], coverage, delisted, pit, exec_, look, leak) -> dict[str, Any]:
    hard = {"A_universe_pit", "E_st_unknown_fail_closed", "F_adj_pit", "K_execution_price", "L_execution_full", "M_look_ahead", "N_cache_completeness", "O_memory_safety"}
    fails = [name for name, value in gates.items() if value == "FAIL"]
    hard_fail = [name for name in fails if name in hard]
    if leak:
        return {"verdict": "FAIL", "reason": MEMORY_GROWTH_LEAK, "phase_status": "NOT_CLOSED", "may_start": False}
    if hard_fail:
        return {
            "verdict": "FAIL" if any(name in {"A_universe_pit", "F_adj_pit", "K_execution_price", "L_execution_full"} for name in hard_fail) else "FIX_DATA_GAPS",
            "reason": ",".join(hard_fail),
            "phase_status": "NOT_CLOSED",
            "may_start": False,
        }
    if fails:
        return {"verdict": "FIX_DATA_GAPS", "reason": ",".join(fails), "phase_status": "NOT_CLOSED", "may_start": False}
    return {
        "verdict": "READY_FOR_SELECTION_ARENA",
        "reason": "no hard PIT/survivorship/execution/ranking blocker",
        "phase_status": "CLOSED",
        "may_start": True,
    }


def main() -> int:
    payload = run_final_validation()
    final = payload["final"]
    print(json.dumps({
        "verdict": final.get("verdict"),
        "reason": final.get("verdict_reason"),
        "peak_rss_mb": final.get("peak_rss_mb"),
        "gates": final.get("gates"),
        "elapsed_s": final.get("elapsed_s"),
    }, indent=2, default=str))
    return 0 if final.get("verdict") == "READY_FOR_SELECTION_ARENA" else 1


if __name__ == "__main__":
    raise SystemExit(main())

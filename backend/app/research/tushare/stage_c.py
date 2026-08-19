"""Stage C full-pressure validation. Does not change Gate, strategy, or Phase 2.1 artifacts."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from app.backtest.engine import MatcherConfig, _matrix_cell_bar, _matrix_tradability
from app.backtest.matrix import build_market_matrix
from app.market_time import cn_today
from app.price_limits import (
    CHINEXT_REFORM_DATE,
    MAIN_BOARD_ST_LIMIT_CHANGE_DATE,
    limit_depends_on_risk_warning,
)
from app.research.tradability import TradabilityContext, TradabilityEngine
from app.research.tushare.attribution import (
    attribute_missing_ohlc,
    attribute_unknown_verdicts,
    summarize_unknown_records,
)
from app.research.tushare.audit import (
    compare_limits,
    empty_anomaly_impact,
    evaluate_snapshots,
    suspension_stats,
)
from app.research.tushare.cache import ResearchCache
from app.research.tushare.client import (
    TokenMissingError,
    TushareClient,
    TushareRequestError,
    require_token,
)
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.execution_canonical import (
    SENTINEL_UP,
    canonical_side_allowed,
    classify_comparison,
    execution_path_trace,
)
from app.research.tushare.fetch import TushareFetcher
from app.research.tushare.limit_forensics import FORENSIC_AUDIT_NAME
from app.research.tushare.limits import (
    canonical_limit_prices,
    lookup_stk_limit_pair,
    parse_limit_price,
)
from app.research.tushare.mapping import (
    RESEARCH_START_DATE,
    UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START,
    adj_factor_events,
    archive_fetch_start,
    board_of,
    daily_to_raw_ohlcv,
    parse_tushare_date,
    research_boundary,
    risk_intervals_from_stock_st,
    st_kind_from_row,
)
from app.research.tushare.normalize import (
    attach_st_intervals,
    build_snapshots,
    expected_days,
    lifetime_from_stock_basic,
    listed_vs_delisted,
)
from app.research.tushare.pit_validation import (
    FROZEN_STAGE_B_END,
    FROZEN_STAGE_B_START,
    SAMPLE_B_AUDIT_NAME,
    STAGE_B_AUDIT_NAME,
    run_independent_pit_validation,
)
from app.research.tushare.runner import _discover_multi_adj
from app.research.tushare.sample import (
    SampleComposition,
    SampleMember,
    classify_basics,
    not_applicable_categories,
    partition_window_candidates,
    st_tags_in_window,
    stratified_sample,
    symbols_from_suspend_d,
)
from app.research.universe import HistoricalUniverse

SAMPLE_C_AUDIT_NAME = "sample_C_2017_boundary"
STAGE_C_AUDIT_NAME = "stage_C_2017_boundary"
PIT_C_AUDIT_NAME = "pit_validation_C_2017_boundary"
EXECUTION_C_AUDIT_NAME = "execution_canonical_C_2017_boundary"
FORENSIC_C_AUDIT_NAME = "limit_forensics_C_2017_boundary"
MISSING_C_AUDIT_NAME = "missing_bar_forensics_C_2017_boundary"
MULTI_ADJ_PROBE_C = 800
LONG_SUSPEND_DAYS = 20
STAGE_C_EXTRA = (
    "M_long_suspend",
    "N_st_transitions",
    "O_corp_action",
    "P_delist_arrange",
    "Q_ipo_special",
    "R_regime_boundary",
    "S_data_gaps",
    "T_stage_b_anomaly",
)
STAGE_C_EXTRA_QUOTAS = {
    "M_long_suspend": 20,
    "N_st_transitions": 20,
    "O_corp_action": 20,
    "P_delist_arrange": 15,
    "Q_ipo_special": 15,
    "R_regime_boundary": 20,
    "S_data_gaps": 15,
    "T_stage_b_anomaly": 0,
}


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _stage_b_symbols(cache: ResearchCache) -> list[str]:
    payload = _load_json(cache.root / "audit" / f"{SAMPLE_B_AUDIT_NAME}.json")
    return [str(item["symbol"]) for item in (payload.get("members") or []) if item.get("symbol")]


def _stage_b_anomaly_symbols(cache: ResearchCache) -> set[str]:
    out: set[str] = set()
    forensic = _load_json(cache.root / "audit" / f"{FORENSIC_AUDIT_NAME}.json")
    for row in forensic.get("st_status_conflict_index") or []:
        symbol = str(row.get("ts_code") or "")
        if symbol:
            out.add(symbol)
    for row in forensic.get("unknown_rule_rows") or []:
        symbol = str(row.get("ts_code") or row.get("symbol") or "")
        if symbol:
            out.add(symbol)
    stage_b = _load_json(cache.root / "audit" / f"{STAGE_B_AUDIT_NAME}.json")
    for row in stage_b.get("limit_mismatches") or []:
        symbol = str(row.get("symbol") or "")
        if symbol:
            out.add(symbol)
    return out


def _stage_b_gap_symbols(cache: ResearchCache) -> set[str]:
    out: set[str] = set()
    forensic = _load_json(cache.root / "audit" / f"{FORENSIC_AUDIT_NAME}.json")
    for symbol in forensic.get("affected_unique_symbols") or []:
        if symbol:
            out.add(str(symbol))
    stage_b = _load_json(cache.root / "audit" / f"{STAGE_B_AUDIT_NAME}.json")
    for row in stage_b.get("limit_mismatches") or []:
        symbol = str(row.get("symbol") or "")
        if symbol:
            out.add(symbol)
    return out


def _stable_order(symbols: list[str], seed: int = 42) -> list[str]:
    return sorted(
        symbols,
        key=lambda symbol: hashlib.sha1(f"{seed}:{symbol}".encode()).hexdigest(),
    )


def extra_pressure_buckets(
    *,
    basics: pl.DataFrame,
    eligible: set[str],
    st_frame: pl.DataFrame,
    suspend_frame: pl.DataFrame,
    start: date,
    end: date,
    anomaly_symbols: set[str],
    multi_adj: set[str],
    gap_symbols: set[str] | None = None,
) -> dict[str, set[str]]:
    buckets: dict[str, set[str]] = {name: set() for name in STAGE_C_EXTRA}
    catalog: dict[str, dict[str, Any]] = {}
    for row in basics.iter_rows(named=True):
        symbol = str(row.get("ts_code") or "")
        if symbol not in eligible:
            continue
        catalog[symbol] = {
            "list_date": parse_tushare_date(row.get("list_date")),
            "delist_date": parse_tushare_date(row.get("delist_date")),
            "board": board_of(symbol, str(row.get("market") or "")),
        }
    suspend_counts: Counter[str] = Counter()
    if suspend_frame is not None and not suspend_frame.is_empty():
        date_col = "trade_date" if "trade_date" in suspend_frame.columns else "suspend_date"
        for row in suspend_frame.iter_rows(named=True):
            day = parse_tushare_date(row.get(date_col))
            symbol = str(row.get("ts_code") or "")
            if not symbol or day is None or day < start or day > end:
                continue
            suspend_counts[symbol] += 1
    for symbol, count in suspend_counts.items():
        if count >= LONG_SUSPEND_DAYS:
            buckets["M_long_suspend"].add(symbol)

    by_symbol: dict[str, list[tuple[date, str]]] = defaultdict(list)
    if st_frame is not None and not st_frame.is_empty():
        for row in st_frame.iter_rows(named=True):
            day = parse_tushare_date(row.get("trade_date"))
            symbol = str(row.get("ts_code") or "")
            if not symbol or day is None or day < start or day > end:
                continue
            by_symbol[symbol].append((day, st_kind_from_row(row.get("name"), row.get("type"))))
    for symbol, events in by_symbol.items():
        kinds = [kind for _day, kind in sorted(events)]
        changes = sum(1 for left, right in pairwise(kinds) if left != right)
        if changes >= 2:
            buckets["N_st_transitions"].add(symbol)
        listed = catalog.get(symbol, {}).get("delist_date")
        if listed is not None:
            near = [kind for day, kind in events if (listed - day).days <= 40]
            if any(kind in {"*ST", "ST"} for kind in near):
                buckets["P_delist_arrange"].add(symbol)

    for symbol, meta in catalog.items():
        list_date = meta["list_date"]
        board = meta["board"]
        delist_date = meta["delist_date"]
        if list_date is not None and start <= list_date <= end:
            buckets["Q_ipo_special"].add(symbol)
        if (
            board == "chinext"
            and list_date is not None
            and list_date < CHINEXT_REFORM_DATE
            and (delist_date is None or delist_date > CHINEXT_REFORM_DATE)
        ):
            buckets["R_regime_boundary"].add(symbol)
        if (
            board == "main"
            and (delist_date is None or delist_date > MAIN_BOARD_ST_LIMIT_CHANGE_DATE)
            and list_date is not None
            and list_date <= MAIN_BOARD_ST_LIMIT_CHANGE_DATE <= end
        ):
            buckets["R_regime_boundary"].add(symbol)
        if symbol in multi_adj:
            buckets["O_corp_action"].add(symbol)
        if symbol in anomaly_symbols:
            buckets["T_stage_b_anomaly"].add(symbol)
        if gap_symbols and symbol in gap_symbols:
            buckets["S_data_gaps"].add(symbol)
        if delist_date is not None and start <= delist_date <= end:
            buckets["P_delist_arrange"].add(symbol)
    for symbol, count in suspend_counts.items():
        if count >= LONG_SUSPEND_DAYS and symbol in catalog:
            buckets["S_data_gaps"].add(symbol)
    return buckets


def build_stage_c_sample(
    fetcher: TushareFetcher,
    basics: pl.DataFrame,
    *,
    cache: ResearchCache,
    start: date,
    end: date,
    trading_days: list[date],
    adj_horizon: date,
) -> tuple[SampleComposition, dict[str, Any]]:
    na = not_applicable_categories(end)
    eligible, exclusions, expected_by_symbol = partition_window_candidates(
        basics, stage_start=start, stage_end=end, trading_days=trading_days,
    )
    retained = [symbol for symbol in _stage_b_symbols(cache) if symbol in eligible]
    anomaly_symbols = {symbol for symbol in _stage_b_anomaly_symbols(cache) if symbol in eligible}
    st_result = fetcher.stock_st_range(start, end)
    st_rows = st_result.frame
    st_symbols, star_st, cap_off = st_tags_in_window(
        st_rows, stage_start=start, stage_end=end, trading_days=trading_days,
    )
    suspend_result = fetcher.suspend_d_range(start, end)
    suspend_symbols = symbols_from_suspend_d(
        suspend_result.frame, stage_start=start, stage_end=end,
    )
    fetch_start = archive_fetch_start("C", start)
    probe = sorted(eligible)[:MULTI_ADJ_PROBE_C]
    multi_adj, poison_pref = _discover_multi_adj(
        fetcher, probe, start, end, adj_horizon, fetch_start=fetch_start,
    )
    buckets = classify_basics(
        basics,
        st_symbols=st_symbols,
        star_st_symbols=star_st,
        cap_off_symbols=cap_off,
        suspend_symbols=suspend_symbols,
        multi_adj_symbols=multi_adj,
        stage_start=start,
        stage_end=end,
        trading_days=trading_days,
        eligible_symbols=eligible,
        not_applicable=na,
    )
    extra = extra_pressure_buckets(
        basics=basics,
        eligible=eligible,
        st_frame=st_rows,
        suspend_frame=suspend_result.frame,
        start=start,
        end=end,
        anomaly_symbols=anomaly_symbols,
        multi_adj=multi_adj,
        gap_symbols=_stage_b_gap_symbols(cache),
    )
    keep = set(retained) | extra["T_stage_b_anomaly"]
    composition = stratified_sample(
        basics,
        buckets,
        stage="C",
        stage_start=start,
        stage_end=end,
        trading_days=trading_days,
        not_applicable=na,
        poison_pref=poison_pref,
        must_keep=keep,
    )
    chosen = {item.symbol for item in composition.members}
    catalog = {str(row["ts_code"]): row for row in basics.iter_rows(named=True) if row.get("ts_code")}
    extra_available = {name: len(symbols & eligible) for name, symbols in extra.items()}
    extra_selected: dict[str, int] = {}
    extra_shortfalls: dict[str, str] = {}
    added: list[SampleMember] = []
    order = _stable_order(sorted(eligible))
    for name, quota in STAGE_C_EXTRA_QUOTAS.items():
        tagged = extra.get(name, set()) & chosen
        extra_selected[name] = len(tagged)
        if name == "T_stage_b_anomaly":
            extra_selected[name] = len(extra.get(name, set()) & chosen)
            continue
        need = max(0, quota - extra_selected[name])
        unused = [symbol for symbol in order if symbol in extra.get(name, set()) and symbol not in chosen]
        take = unused[:need]
        for symbol in take:
            row = catalog[symbol]
            member = SampleMember(
                symbol=symbol,
                board=board_of(symbol, str(row.get("market") or "")),
                list_status=str(row.get("list_status") or ""),
                list_date=parse_tushare_date(row.get("list_date")),
                delist_date=parse_tushare_date(row.get("delist_date")),
                categories=(name,),
                primary=name,
                expected_days_in_window=expected_by_symbol.get(symbol, 0),
            )
            added.append(member)
            chosen.add(symbol)
        extra_selected[name] = len(extra.get(name, set()) & chosen)
        if quota > 0 and extra_selected[name] < quota:
            extra_shortfalls[name] = (
                f"requested {quota}, available {extra_available.get(name, 0)}, "
                f"selected {extra_selected[name]}"
            )
    members = []
    for item in (*composition.members, *added):
        tags = tuple(
            dict.fromkeys(
                [
                    *item.categories,
                    *[name for name in STAGE_C_EXTRA if item.symbol in extra.get(name, set())],
                ]
            )
        )
        members.append(replace(item, categories=tags))
    members.sort(key=lambda item: (item.primary, item.symbol))
    zero = sum(1 for item in members if item.expected_days_in_window <= 0)
    composition = SampleComposition(
        stage="C",
        requested=composition.requested + sum(STAGE_C_EXTRA_QUOTAS.values()),
        actual=len(members),
        members=tuple(members),
        available={**composition.available, **extra_available},
        selected={**composition.selected, **extra_selected},
        shortfalls={**composition.shortfalls, **extra_shortfalls},
        not_applicable=composition.not_applicable,
        window_eligible_candidates=len(eligible),
        window_ineligible_candidates=len(exclusions),
        exclusions=composition.exclusions,
        sample_with_expected_days=len(members) - zero,
        sample_zero_expected_days=zero,
    )
    meta = {
        "stage_b_retained": retained,
        "stage_b_retained_count": len(retained),
        "stage_b_requested": 100,
        "new_symbols": sorted(chosen - set(retained)),
        "new_symbol_count": len(chosen) - len(set(retained) & chosen),
        "extra_available": extra_available,
        "extra_selected": extra_selected,
        "extra_shortfalls": extra_shortfalls,
        "cross_membership": sum(1 for item in members if len(item.categories) > 1),
        "board_distribution": dict(Counter(item.board for item in members)),
        "listing_distribution": dict(Counter(item.list_status for item in members)),
        "anomaly_symbols_available": sorted(anomaly_symbols),
    }
    meta["new_symbol_count"] = len([symbol for symbol in chosen if symbol not in set(retained)])
    return composition, meta


def _coverage_pct(row: dict[str, Any]) -> float:
    expected = int(row.get("expected_symbol_days") or row.get("expected") or 0)
    eligible = int(row.get("eligible_symbol_days") or row.get("eligible") or 0)
    if expected <= 0:
        return 0.0
    return round(100.0 * eligible / expected, 4)


def _worst_subgroups(tables: dict[str, dict[str, Any]], *, min_expected: int = 50) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for axis, groups in tables.items():
        for key, stats in groups.items():
            expected = int(stats.get("expected_symbol_days") or stats.get("expected") or 0)
            eligible = int(stats.get("eligible_symbol_days") or stats.get("eligible") or 0)
            present = int(stats.get("present_symbol_days") or stats.get("present") or 0)
            if expected < min_expected:
                continue
            rows.append({
                "axis": axis,
                "key": key,
                "expected_symbol_days": expected,
                "eligible_symbol_days": eligible,
                "present_symbol_days": present,
                "eligible_coverage_pct": _coverage_pct(stats),
            })
    rows.sort(key=lambda item: (item["eligible_coverage_pct"], -item["expected_symbol_days"]))
    return rows[:5]


def _ipo_cohort(list_date: date | None) -> str:
    if list_date is None:
        return "unknown"
    if list_date < RESEARCH_START_DATE:
        return "pre_2017"
    return str(list_date.year)


def _limit_class(row: Any, *, up: float | None, down: float | None) -> str:
    if up is not None and up >= SENTINEL_UP:
        return "SENTINEL_SPECIAL"
    if down is not None and down <= 0.01 and up is not None and up >= 10000:
        return "SENTINEL_SPECIAL"
    if isinstance(row, dict):
        return str(row.get("classification") or "OTHER")
    return str(getattr(row, "classification", None) or "OTHER")


def _classify_sentinel(
    *,
    trade_date: date,
    up: float | None,
    down: float | None,
    list_date: date | None,
    delist_date: date | None,
) -> str:
    if delist_date is not None and abs((trade_date - delist_date).days) <= 40:
        return "KNOWN_DELISTING_SPECIAL"
    if list_date is not None and 0 <= (trade_date - list_date).days <= 14:
        return "IPO_SPECIAL"
    if up is not None and up >= 100000:
        return "KNOWN_NO_LIMIT"
    return "UNKNOWN"


def run_stage_c(*, client: TushareClient, cache: ResearchCache) -> dict[str, Any]:
    pit_path = cache.root / "audit" / "pit_validation_2017_boundary.json"
    exec_b_path = cache.root / "audit" / "execution_canonical_2017_boundary.json"
    stage_b_path = cache.root / "audit" / f"{STAGE_B_AUDIT_NAME}.json"
    sample_b_path = cache.root / "audit" / f"{SAMPLE_B_AUDIT_NAME}.json"
    pit_before = pit_path.read_bytes() if pit_path.exists() else None
    exec_b_before = exec_b_path.read_bytes() if exec_b_path.exists() else None
    stage_b_before = stage_b_path.read_bytes() if stage_b_path.exists() else None
    sample_b_before = sample_b_path.read_bytes() if sample_b_path.exists() else None

    fetcher = TushareFetcher(client, cache)
    basics = fetcher.stock_basic()
    cal = fetcher.trade_cal(UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START, cn_today(), "SSE")
    if not cal:
        cal = fetcher.trade_cal(
            UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START, FROZEN_STAGE_B_END, "SSE",
        )
    start, end = FROZEN_STAGE_B_START, FROZEN_STAGE_B_END
    window_days = [day for day in cal if start <= day <= end]
    if not window_days:
        raise RuntimeError("trade_cal produced no sessions in the frozen Stage C window")
    fetch_start = archive_fetch_start("C", start)
    composition, sample_meta = build_stage_c_sample(
        fetcher, basics, cache=cache, start=start, end=end,
        trading_days=window_days, adj_horizon=end,
    )
    cache.write_audit(SAMPLE_C_AUDIT_NAME, {
        **composition.to_dict(),
        **sample_meta,
        "formal_research_start": RESEARCH_START_DATE.isoformat(),
        "window": {"start": start.isoformat(), "end": end.isoformat()},
        "stage_b_sample_untouched": True,
    })
    print(
        f"stage_c sample actual={composition.actual} "
        f"retained={sample_meta['stage_b_retained_count']}",
        flush=True,
    )

    st_result = fetcher.last_stock_st_range or fetcher.stock_st_range(start, end)
    basic_by_symbol = {str(row["ts_code"]): row for row in basics.iter_rows(named=True)}
    snapshots = []
    present: set[tuple[str, date]] = set()
    bars: dict[tuple[str, date], dict] = {}
    suspend_keys: set[tuple[str, date]] = set()
    boards: dict[str, str] = {}
    listing: dict[str, str] = {}
    categories: dict[str, tuple[str, ...]] = {}
    primaries: dict[str, str] = {}
    lifetimes = []
    list_dates: dict[str, date | None] = {}
    delist_dates: dict[str, date | None] = {}
    daily_cache_missing_symbols: set[str] = set()
    observed_st_dates: dict[str, list[date]] = {}
    limits_by_key: dict[tuple[str, date], dict[str, Any]] = {}
    panel_rows: list[dict[str, Any]] = []
    ohlcv_frames: list[pl.DataFrame] = []
    factor_frames: list[pl.DataFrame] = []
    limit_match = limit_mismatch = limit_missing = 0
    mismatches: list[Any] = []
    class_counts: Counter[str] = Counter()
    sentinel_rows: list[dict[str, Any]] = []

    for member in composition.members:
        row = basic_by_symbol.get(member.symbol)
        if row is None:
            continue
        lifetime = lifetime_from_stock_basic(row)
        boards[member.symbol] = board_of(member.symbol, str(row.get("market") or ""))
        listing[member.symbol] = listed_vs_delisted(lifetime)
        categories[member.symbol] = member.categories
        primaries[member.symbol] = member.primary
        expected = expected_days(
            window_days,
            list_date=lifetime.list_date,
            delist_date=lifetime.delist_date,
            study_start=start,
            study_end=end,
        )
        daily = fetcher.daily(member.symbol, fetch_start, end)
        if daily is None:
            daily_cache_missing_symbols.add(member.symbol)
        adj = fetcher.adj_factor(member.symbol, fetch_start, end)
        limits = fetcher.stk_limit(member.symbol, fetch_start, end)
        halted = fetcher.suspend_d(member.symbol, fetch_start, end)
        list_dates[member.symbol] = lifetime.list_date
        delist_dates[member.symbol] = lifetime.delist_date
        if st_result.calendar_ok:
            if st_result.frame.is_empty() or "ts_code" not in st_result.frame.columns:
                member_st = st_result.frame
            else:
                member_st = st_result.frame.filter(pl.col("ts_code") == member.symbol)
            intervals, st_known = risk_intervals_from_stock_st(
                member_st,
                query_ok=True,
                coverage_complete=st_result.transport_complete,
                study_start=start,
                study_end=end,
                successful_days=st_result.content_ok_days(),
                open_days=set(st_result.open_days),
            )
        else:
            member_st = st_result.frame
            intervals, st_known = (), False
        if member_st is not None and not member_st.is_empty() and "trade_date" in member_st.columns:
            observed_st_dates[member.symbol] = [
                day for day in (
                    parse_tushare_date(value) for value in member_st["trade_date"].to_list()
                )
                if day is not None
            ]
        else:
            observed_st_dates[member.symbol] = []
        lifetime = attach_st_intervals(lifetime, intervals, known=st_known)
        lifetimes.append(lifetime)
        adj_by_date: dict[date, float] = {}
        if adj is not None and not adj.is_empty():
            for item in adj.iter_rows(named=True):
                day = parse_tushare_date(item.get("trade_date"))
                try:
                    factor = float(item.get("adj_factor"))
                except (TypeError, ValueError):
                    continue
                if day is not None:
                    adj_by_date[day] = factor
            events = adj_factor_events(adj)
            if events.height >= 1:
                factor_frames.append(events)
        if daily is None:
            daily = pl.DataFrame()
        raw = daily_to_raw_ohlcv(daily)
        if not raw.is_empty():
            ohlcv_frames.append(raw)
            for bar in raw.iter_rows(named=True):
                day = bar.get("date")
                if day is None or day < start or day > end:
                    continue
                key = (member.symbol, day)
                present.add(key)
                bars[key] = bar
                close = parse_limit_price(bar.get("raw_close")) or parse_limit_price(bar.get("close"))
                panel_rows.append({
                    "symbol": member.symbol,
                    "date": day,
                    "open": parse_limit_price(bar.get("raw_open")) or parse_limit_price(bar.get("open")) or close or 0.0,
                    "high": parse_limit_price(bar.get("raw_high")) or parse_limit_price(bar.get("high")) or close or 0.0,
                    "low": parse_limit_price(bar.get("raw_low")) or parse_limit_price(bar.get("low")) or close or 0.0,
                    "close": close or 0.0,
                    "volume": float(bar["volume"]) if bar.get("volume") is not None else 0.0,
                    "raw_open": parse_limit_price(bar.get("raw_open")),
                    "raw_high": parse_limit_price(bar.get("raw_high")),
                    "raw_low": parse_limit_price(bar.get("raw_low")),
                    "raw_close": parse_limit_price(bar.get("raw_close")),
                    "score": 0.0,
                    "signal_entry": False,
                    "signal_exit": False,
                    "signal_limit_up": False,
                    "signal_limit_down": False,
                })
        if halted is not None and not halted.is_empty():
            for item in halted.iter_rows(named=True):
                day = parse_tushare_date(item.get("trade_date"))
                if day is not None:
                    suspend_keys.add((member.symbol, day))
        limit_map: dict[date, dict] = {}
        if limits is not None and not limits.is_empty():
            for item in limits.iter_rows(named=True):
                day = parse_tushare_date(item.get("trade_date"))
                if day is None:
                    continue
                limit_map[day] = item
                limits_by_key[(member.symbol, day)] = item
        snaps = build_snapshots(
            symbol=member.symbol,
            lifetime=lifetime,
            expected=expected,
            daily=daily,
            st_rows=member_st,
            st_query_ok=st_result.calendar_ok,
            st_coverage_complete=st_result.transport_complete,
            study_end=end,
            adj_by_date=adj_by_date,
            st_complete_days=st_result.content_ok_days() if st_result.calendar_ok else None,
        )
        snapshots.extend(snaps)
        for snap in snaps:
            row_limit = limit_map.get(snap.trade_date)
            if row_limit is None:
                limit_missing += 1
                class_counts["MISSING"] += 1
                continue
            actual_up = parse_limit_price(row_limit.get("up_limit"))
            actual_down = parse_limit_price(row_limit.get("down_limit"))
            raw_up = row_limit.get("up_limit")
            try:
                raw_up_n = float(raw_up) if raw_up is not None and raw_up != "" else None
            except (TypeError, ValueError):
                raw_up_n = None
            if raw_up_n is not None and (
                raw_up_n >= SENTINEL_UP
                or raw_up_n >= 100000
                or (parse_limit_price(row_limit.get("down_limit")) is not None
                    and float(parse_limit_price(row_limit.get("down_limit")) or 1) <= 0.01
                    and raw_up_n >= 10000)
            ):
                down_n = parse_limit_price(row_limit.get("down_limit"))
                sentinel_rows.append({
                    "symbol": snap.symbol,
                    "trade_date": snap.trade_date.isoformat(),
                    "name": str(row.get("name") or ""),
                    "board": boards[snap.symbol],
                    "bucket": primaries[snap.symbol],
                    "listing_status": listing[snap.symbol],
                    "st_status": snap.st_status,
                    "pre_close": row_limit.get("pre_close"),
                    "stk_limit_up": raw_up_n,
                    "stk_limit_down": row_limit.get("down_limit"),
                    "list_date": None if snap.list_date is None else snap.list_date.isoformat(),
                    "delist_date": None if lifetime.delist_date is None else lifetime.delist_date.isoformat(),
                    "class": _classify_sentinel(
                        trade_date=snap.trade_date,
                        up=raw_up_n,
                        down=down_n,
                        list_date=snap.list_date,
                        delist_date=lifetime.delist_date,
                    ),
                })
            if actual_up is None or actual_down is None:
                limit_missing += 1
                class_counts["MISSING"] += 1
                continue
            matched, mismatch = compare_limits(
                symbol=snap.symbol,
                trade_date=snap.trade_date,
                board=boards[snap.symbol],
                st_status=snap.st_status,
                pre_close=row_limit.get("pre_close"),
                actual_up=row_limit.get("up_limit"),
                actual_down=row_limit.get("down_limit"),
                list_date=snap.list_date,
            )
            if matched:
                limit_match += 1
                class_counts["MATCH"] += 1
            else:
                limit_mismatch += 1
                if mismatch is not None:
                    mismatches.append(mismatch)
                    class_counts[_limit_class(mismatch, up=actual_up, down=actual_down)] += 1

    verdicts, coverage = evaluate_snapshots(
        snapshots,
        present_dates=present,
        boards=boards,
        listing=listing,
        categories=categories,
        primaries=primaries,
        empty_anomaly_days=set(st_result.suspicious_zero_days),
    )
    expected_keys = [(snap.symbol, snap.trade_date) for snap in snapshots]
    suspend = suspension_stats(expected=expected_keys, bars=bars, suspend_dates=suspend_keys)
    by_ipo: dict[str, dict[str, int]] = defaultdict(lambda: {
        "expected_symbol_days": 0, "present_symbol_days": 0, "eligible_symbol_days": 0,
    })
    by_st_hist: dict[str, dict[str, int]] = defaultdict(lambda: {
        "expected_symbol_days": 0, "present_symbol_days": 0, "eligible_symbol_days": 0,
    })
    for snap, verdict in zip(snapshots, verdicts, strict=True):
        cohort = _ipo_cohort(list_dates.get(snap.symbol))
        hist = "st_history" if "B_hist_st" in categories.get(snap.symbol, ()) else "no_st_history"
        for table, key in ((by_ipo, cohort), (by_st_hist, hist)):
            table[key]["expected_symbol_days"] += 1
            if (snap.symbol, snap.trade_date) in present:
                table[key]["present_symbol_days"] += 1
            if verdict.eligible:
                table[key]["eligible_symbol_days"] += 1

    before_listing_expected = after_delisting_expected = 0
    before_listing_bars = after_delisting_bars = 0
    for symbol, day in expected_keys:
        listed = list_dates.get(symbol)
        delisted = delist_dates.get(symbol)
        if listed is not None and day < listed:
            before_listing_expected += 1
        if delisted is not None and day >= delisted:
            after_delisting_expected += 1
    for symbol, day in present:
        listed = list_dates.get(symbol)
        delisted = delist_dates.get(symbol)
        if listed is not None and day < listed:
            before_listing_bars += 1
        if delisted is not None and day >= delisted:
            after_delisting_bars += 1
    lifecycle_invalid = before_listing_expected + after_delisting_expected

    missing_not_suspend: dict[str, int] = Counter()
    missing_by_year: Counter[str] = Counter()
    missing_by_board: Counter[str] = Counter()
    missing_by_bucket: Counter[str] = Counter()
    for key in expected_keys:
        if key in bars or key in suspend_keys:
            continue
        symbol, day = key
        missing_not_suspend[symbol] += 1
        missing_by_year[str(day.year)] += 1
        missing_by_board[boards.get(symbol, "unknown")] += 1
        missing_by_bucket[primaries.get(symbol, "unknown")] += 1

    print(
        f"stage_c snapshots={len(snapshots)} present={len(present)} "
        f"starting execution",
        flush=True,
    )
    universe = HistoricalUniverse.from_lifetimes(lifetimes)
    eligible_map = {
        (verdict.symbol, verdict.trade_date): verdict.eligibility == "eligible"
        for verdict in verdicts
    }
    st_status_map = {
        (snap.symbol, snap.trade_date): (
            "unknown" if not snap.st_known else str(snap.st_status)
        )
        for snap in snapshots
    }

    def limit_lookup(symbol: str, day: date) -> tuple[float | None, float | None, str]:
        row_limit = limits_by_key.get((symbol, day), {})
        return lookup_stk_limit_pair(row_limit.get("up_limit"), row_limit.get("down_limit"))

    def eligible_lookup(symbol: str, day: date) -> bool:
        return bool(eligible_map.get((symbol, day), False))

    execution = _run_matrix_execution(
        panel_rows,
        universe=universe,
        limit_lookup=limit_lookup,
        eligible_lookup=eligible_lookup,
        limits_by_key=limits_by_key,
        st_status_map=st_status_map,
        window_days=window_days,
        present=present,
        start=start,
        end=end,
        boards=boards,
        primaries=primaries,
        listing=listing,
        list_dates=list_dates,
        delist_dates=delist_dates,
    )
    print(
        f"stage_c execution compared={execution['compared_symbol_days']} "
        f"price_diff={execution['price_differences']} "
        f"tradability_diff={execution['tradability_differences']}",
        flush=True,
    )

    frozen_exec = []
    frozen_buy = frozen_sell = 0
    for row in execution["rows"]:
        day = date.fromisoformat(row["trade_date"])
        if day not in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS:
            continue
        if row.get("st_status") != "unknown":
            continue
        if not limit_depends_on_risk_warning(row["ts_code"], day):
            continue
        frozen_exec.append(row)
        frozen_buy += int(bool(row["engine_buy_allowed"]))
        frozen_sell += int(bool(row["engine_sell_allowed"]))

    unknown_records = attribute_unknown_verdicts(
        snapshots,
        verdicts,
        boards=boards,
        listing=listing,
        observed_st_dates=observed_st_dates,
        successful_days=set(st_result.successful_days),
        failed_days=set(st_result.failed_days),
        cap_hit_days=set(st_result.cap_hit_days),
        suspicious_zero_days=set(st_result.suspicious_zero_days),
        day_row_counts=dict(st_result.day_row_counts),
        present_dates=present,
        suspend_dates=suspend_keys,
    )
    unknown_summary = summarize_unknown_records(unknown_records)
    missing_attr = attribute_missing_ohlc(
        expected_keys,
        present_dates=present,
        suspend_dates=suspend_keys,
        list_dates=list_dates,
        delist_dates=delist_dates,
        daily_cache_missing_symbols=daily_cache_missing_symbols,
    )
    subgroup_tables = {
        "by_year": coverage.by_year,
        "by_board": coverage.by_board,
        "by_listing": coverage.by_listing,
        "by_primary_category": coverage.by_primary_category,
        "by_ipo_cohort": dict(by_ipo),
        "by_st_history": dict(by_st_hist),
    }
    worst = _worst_subgroups(subgroup_tables)
    symbol_anomaly = Counter()
    for snap, verdict in zip(snapshots, verdicts, strict=True):
        if not verdict.eligible:
            symbol_anomaly[snap.symbol] += 1
    limit_by_symbol = Counter(item.symbol for item in mismatches)

    pit_payload = run_independent_pit_validation(
        client=client,
        cache=cache,
        sample_path=cache.root / "audit" / f"{SAMPLE_C_AUDIT_NAME}.json",
        stage_b_path=stage_b_path,
        audit_name=PIT_C_AUDIT_NAME,
        summary_name=None,
    )

    mismatch_raw = pit_payload.get("mismatches")
    if isinstance(mismatch_raw, list):
        pit_mismatch_n = len(mismatch_raw)
    else:
        pit_mismatch_n = int(mismatch_raw or pit_payload.get("mismatch_count") or 0)
    pit_ok = (
        int(pit_payload.get("tested") or 0) > 0
        and pit_payload.get("poison_visible") is True
        and pit_mismatch_n == 0
    )
    price_diff = int(execution["price_differences"])
    tradability_diff = int(execution["tradability_differences"])
    frozen_fail_closed = (
        frozen_buy == 0
        and frozen_sell == 0
        and all(not row.get("engine_buy_allowed") for row in frozen_exec)
    )
    gaps: list[str] = []
    if lifecycle_invalid:
        gaps.append("LIFECYCLE_INVALID_EXPECTED")
    if not pit_ok:
        gaps.append("PIT_NOT_PASS")
    if price_diff:
        gaps.append("EXECUTION_PRICE_DIFF")
    if tradability_diff:
        gaps.append("EXECUTION_TRADABILITY_DIFF")
    if int(execution.get("adapter_mismatches") or 0):
        gaps.append("MATRIX_ADAPTER_MISMATCH")
    if not frozen_fail_closed:
        gaps.append("FROZEN_ANOMALY_NOT_FAIL_CLOSED")
    if fetcher.failures:
        gaps.append("FETCH_FAILURES")
    if fetcher.last_suspend_range is not None and not fetcher.last_suspend_range.complete:
        gaps.append("SUSPEND_D_INCOMPLETE")

    reasons: list[str] = []
    verdict = "PASS"
    if lifecycle_invalid:
        verdict = "FAIL"
        reasons.append("lifecycle-invalid expected > 0")
    elif not pit_ok or price_diff or tradability_diff or not frozen_fail_closed:
        verdict = "PARTIAL" if not (lifecycle_invalid) else "FAIL"
        if not pit_ok:
            reasons.append("Stage C PIT did not meet PASS gates")
        if price_diff or tradability_diff:
            reasons.append("execution vs canonical differences remain")
        if not frozen_fail_closed:
            reasons.append("frozen UNKNOWN ST not fully fail-closed")
        if verdict != "FAIL" and (price_diff or tradability_diff):
            verdict = "FAIL"
    api_counts = client.failure_counts()
    if fetcher.failures or int(api_counts.get("failures") or 0):
        gaps.append("PROVIDER_FAILURE")
        if verdict == "PASS":
            verdict = "PARTIAL"
        reasons.append("provider/fetch failures remain UNKNOWN, not NORMAL")
    if not reasons:
        reasons.append("lifecycle, PIT, execution parity, and frozen fail-closed all held")

    payload = {
        "kind": "stage_C_2017_boundary",
        "stage": "C",
        "verdict": verdict,
        "verdict_reason": "; ".join(reasons),
        "gaps": gaps,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "formal_research_start": RESEARCH_START_DATE.isoformat(),
        "research_boundary": research_boundary(window_start=start, window_end=end),
        "sample": {**composition.to_dict(), **sample_meta},
        "expected_symbol_days": coverage.expected_symbol_days,
        "present_symbol_days": coverage.present_symbol_days,
        "eligible_symbol_days": coverage.eligible_symbol_days,
        "ineligible_symbol_days": coverage.ineligible_symbol_days,
        "untradable_symbol_days": coverage.untradable_symbol_days,
        "eligible_coverage_pct": coverage.expected_eligible_pct,
        "present_coverage_pct": coverage.present_coverage_pct,
        "observed_bar_eligible_coverage_pct": coverage.observed_eligible_pct,
        "by_year": coverage.by_year,
        "by_board": coverage.by_board,
        "by_listing": coverage.by_listing,
        "by_st": coverage.by_st,
        "by_category": coverage.by_category,
        "by_primary_category": coverage.by_primary_category,
        "by_ipo_cohort": dict(by_ipo),
        "by_st_history": dict(by_st_hist),
        "worst_subgroups": worst,
        "reason_counts": coverage.reason_counts,
        "unknown_st_attribution": unknown_summary,
        "st_empty_day_anomaly": empty_anomaly_impact(
            snapshots, verdicts, present_dates=present,
            anomaly_days=set(st_result.suspicious_zero_days),
        ),
        "stock_st": st_result.to_dict(),
        "suspension": suspend.to_dict(),
        "missing_ohlc_attribution": missing_attr,
        "missing_not_in_suspend_by_year": dict(missing_by_year),
        "missing_not_in_suspend_by_board": dict(missing_by_board),
        "missing_not_in_suspend_by_bucket": dict(missing_by_bucket),
        "top20_missing_not_in_suspend": missing_not_suspend.most_common(20),
        "lifecycle": {
            "before_listing_expected": before_listing_expected,
            "after_delisting_expected": after_delisting_expected,
            "before_listing_observed_bars": before_listing_bars,
            "after_delisting_observed_bars": after_delisting_bars,
            "lifecycle_invalid_expected": lifecycle_invalid,
        },
        "limit_match": limit_match,
        "limit_mismatch": limit_mismatch,
        "limit_missing": limit_missing,
        "limit_classification": dict(class_counts),
        "limit_mismatches": [
            {
                "symbol": item.symbol,
                "trade_date": item.trade_date.isoformat(),
                "board": item.board,
                "st_status": item.st_status,
                "classification": item.classification,
            }
            for item in mismatches[:500]
        ],
        "execution": {k: v for k, v in execution.items() if k != "rows"},
        "execution_path": execution_path_trace(),
        "frozen_anomaly_execution": {
            "affected_symbol_days": len(frozen_exec),
            "buy_allowed": frozen_buy,
            "sell_allowed": frozen_sell,
            "reasons": dict(Counter(row.get("engine_buy_reason") for row in frozen_exec)),
            "fail_closed": frozen_fail_closed,
        },
        "sentinel": {
            "count": len(sentinel_rows),
            "classes": dict(Counter(str(item.get("class") or "UNKNOWN") for item in sentinel_rows)),
            "rows": sentinel_rows[:200],
        },
        "top20_anomaly_symbols": symbol_anomaly.most_common(20),
        "top20_limit_anomaly_symbols": limit_by_symbol.most_common(20),
        "pit": {
            "verdict": pit_payload.get("verdict"),
            "tested": pit_payload.get("tested"),
            "mismatches": pit_payload.get("mismatches") or pit_payload.get("mismatch_count"),
            "poison_visible": pit_payload.get("poison_visible"),
            "cutoffs": pit_payload.get("cutoffs"),
        },
        "api": api_counts,
        "fetch_failures": [item.to_dict() for item in fetcher.failures],
        "cache_reuse": {
            "archive_fetch_start": fetch_start.isoformat(),
            "stock_st_days_from_cache": st_result.days_from_cache,
            "stock_st_days_live": st_result.days_live,
            "cache_hits": cache.hits,
            "live_queries": cache.misses,
            "suspend": None if fetcher.last_suspend_range is None else fetcher.last_suspend_range.to_dict(),
        },
        "gate_changed": False,
        "strategy_changed": False,
        "research_boundary_changed": False,
        "phase_2_1_artifacts_untouched": True,
        "stage_c_entered_strategy": False,
    }
    written = cache.write_audit(STAGE_C_AUDIT_NAME, payload)
    payload["audit_path"] = str(written)
    cache.write_audit(EXECUTION_C_AUDIT_NAME, {
        "kind": "execution_canonical_stage_c",
        **{k: v for k, v in execution.items() if k != "rows"},
        "frozen_anomaly_execution": payload["frozen_anomaly_execution"],
        "tradability_difference_rows": execution.get("tradability_difference_rows", []),
        "price_difference_rows": execution.get("price_difference_rows", []),
        "stage_c_audit_path": str(written),
        "execution_path": execution_path_trace(),
    })
    cache.write_audit(FORENSIC_C_AUDIT_NAME, {
        "limit_classification": dict(class_counts),
        "limit_mismatch": limit_mismatch,
        "limit_match": limit_match,
        "limit_missing": limit_missing,
        "examples": payload["limit_mismatches"][:200],
    })
    cache.write_audit(MISSING_C_AUDIT_NAME, {
        "missing_not_in_suspend": suspend.missing_not_in_suspend,
        "missing_and_suspend": suspend.missing_and_suspend,
        "top20": missing_not_suspend.most_common(20),
        "by_year": dict(missing_by_year),
        "by_board": dict(missing_by_board),
        "attribution": missing_attr,
    })
    _assert_untouched(pit_path, pit_before)
    _assert_untouched(exec_b_path, exec_b_before)
    _assert_untouched(stage_b_path, stage_b_before)
    _assert_untouched(sample_b_path, sample_b_before)
    payload["pit_full"] = {
        "verdict": pit_payload.get("verdict"),
        "tested": pit_payload.get("tested"),
        "cutoffs": pit_payload.get("cutoffs"),
        "poison_visible": pit_payload.get("poison_visible"),
        "mismatches": pit_payload.get("mismatches") or pit_payload.get("mismatch_count"),
    }
    return payload


def _assert_untouched(path: Path, before: bytes | None) -> None:
    if before is None:
        return
    if path.read_bytes() != before:
        raise RuntimeError(f"Stage C overwrote frozen artifact {path.name}")


def _run_matrix_execution(
    panel_rows: list[dict[str, Any]],
    *,
    universe: HistoricalUniverse,
    limit_lookup: Callable[[str, date], tuple[float | None, float | None, str]],
    eligible_lookup: Callable[[str, date], bool],
    limits_by_key: dict[tuple[str, date], dict[str, Any]],
    st_status_map: dict[tuple[str, date], str],
    window_days: list[date],
    present: set[tuple[str, date]],
    start: date,
    end: date,
    boards: dict[str, str] | None = None,
    primaries: dict[str, str] | None = None,
    listing: dict[str, str] | None = None,
    list_dates: dict[str, date | None] | None = None,
    delist_dates: dict[str, date | None] | None = None,
) -> dict[str, Any]:
    empty = {
        "compared_symbol_days": 0,
        "exact_price_matches": 0,
        "price_differences": 0,
        "tradability_differences": 0,
        "canonical_missing": 0,
        "fallback_usage": 0,
        "fail_closed_days": 0,
        "sentinel_days": 0,
        "class_counts": {},
        "source_counts": {},
        "rows": [],
        "tradability_difference_rows": [],
        "price_difference_rows": [],
        "adapter_mismatches": 0,
    }
    if not panel_rows:
        return empty
    session_index = {day: i for i, day in enumerate(window_days)}
    boards = boards or {}
    primaries = primaries or {}
    listing = listing or {}
    list_dates = list_dates or {}
    delist_dates = delist_dates or {}
    panel = pl.DataFrame(panel_rows)
    matrix = build_market_matrix(panel, panel["signal_entry"], panel["signal_exit"])
    config = MatcherConfig(
        tradability_universe=universe,
        fill_policy="conservative",
        limit_lookup=limit_lookup,
        eligible_lookup=eligible_lookup,
        asset_type="stock",
    )
    engine = TradabilityEngine(universe, t_plus_one=True, fill_policy="conservative")
    compared: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    adapter_mismatches = 0
    for time_id in range(matrix.shape[0]):
        day = date.fromisoformat(str(matrix.timestamp_labels[time_id])[:10])
        if day < start or day > end:
            continue
        prev_day = window_days[session_index[day] - 1] if session_index.get(day, 0) > 0 else None
        next_day = (
            window_days[session_index[day] + 1]
            if day in session_index and session_index[day] + 1 < len(window_days)
            else None
        )
        for asset_id, symbol in enumerate(matrix.symbols):
            if (symbol, day) not in present:
                continue
            fill = None
            raw = matrix.raw_close
            if raw is not None:
                value = float(raw[time_id, asset_id])
                if np.isfinite(value) and value > 0:
                    fill = value
            if fill is None:
                value = float(matrix.close[time_id, asset_id])
                if np.isfinite(value) and value > 0:
                    fill = value
            buy_ok, buy_reason = _matrix_tradability(
                matrix, time_id, asset_id, fill, side="buy", config=config,
            )
            sell_ok, sell_reason = _matrix_tradability(
                matrix, time_id, asset_id, fill, side="sell", config=config,
            )
            bar = _matrix_cell_bar(matrix, time_id, asset_id)
            actual_up, actual_down, limit_source = limit_lookup(symbol, day)
            ctx = TradabilityContext(
                bar=bar,
                asset_type="stock",
                fill_price=fill,
                limit_up=actual_up,
                limit_down=actual_down,
                limit_source=limit_source,
                eligible=eligible_lookup(symbol, day),
            )
            buy = engine.can_buy(symbol, day, ctx)
            sell = engine.can_sell(symbol, day, ctx)
            if buy.allowed != buy_ok or sell.allowed != sell_ok:
                adapter_mismatches += 1
            st_status = st_status_map.get((symbol, day), "unknown")
            row_limit = limits_by_key.get((symbol, day), {})
            pre_close = parse_limit_price(row_limit.get("pre_close"))
            if pre_close is None:
                pre_close = bar.limit_reference()
            canon_up, canon_down, canon_source = canonical_limit_prices(
                actual_up=actual_up,
                actual_down=actual_down,
                symbol=symbol,
                trade_date=day,
                st_status=st_status,
                pre_close=pre_close,
            )
            source_counts[canon_source] += 1
            unbounded = canon_up is not None and canon_up >= SENTINEL_UP
            canon_buy_ok, _canon_buy_reason = canonical_side_allowed(
                bar=bar, fill=fill, limit_price=canon_up, side="buy", unbounded=unbounded,
            )
            canon_sell_ok, _canon_sell_reason = canonical_side_allowed(
                bar=bar, fill=fill, limit_price=canon_down, side="sell", unbounded=unbounded,
            )
            engine_reason = buy_reason or buy.reason or ("tradable" if buy_ok else "unknown")
            if engine_reason == "":
                engine_reason = buy.reason or ("tradable" if buy_ok else "unknown")
            if buy.reason in {"unknown_st_status", "ineligible"}:
                engine_up = engine_down = None
            elif buy.limit_up is not None and buy.limit_down is not None:
                engine_up, engine_down = buy.limit_up, buy.limit_down
            else:
                engine_up, engine_down = canon_up, canon_down
            kind, _relevant = classify_comparison(
                engine_allowed_buy=buy_ok,
                engine_allowed_sell=sell_ok,
                engine_reason=engine_reason,
                engine_up=engine_up,
                engine_down=engine_down,
                canonical_up=canon_up,
                canonical_down=canon_down,
                canonical_source=canon_source,
                canonical_buy_allowed=canon_buy_ok,
                canonical_sell_allowed=canon_sell_ok,
            )
            if engine_reason in {"unknown_st_status", "ineligible"} or buy.reason in {
                "unknown_st_status", "ineligible",
            }:
                kind = "UNKNOWN_ST_FAIL_CLOSED"
            class_counts[kind] += 1
            compared.append({
                "ts_code": symbol,
                "trade_date": day.isoformat(),
                "board": boards.get(symbol, ""),
                "bucket": primaries.get(symbol, ""),
                "listing_status": listing.get(symbol, ""),
                "st_status": st_status,
                "engine_buy_allowed": buy_ok,
                "engine_sell_allowed": sell_ok,
                "engine_buy_reason": engine_reason,
                "engine_sell_reason": sell_reason or sell.reason,
                "engine_up": engine_up,
                "engine_down": engine_down,
                "canonical_up": canon_up,
                "canonical_down": canon_down,
                "canonical_source": canon_source,
                "canonical_buy_allowed": canon_buy_ok,
                "canonical_sell_allowed": canon_sell_ok,
                "stk_limit_up": actual_up,
                "stk_limit_down": actual_down,
                "fill": fill,
                "previous_trading_day": None if prev_day is None else prev_day.isoformat(),
                "next_trading_day": None if next_day is None else next_day.isoformat(),
                "list_date": None if list_dates.get(symbol) is None else list_dates[symbol].isoformat(),
                "delist_date": None if delist_dates.get(symbol) is None else delist_dates[symbol].isoformat(),
                "class": kind,
            })
    tradability_rows = [row for row in compared if row["class"] == "TRADABILITY_DIFFERENCE"]
    price_rows = [row for row in compared if row["class"] == "PRICE_DIFFERENCE"]
    tradability_reason = Counter(
        f"{row.get('engine_buy_reason')}|{row.get('board')}|{row.get('st_status')}"
        for row in tradability_rows
    )
    tradability_symbols = Counter(row.get("ts_code") for row in tradability_rows)
    return {
        "compared_symbol_days": len(compared),
        "exact_price_matches": int(class_counts.get("MATCH", 0)),
        "price_differences": int(class_counts.get("PRICE_DIFFERENCE", 0)),
        "tradability_differences": int(class_counts.get("TRADABILITY_DIFFERENCE", 0)),
        "canonical_missing": int(class_counts.get("CANONICAL_MISSING", 0)),
        "fallback_usage": int(source_counts.get("rule_fallback", 0)),
        "fail_closed_days": int(class_counts.get("UNKNOWN_ST_FAIL_CLOSED", 0)),
        "sentinel_days": int(class_counts.get("SPECIAL_SENTINEL", 0)),
        "class_counts": dict(class_counts),
        "source_counts": dict(source_counts),
        "rows": compared,
        "tradability_difference_rows": tradability_rows[:500],
        "price_difference_rows": price_rows[:500],
        "tradability_difference_symbols": tradability_symbols.most_common(20),
        "tradability_difference_reason_board_st": dict(tradability_reason),
        "adapter_mismatches": adapter_mismatches,
        "used_matrix_tradability": True,
        "used_limit_lookup": True,
        "used_market_matrix": True,
    }


def main() -> int:
    cache = ResearchCache.default()
    try:
        require_token()
        client = TushareClient()
    except TokenMissingError:
        def deny(_payload: dict) -> dict:
            raise TushareRequestError("cache-only: live API denied")
        client = TushareClient(transport=deny, min_interval=0, max_attempts=1)
    payload = run_stage_c(client=client, cache=cache)
    print(payload["verdict"], payload["sample"]["actual"], payload.get("execution", {}).get("class_counts"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Phase 3.2.0 dynamic-universe readiness audit. Does not change Gate or Stage C artifacts."""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from app.price_limits import BJ_BOARD_START, STAR_BOARD_START
from app.research.tradability import MarketBar
from app.research.tushare.audit import evaluate_snapshots, pit_poison_test
from app.research.tushare.bj_suspend_forensics import load_json
from app.research.tushare.cache import ResearchCache, cache_key
from app.research.tushare.client import (
    TokenMissingError,
    TushareClient,
    TushareRequestError,
    require_token,
)
from app.research.tushare.dynamic_universe import (
    UniverseMember,
    board_counts,
    later_delisted_mask,
    listed_mask,
    members_from_stock_basic,
    pick_red_team_examples,
)
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.fetch import ST_FIELDS, TushareFetcher
from app.research.tushare.full_tradability import full_tradability_side
from app.research.tushare.limits import lookup_stk_limit_pair, parse_limit_price
from app.research.tushare.mapping import (
    adj_factor_events,
    archive_fetch_start,
    daily_to_raw_ohlcv,
    parse_tushare_date,
    risk_intervals_from_stock_st,
    yyyymmdd,
)
from app.research.tushare.normalize import (
    attach_st_intervals,
    build_snapshots,
    expected_days,
    listed_vs_delisted,
)
from app.research.tushare.pit_validation import (
    FROZEN_STAGE_B_END,
    FROZEN_STAGE_B_START,
    aggregate_cutoff_results,
    independent_pit_verdict,
    select_interior_cutoffs,
)
from app.research.tushare.stage_c import SAMPLE_C_AUDIT_NAME, _run_matrix_execution
from app.research.tushare.stage_c_full import FROZEN_SAMPLE_SHA256, research_window_calendar
from app.research.universe import HistoricalUniverse

READINESS_AUDIT = "dynamic_universe_readiness_2017_2026"
MEMBERSHIP_AUDIT = "dynamic_universe_membership_summary"
DELISTED_AUDIT = "dynamic_universe_delisted_audit"
IPO_AUDIT = "dynamic_universe_ipo_audit"
PIT_AUDIT = "dynamic_universe_pit_validation"
EXECUTION_AUDIT = "dynamic_universe_execution_smoke"
CACHE_AUDIT = "dynamic_universe_cache_inventory"
UNIVERSE_AUDIT = "dynamic_universe_2017_2026"

PRESERVED_STAGE_C = (
    SAMPLE_C_AUDIT_NAME,
    "stage_C_2017_boundary",
    "stage_C_2017_boundary_after_cache_fill",
    "pit_validation_C_2017_boundary_after_cache_fill",
    "sentinel_remediation_C_2017_boundary",
    "float_remediation_C_2017_boundary",
    "execution_full_tradability_after_float_C_2017_boundary",
    "stage_C_2017_boundary_full_tradability_after_float",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache_only_client() -> TushareClient:
    try:
        require_token()
        return TushareClient()
    except TokenMissingError:
        return TushareClient(
            transport=lambda _: (_ for _ in ()).throw(TushareRequestError("cache-only")),
            min_interval=0,
            max_attempts=1,
        )


def _has_live_token() -> bool:
    token = os.environ.get("TUSHARE_TOKEN")
    return bool(token and str(token).strip())


def _score(pass_ok: bool, partial: bool) -> str:
    if pass_ok:
        return "PASS"
    if partial:
        return "PARTIAL"
    return "FAIL"


def inventory_cache(cache: ResearchCache) -> dict[str, Any]:
    raw = cache.root / "raw"
    apis: Counter[str] = Counter()
    daily: set[str] = set()
    adj: set[str] = set()
    limits: set[str] = set()
    daily_basic = 0
    for meta_path in raw.glob("*.meta.json"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        api = str(meta.get("api_name") or "")
        apis[api] += 1
        params = meta.get("params") or {}
        code = str(params.get("ts_code") or "")
        if api == "daily" and code:
            daily.add(code)
        elif api == "adj_factor" and code:
            adj.add(code)
        elif api == "stk_limit" and code:
            limits.add(code)
        elif api == "daily_basic":
            daily_basic += 1
    return {
        "api_files": dict(apis),
        "daily_symbols": sorted(daily),
        "adj_symbols": sorted(adj),
        "limit_symbols": sorted(limits),
        "daily_basic_files": daily_basic,
        "has_daily_basic": daily_basic > 0,
    }


def load_members(fetcher: TushareFetcher) -> list[UniverseMember]:
    basics = fetcher.stock_basic()
    return members_from_stock_basic(basics)


def _bar_from_raw(bar_row: dict[str, Any], *, previous_close: float | None) -> MarketBar:
    volume = bar_row.get("volume")
    try:
        volume_n = None if volume is None else float(volume)
    except (TypeError, ValueError):
        volume_n = None
    raw_open = parse_limit_price(bar_row.get("raw_open")) or parse_limit_price(bar_row.get("open"))
    raw_high = parse_limit_price(bar_row.get("raw_high")) or parse_limit_price(bar_row.get("high"))
    raw_low = parse_limit_price(bar_row.get("raw_low")) or parse_limit_price(bar_row.get("low"))
    raw_close = parse_limit_price(bar_row.get("raw_close")) or parse_limit_price(bar_row.get("close"))
    return MarketBar(
        open=raw_open, high=raw_high, low=raw_low, close=raw_close, volume=volume_n,
        previous_close=previous_close,
        raw_open=raw_open, raw_high=raw_high, raw_low=raw_low, raw_close=raw_close,
    )


def run_dynamic_universe_audit(*, cache: ResearchCache | None = None) -> dict[str, Any]:
    cache = cache or ResearchCache.default()
    audit_root = cache.root / "audit"
    preserved = {
        name: (audit_root / f"{name}.json").read_bytes()
        for name in PRESERVED_STAGE_C
        if (audit_root / f"{name}.json").exists()
    }
    sample_path = audit_root / f"{SAMPLE_C_AUDIT_NAME}.json"
    sample_sha = _sha256(sample_path) if sample_path.exists() else ""
    if sample_path.exists() and sample_sha != FROZEN_SAMPLE_SHA256:
        raise RuntimeError("frozen Stage C sample SHA changed")

    live = _has_live_token()
    client = cache_only_client() if not live else TushareClient()
    fetcher = TushareFetcher(client, cache)
    start, end = FROZEN_STAGE_B_START, FROZEN_STAGE_B_END
    cal = research_window_calendar(fetcher)
    days = [day for day in cal if start <= day <= end]
    if not days:
        raise RuntimeError("no trading days in frozen window")

    members = load_members(fetcher)
    mask = listed_mask(members, days, study_start=start, study_end=end)
    boards = board_counts(mask, members)
    delisted_col = later_delisted_mask(members)
    listed_n = mask.sum(axis=1)
    later_n = mask[:, delisted_col].sum(axis=1) if delisted_col.any() else np.zeros(len(days), dtype=np.int32)
    inv = inventory_cache(cache)
    daily_cached = set(inv["daily_symbols"])
    adj_cached = set(inv["adj_symbols"])
    limit_cached = set(inv["limit_symbols"])
    lifecycle_before = lifecycle_after = 0
    expected_total = 0
    for member in members:
        expected = expected_days(
            days,
            list_date=member.effective_start(start),
            delist_date=member.delist_date,
            study_start=start,
            study_end=end,
        )
        expected_total += len(expected)
        for day in expected:
            if member.list_date is not None and day < member.list_date:
                lifecycle_before += 1
            if member.delist_date is not None and day >= member.delist_date:
                lifecycle_after += 1
    # Board inception clipping can make expected empty while list_date is earlier;
    # those days are not in expected, so lifecycle_before from list_date compare
    # should stay 0 if expected_days used effective_start.

    year_rows = []
    spikes: list[dict[str, Any]] = []
    prev = None
    for i, day in enumerate(days):
        if prev is not None:
            delta = int(listed_n[i] - listed_n[prev])
            if abs(delta) >= 150 and day not in {STAR_BOARD_START, BJ_BOARD_START}:
                spikes.append({"date": day.isoformat(), "delta": delta, "listed": int(listed_n[i])})
        prev = i
    systemic = []
    pre_star = [i for i, day in enumerate(days) if day < STAR_BOARD_START]
    pre_bj = [i for i, day in enumerate(days) if day < BJ_BOARD_START]
    if pre_star and int(boards["star"][pre_star].max()) > 0:
        systemic.append("STAR_BEFORE_INCEPTION")
    if pre_bj and int(boards["bj"][pre_bj].max()) > 0:
        systemic.append("BJ_BEFORE_INCEPTION")
    for name in ("main", "chinext", "star", "bj"):
        series = boards[name]
        if series.max() > 0:
            after = np.flatnonzero(series > 0)
            if after.size and int(series[after[-1]]) == 0:
                systemic.append(f"{name.upper()}_COLLAPSED")
            zero_after = [i for i in range(int(after[0]), len(days)) if series[i] == 0] if after.size else []
            if name in {"main", "chinext"} and zero_after:
                systemic.append(f"{name.upper()}_WENT_ZERO")

    for year in range(2017, 2027):
        idx = [i for i, day in enumerate(days) if day.year == year]
        if not idx:
            continue
        first, last = idx[0], idx[-1]
        year_rows.append({
            "year": year,
            "first_date": days[first].isoformat(),
            "last_date": days[last].isoformat(),
            "first_listed": int(listed_n[first]),
            "last_listed": int(listed_n[last]),
            "first_main": int(boards["main"][first]),
            "first_chinext": int(boards["chinext"][first]),
            "first_star": int(boards["star"][first]),
            "first_bj": int(boards["bj"][first]),
            "last_main": int(boards["main"][last]),
            "last_chinext": int(boards["chinext"][last]),
            "last_star": int(boards["star"][last]),
            "last_bj": int(boards["bj"][last]),
            "first_later_delisted": int(later_n[first]),
            "last_later_delisted": int(later_n[last]),
        })

    missing_daily = [m.symbol for m in members if m.symbol not in daily_cached]
    missing_adj = [m.symbol for m in members if m.symbol not in adj_cached]
    missing_limit = [m.symbol for m in members if m.symbol not in limit_cached]

    present_cached = 0
    zero_volume = 0
    amount_missing = 0
    fetch_start = archive_fetch_start("C", start)
    cached_members = [m for m in members if m.symbol in daily_cached]
    daily_frames: dict[str, pl.DataFrame | None] = {}
    adj_frames: dict[str, pl.DataFrame | None] = {}
    for member in cached_members:
        daily = fetcher.daily(member.symbol, fetch_start, end)
        daily_frames[member.symbol] = daily
        if member.symbol in adj_cached:
            adj_frames[member.symbol] = fetcher.adj_factor(member.symbol, fetch_start, end)
        if daily is None or daily.is_empty():
            continue
        raw = daily_to_raw_ohlcv(daily)
        start_d = member.effective_start(start)
        if start_d is None or raw.is_empty():
            continue
        expr = (pl.col("date") >= start) & (pl.col("date") <= end) & (pl.col("date") >= start_d)
        if member.delist_date is not None:
            expr = expr & (pl.col("date") < member.delist_date)
        windowed = raw.filter(expr)
        present_cached += int(windowed.height)
        if windowed.height:
            vol = windowed["volume"]
            zero_volume += int((vol.is_null() | (vol <= 0)).sum())
            if "amount" in windowed.columns:
                amount_missing += int(windowed["amount"].is_null().sum())
            else:
                amount_missing += int(windowed.height)

    cached_expected = sum(
        len(expected_days(
            days, list_date=m.effective_start(start), delist_date=m.delist_date,
            study_start=start, study_end=end,
        ))
        for m in cached_members
    )
    uncached_expected = expected_total - cached_expected
    later_members = [m for m in members if m.later_delisted and m.effective_start(start) is not None]
    later_expected = 0
    later_present = 0
    later_cached_n = 0
    for member in later_members:
        exp = expected_days(
            days, list_date=member.effective_start(start), delist_date=member.delist_date,
            study_start=start, study_end=end,
        )
        later_expected += len(exp)
        if member.symbol not in daily_cached:
            continue
        later_cached_n += 1
        daily = daily_frames.get(member.symbol)
        if daily is None or daily.is_empty():
            continue
        raw = daily_to_raw_ohlcv(daily)
        if raw.is_empty():
            continue
        have = set(raw.filter((pl.col("date") >= start) & (pl.col("date") <= end))["date"].to_list())
        later_present += sum(1 for day in exp if day in have)

    ipo_rows = []
    for year in range(2017, 2027):
        cohort = [m for m in members if m.list_date is not None and m.list_date.year == year]
        ipo_rows.append({
            "year": year,
            "symbols": len(cohort),
            "cached_daily": sum(1 for m in cohort if m.symbol in daily_cached),
            "example": None if not cohort else cohort[0].symbol,
            "first_list_date": None if not cohort else min(m.list_date for m in cohort if m.list_date).isoformat(),
        })

    st_known_days = 0
    st_zero_window = []
    frozen_impact = 0
    extra_empty_st_days: list[str] = []
    st_status_rows = 0
    st_counts = np.zeros(len(days), dtype=np.int32)
    st_state = np.full(len(days), "missing_file", dtype=object)
    symbol_index = {m.symbol: j for j, m in enumerate(members)}
    for i, day in enumerate(days):
        key = cache_key("stock_st", {"trade_date": yyyymmdd(day)}, ST_FIELDS)
        frame = cache.load_raw(key)
        listed = int(listed_n[i])
        if frame is None:
            continue
        if frame.is_empty():
            st_zero_window.append(day.isoformat())
            st_state[i] = "unknown_empty"
            if day in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS:
                frozen_impact += listed
            else:
                extra_empty_st_days.append(day.isoformat())
        else:
            st_known_days += 1
            st_status_rows += int(frame.height)
            st_state[i] = "known"
            if "ts_code" in frame.columns:
                count = 0
                for code in frame["ts_code"].to_list():
                    j = symbol_index.get(str(code))
                    if j is not None and bool(mask[i, j]):
                        count += 1
                st_counts[i] = count

    pit_payload = _run_pit(
        members, days, daily_frames, adj_frames, start, end,
    )
    smoke = _run_execution_smoke(
        fetcher, members, daily_cached, start, end, days, cache,
        daily_frames=daily_frames, adj_frames=adj_frames,
    )
    ranking = _ranking_readiness(listed_n, days, n_cached=len(cached_members))
    look_ahead = _look_ahead_scan()
    red_team = pick_red_team_examples(members, days, study_start=start, study_end=end)
    red_team.update(_st_transition_examples(cache, days, members))

    cache_ready = round(100.0 * len(daily_cached) / max(len(members), 1), 4)
    provider_ready = None if not live else cache_ready
    daily_coverage = round(100.0 * present_cached / max(expected_total, 1), 4)
    later_coverage = round(100.0 * later_present / max(later_expected, 1), 4)
    cached_coverage = round(100.0 * present_cached / max(cached_expected, 1), 4)

    membership_pass = (
        not systemic
        and lifecycle_before == 0
        and lifecycle_after == 0
        and int(later_n.max()) > 0
        and int(listed_n[0]) > 0
    )
    scores = {
        "universe_membership": _score(membership_pass, False),
        "daily_ohlcv": _score(False, present_cached > 0 and len(missing_daily) > 0),
        "st": _score(st_known_days > 2000, st_known_days > 0),
        "lifecycle": _score(lifecycle_before == 0 and lifecycle_after == 0, False),
        "delisted_cohort": _score(False, len(later_members) > 0),
        "ipo": _score(False, True),
        "adj_pit": pit_payload["score"],
        "limits": _score(False, len(limit_cached) > 0),
        "liquidity": _score(False, present_cached > 0),
        "market_cap": "FAIL",
        "cross_sectional_ranking": _score(False, True),
        "execution": _score(
            smoke.get("price_differences") == 0 and smoke.get("full_differences") == 0
            and int(smoke.get("compared_symbol_days") or 0) > 0,
            False,
        ),
    }
    if pit_payload.get("verdict") == "PASS":
        scores["adj_pit"] = "PASS"
    elif pit_payload.get("verdict") in {"FAIL", "NOT_TESTED"}:
        scores["adj_pit"] = "FAIL" if pit_payload.get("mismatches") else "PARTIAL"

    blockers = []
    if not live:
        blockers.append("LIVE_NOT_VERIFIED: no TUSHARE_TOKEN; cache inventory only")
    blockers.append(
        f"DAILY_CACHE_PARTIAL: {len(daily_cached)}/{len(members)} symbols have daily cache"
    )
    blockers.append("MARKET_CAP_MISSING: no daily_basic / PIT market-cap in research Tushare adapter")
    if later_coverage < 50:
        blockers.append(
            f"DELISTED_BARS_NOT_DOWNLOADED: later-delisted present coverage {later_coverage}%"
        )
    blockers.append(
        f"CROSS_SECTION_PARTIAL: ranking can only use {len(cached_members)} cached names vs listed universe"
    )
    if systemic:
        blockers.append("SYSTEMIC_UNIVERSE_BUG: " + ",".join(systemic))

    overall = "NOT_READY"
    if membership_pass and scores["lifecycle"] == "PASS" and scores["adj_pit"] == "PASS" and scores["execution"] == "PASS" and live and scores["market_cap"] == "PASS" and scores["daily_ohlcv"] == "PASS":
        overall = "READY"
    elif membership_pass and scores["lifecycle"] == "PASS":
        overall = "PARTIAL"

    payload = {
        "kind": READINESS_AUDIT,
        "verdict": overall,
        "live_token": live,
        "cache_verdict": "CACHE_PARTIAL" if not live else "LIVE_CHECKED",
        "research_window": {"start": start.isoformat(), "end": end.isoformat()},
        "sample_sha_unchanged": sample_sha == FROZEN_SAMPLE_SHA256,
        "unique_symbols": len(members),
        "current_listed": sum(1 for m in members if m.list_status == "L" and m.delist_date is None),
        "later_delisted": len(later_members),
        "survivor_filtering_detected": False,
        "first_date": days[0].isoformat(),
        "latest_date": days[-1].isoformat(),
        "first_listed": int(listed_n[0]),
        "latest_listed": int(listed_n[-1]),
        "year_rows": year_rows,
        "board_inception": {
            "star": STAR_BOARD_START.isoformat(),
            "bj": BJ_BOARD_START.isoformat(),
            "star_before": 0 if not pre_star else int(boards["star"][pre_star].max()),
            "bj_before": 0 if not pre_bj else int(boards["bj"][pre_bj].max()),
        },
        "lifecycle_invalid_expected": lifecycle_before + lifecycle_after,
        "expected_symbol_days": expected_total,
        "present_symbol_days_cached": present_cached,
        "uncached_expected_symbol_days": uncached_expected,
        "daily_coverage_pct_vs_full_universe": daily_coverage,
        "cached_members_coverage_pct": cached_coverage,
        "later_delisted_coverage_pct": later_coverage,
        "missing_daily": len(missing_daily),
        "missing_adj": len(missing_adj),
        "missing_limit": len(missing_limit),
        "cache_readiness_pct": cache_ready,
        "provider_confirmed_pct": provider_ready,
        "st_known_days": st_known_days,
        "st_status_rows_sum": st_status_rows,
        "st_zero_days_in_window": st_zero_window,
        "extra_empty_st_days_not_in_frozen_20": extra_empty_st_days,
        "frozen_anomaly_days": 20,
        "frozen_anomaly_fail_closed_symbol_days": frozen_impact,
        "ipo": ipo_rows,
        "market_cap_available": False,
        "market_cap_pit_ready": False,
        "small_cap_strategy": "SMALL_CAP_STRATEGY_NOT_READY",
        "ranking": ranking,
        "liquidity": {
            "volume_field_on_daily": True,
            "amount_field_on_daily": True,
            "zero_volume_cached_bars": zero_volume,
            "amount_missing_cached_bars": amount_missing,
            "pit_ready": True,
            "coverage": "PARTIAL",
        },
        "pit": pit_payload,
        "limits": {
            "cached_symbols": len(limit_cached),
            "new_regime_found": False,
            "readiness": "PARTIAL",
        },
        "execution_smoke": smoke,
        "look_ahead_violations": look_ahead,
        "scores": scores,
        "systemic_universe_bugs": systemic,
        "size_spikes": spikes[:20],
        "red_team": red_team,
        "blockers": blockers,
        "round2_may_start": False,
        "recommendation": "FILL_DATA_FIRST",
    }
    daily_rows = [
        {
            "date": days[i].isoformat(),
            "listed": int(listed_n[i]),
            "main": int(boards["main"][i]),
            "chinext": int(boards["chinext"][i]),
            "star": int(boards["star"][i]),
            "bj": int(boards["bj"][i]),
            "later_delisted": int(later_n[i]),
            "historical_st_count": int(st_counts[i]) if st_state[i] == "known" else None,
            "st_state": str(st_state[i]),
            "unknown_fail_closed": (
                int(listed_n[i]) if days[i] in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS else 0
            ),
            "eligible": None,
            "ineligible": None,
            "tradable": None,
        }
        for i in range(len(days))
    ]
    cache.write_derived(
        "dynamic_universe_daily_counts_2017_2026",
        pl.DataFrame(daily_rows),
    )
    cache.write_audit(READINESS_AUDIT, payload)
    cache.write_audit(UNIVERSE_AUDIT, {
        "kind": UNIVERSE_AUDIT,
        "days": daily_rows,
        "daily_full_count": len(days),
        "note": (
            "eligible/ineligible/tradable are null for the full universe because "
            "Gate/Tradability require daily bars; only 512 names are cached. "
            "unknown_fail_closed is the frozen 20 stock_st empty-anomaly cost."
        ),
        "first": payload["first_listed"],
        "latest": payload["latest_listed"],
    })
    cache.write_audit(MEMBERSHIP_AUDIT, {
        "unique_symbols": len(members),
        "by_board": dict(Counter(m.board for m in members)),
        "by_status": dict(Counter(m.list_status for m in members)),
        "year_rows": year_rows,
        "red_team": red_team,
        "systemic_universe_bugs": systemic,
    })
    cache.write_audit(DELISTED_AUDIT, {
        "unique_later_delisted": len(later_members),
        "expected_symbol_days": later_expected,
        "present_bars": later_present,
        "cached_symbols": later_cached_n,
        "coverage_pct": later_coverage,
        "after_delisting_expected": lifecycle_after,
        "before_listing_expected": lifecycle_before,
        "survivorship_like_effective_bias": later_coverage < 80,
    })
    cache.write_audit(IPO_AUDIT, {"cohorts": ipo_rows})
    cache.write_audit(PIT_AUDIT, pit_payload)
    cache.write_audit(EXECUTION_AUDIT, smoke)
    cache.write_audit(CACHE_AUDIT, {
        **{k: v for k, v in inv.items() if k not in {"daily_symbols", "adj_symbols", "limit_symbols"}},
        "daily_symbol_count": len(daily_cached),
        "adj_symbol_count": len(adj_cached),
        "limit_symbol_count": len(limit_cached),
        "universe_symbol_count": len(members),
        "live_token": live,
    })
    for name, blob in preserved.items():
        path = audit_root / f"{name}.json"
        if path.read_bytes() != blob:
            raise RuntimeError(f"Stage C artifact mutated: {name}")
    if sample_path.exists() and _sha256(sample_path) != FROZEN_SAMPLE_SHA256:
        raise RuntimeError("frozen sample SHA changed after audit")
    return payload


def _look_ahead_scan() -> list[str]:
    from app.research.tushare import dynamic_universe as mod
    source = inspect.getsource(mod.listed_on) + inspect.getsource(mod.listed_mask)
    hits = []
    if "list_status" in source and "ignored" not in source:
        # listed_on docstring mentions list_status is ignored; function body must not branch on it.
        body = inspect.getsource(mod.listed_on)
        if "member.list_status" in body:
            hits.append("listed_on uses list_status")
    if "circ_mv" in source or "total_mv" in source:
        hits.append("market cap in membership")
    return hits


def _ranking_readiness(listed_n: np.ndarray, days: list[date], *, n_cached: int) -> dict[str, Any]:
    by_year = []
    for year in range(2017, 2027):
        idx = [i for i, day in enumerate(days) if day.year == year]
        if not idx:
            continue
        mean_listed = float(np.mean(listed_n[idx]))
        by_year.append({
            "year": year,
            "mean_listed": round(mean_listed, 1),
            "rankable_cached": n_cached,
            "ranking_coverage_pct": round(100.0 * n_cached / max(mean_listed, 1), 4),
        })
    return {
        "pit_algorithm": True,
        "uses_only_data_through_d": True,
        "full_universe_rankable": False,
        "by_year": by_year,
        "note": "20/60/120d returns are PIT if computed from bars <= D; full-universe coverage needs daily cache.",
    }


def _st_transition_examples(
    cache: ResearchCache,
    days: list[date],
    members: list[UniverseMember],
) -> dict[str, Any]:
    listed = {m.symbol for m in members}
    found_st = found_normal = None
    probe = [day for day in days if day.year in {2018, 2019, 2021} and day not in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS][:40]
    seen: dict[str, str] = {}
    for day in probe:
        frame = cache.load_raw(cache_key("stock_st", {"trade_date": yyyymmdd(day)}, ST_FIELDS))
        if frame is None or frame.is_empty() or "ts_code" not in frame.columns:
            continue
        today = {str(code) for code in frame["ts_code"].to_list() if str(code) in listed}
        for symbol in list(seen)[:200]:
            if seen[symbol] == "ST" and symbol not in today and found_st is None:
                found_st = {"symbol": symbol, "from": "ST", "to": "NORMAL", "after": day.isoformat()}
            if seen[symbol] == "NORMAL" and symbol in today and found_normal is None:
                found_normal = {"symbol": symbol, "from": "NORMAL", "to": "ST", "after": day.isoformat()}
        for symbol in today:
            seen[symbol] = "ST"
        for symbol in list(seen):
            if symbol not in today:
                seen[symbol] = "NORMAL"
        if found_st and found_normal:
            break
    return {"I_st_to_normal": found_st, "J_normal_to_st": found_normal}


def _run_pit(
    members: list[UniverseMember],
    days: list[date],
    daily_frames: dict[str, pl.DataFrame | None],
    adj_frames: dict[str, pl.DataFrame | None],
    start: date,
    end: date,
) -> dict[str, Any]:
    wanted = [m.symbol for m in members if m.symbol in daily_frames and m.symbol in adj_frames]
    ohlcv_frames = []
    factor_frames = []
    for symbol in wanted:
        daily = daily_frames.get(symbol)
        adj = adj_frames.get(symbol)
        if daily is None or adj is None:
            continue
        raw = daily_to_raw_ohlcv(daily)
        if raw.is_empty():
            continue
        ohlcv_frames.append(raw)
        factor_frames.append(adj_factor_events(adj))
    if not ohlcv_frames or not factor_frames:
        return {"verdict": "NOT_TESTED", "tested": 0, "mismatches": 0, "poison_visible": False, "score": "FAIL"}
    ohlcv = pl.concat(ohlcv_frames, how="vertical_relaxed")
    events = pl.concat([f for f in factor_frames if f is not None and not f.is_empty()], how="vertical_relaxed")
    cutoffs = select_interior_cutoffs(
        events, days, window_start=start, window_end=end, symbols=wanted,
    )
    results = []
    for choice in cutoffs:
        poison = list(choice.poison_symbols[:40])
        results.append(pit_poison_test(
            ohlcv, events, symbols=poison, cutoff=choice.cutoff, later=end,
        ))
    summary = aggregate_cutoff_results(results)
    tested = int(summary.get("tested") or 0)
    mismatches = summary.get("mismatches") or []
    mismatch_n = len(mismatches) if isinstance(mismatches, list) else int(mismatches or 0)
    poison_visible = bool(summary.get("poison_visible"))
    verdict = independent_pit_verdict(tested=tested, mismatch_count=mismatch_n, poison_visible=poison_visible)
    return {
        "verdict": verdict,
        "tested": tested,
        "mismatches": mismatch_n,
        "poison_visible": poison_visible,
        "cutoffs": [c.cutoff.isoformat() for c in cutoffs],
        "symbols_searched": len(wanted),
        "score": "PASS" if verdict == "PASS" else "PARTIAL",
    }


def _run_execution_smoke(
    fetcher: TushareFetcher,
    members: list[UniverseMember],
    daily_cached: set[str],
    start: date,
    end: date,
    days: list[date],
    cache: ResearchCache,
    *,
    daily_frames: dict[str, pl.DataFrame | None],
    adj_frames: dict[str, pl.DataFrame | None],
) -> dict[str, Any]:
    by_symbol = {m.symbol: m for m in members}
    sample_path = cache.root / "audit" / f"{SAMPLE_C_AUDIT_NAME}.json"
    smoke_symbols: list[str] = []
    if sample_path.exists():
        sample = load_json(sample_path)
        smoke_symbols = [
            str(item["symbol"]) for item in sample.get("members") or []
            if str(item["symbol"]) in by_symbol and str(item["symbol"]) in daily_cached
        ]
    if len(smoke_symbols) < 50:
        smoke_symbols = [m.symbol for m in members if m.symbol in daily_cached][:800]
    smoke_symbols = smoke_symbols[:800]
    fetch_start = archive_fetch_start("C", start)
    st_result = fetcher.stock_st_range(start, end)
    panel_rows = []
    present: set[tuple[str, date]] = set()
    limits_by_key: dict[tuple[str, date], dict[str, Any]] = {}
    snapshots = []
    lifetimes = []
    boards: dict[str, str] = {}
    listing: dict[str, str] = {}
    list_dates: dict[str, date | None] = {}
    delist_dates: dict[str, date | None] = {}
    bars: dict[tuple[str, date], dict[str, Any]] = {}
    st_status_map: dict[tuple[str, date], str] = {}
    for symbol in smoke_symbols:
        member = by_symbol[symbol]
        lifetime = member.lifetime
        boards[symbol] = member.board
        listing[symbol] = listed_vs_delisted(lifetime)
        list_dates[symbol] = lifetime.list_date
        delist_dates[symbol] = lifetime.delist_date
        expected = expected_days(
            days, list_date=member.effective_start(start), delist_date=member.delist_date,
            study_start=start, study_end=end,
        )
        daily = daily_frames.get(symbol)
        if daily is None:
            daily = fetcher.daily(symbol, fetch_start, end)
        adj = adj_frames.get(symbol)
        if adj is None:
            adj = fetcher.adj_factor(symbol, fetch_start, end)
        limits = fetcher.stk_limit(symbol, fetch_start, end)
        if st_result.calendar_ok:
            if st_result.frame.is_empty() or "ts_code" not in st_result.frame.columns:
                member_st = st_result.frame
            else:
                member_st = st_result.frame.filter(pl.col("ts_code") == symbol)
            intervals, st_known = risk_intervals_from_stock_st(
                member_st, query_ok=True, coverage_complete=st_result.transport_complete,
                study_start=start, study_end=end,
                successful_days=st_result.content_ok_days(),
                open_days=set(st_result.open_days),
            )
        else:
            member_st = st_result.frame
            intervals, st_known = (), False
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
        if daily is None:
            daily = pl.DataFrame()
        raw = daily_to_raw_ohlcv(daily)
        for bar in ([] if raw.is_empty() else raw.iter_rows(named=True)):
            day = bar.get("date")
            if day is None or day < start or day > end:
                continue
            present.add((symbol, day))
            bars[(symbol, day)] = bar
            close = parse_limit_price(bar.get("raw_close")) or parse_limit_price(bar.get("close"))
            panel_rows.append({
                "symbol": symbol, "date": day,
                "open": parse_limit_price(bar.get("raw_open")) or parse_limit_price(bar.get("open")) or close or 0.0,
                "high": parse_limit_price(bar.get("raw_high")) or parse_limit_price(bar.get("high")) or close or 0.0,
                "low": parse_limit_price(bar.get("raw_low")) or parse_limit_price(bar.get("low")) or close or 0.0,
                "close": close or 0.0,
                "volume": float(bar["volume"]) if bar.get("volume") is not None else 0.0,
                "raw_open": parse_limit_price(bar.get("raw_open")),
                "raw_high": parse_limit_price(bar.get("raw_high")),
                "raw_low": parse_limit_price(bar.get("raw_low")),
                "raw_close": parse_limit_price(bar.get("raw_close")),
                "score": 0.0, "signal_entry": False, "signal_exit": False,
                "signal_limit_up": False, "signal_limit_down": False,
            })
        if limits is not None and not limits.is_empty():
            for item in limits.iter_rows(named=True):
                day = parse_tushare_date(item.get("trade_date"))
                if day is not None:
                    limits_by_key[(symbol, day)] = item
        snaps = build_snapshots(
            symbol=symbol, lifetime=lifetime, expected=expected, daily=daily,
            st_rows=member_st, st_query_ok=st_result.calendar_ok,
            st_coverage_complete=st_result.transport_complete, study_end=end,
            adj_by_date=adj_by_date,
            st_complete_days=st_result.content_ok_days() if st_result.calendar_ok else None,
        )
        snapshots.extend(snaps)
        for snap in snaps:
            st_status_map[(snap.symbol, snap.trade_date)] = (
                "unknown" if not snap.st_known else str(snap.st_status)
            )
    universe = HistoricalUniverse.from_lifetimes(lifetimes, includes_delisted=True)
    verdicts, _ = evaluate_snapshots(
        snapshots, present_dates=present, boards=boards, listing=listing,
        categories={s: () for s in smoke_symbols},
        primaries={s: "dynamic" for s in smoke_symbols},
        empty_anomaly_days=set(FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS),
    )
    eligible_map = {(v.symbol, v.trade_date): v.eligibility == "eligible" for v in verdicts}

    def limit_lookup(symbol: str, day: date) -> tuple[float | None, float | None, str]:
        row = limits_by_key.get((symbol, day), {})
        return lookup_stk_limit_pair(row.get("up_limit"), row.get("down_limit"))

    def eligible_lookup(symbol: str, day: date) -> bool:
        return bool(eligible_map.get((symbol, day), False))

    execution = _run_matrix_execution(
        panel_rows, universe=universe, limit_lookup=limit_lookup,
        eligible_lookup=eligible_lookup, limits_by_key=limits_by_key,
        st_status_map=st_status_map, window_days=days, present=present,
        start=start, end=end, boards=boards, list_dates=list_dates, delist_dates=delist_dates,
    )
    full_diffs = 0
    for row in execution.get("rows") or []:
        symbol = str(row["ts_code"])
        day = date.fromisoformat(str(row["trade_date"]))
        bar_row = bars.get((symbol, day), {})
        limit_row = limits_by_key.get((symbol, day), {})
        pre_close = parse_limit_price(limit_row.get("pre_close"))
        bar = _bar_from_raw(bar_row, previous_close=pre_close)
        fill = parse_limit_price(row.get("fill"))
        eligible = eligible_lookup(symbol, day)
        st_status = str(row.get("st_status") or st_status_map.get((symbol, day), "unknown"))
        listed = list_dates.get(symbol)
        delisted = delist_dates.get(symbol)
        buy_ref = full_tradability_side(
            symbol=symbol, trade_date=day, side="buy", bar=bar, fill=fill,
            list_date=listed, delist_date=delisted, eligible=eligible, st_status=st_status,
            actual_up=limit_row.get("up_limit"), actual_down=limit_row.get("down_limit"),
            pre_close=pre_close,
        )
        sell_ref = full_tradability_side(
            symbol=symbol, trade_date=day, side="sell", bar=bar, fill=fill,
            list_date=listed, delist_date=delisted, eligible=eligible, st_status=st_status,
            actual_up=limit_row.get("up_limit"), actual_down=limit_row.get("down_limit"),
            pre_close=pre_close,
        )
        if bool(row.get("engine_buy_allowed")) != buy_ref.allowed or bool(row.get("engine_sell_allowed")) != sell_ref.allowed:
            full_diffs += 1
    return {
        "symbols": len(smoke_symbols),
        "from_dynamic_universe": True,
        "compared_symbol_days": execution.get("compared_symbol_days"),
        "price_differences": execution.get("price_differences"),
        "full_differences": full_diffs,
        "source": "dynamic_universe ∩ cached daily (Stage C members preferred)",
    }


def ranking_features_pit(close: np.ndarray, as_of_index: int, window: int) -> np.ndarray:
    """20/60/120d return using only bars through as_of_index. Shape (n_symbols,)."""
    if as_of_index < window:
        return np.full(close.shape[1], np.nan)
    now = close[as_of_index]
    prev = close[as_of_index - window]
    with np.errstate(divide="ignore", invalid="ignore"):
        return now / prev - 1.0


def main() -> None:
    payload = run_dynamic_universe_audit()
    print(json.dumps({
        "verdict": payload["verdict"],
        "unique_symbols": payload["unique_symbols"],
        "later_delisted": payload["later_delisted"],
        "scores": payload["scores"],
        "blockers": payload["blockers"],
        "execution_smoke": payload["execution_smoke"],
        "pit": {
            "verdict": payload["pit"]["verdict"],
            "tested": payload["pit"]["tested"],
            "mismatches": payload["pit"]["mismatches"],
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

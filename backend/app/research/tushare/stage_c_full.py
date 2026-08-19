"""Stage C FULL tradability validation. Does not change engine, Gate, or old artifacts."""
from __future__ import annotations

import hashlib
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from app.price_limits import limit_depends_on_risk_warning
from app.research.tradability import MarketBar
from app.research.tushare.audit import evaluate_snapshots
from app.research.tushare.bj_suspend_forensics import FORENSIC_AUDIT_NAME, load_json
from app.research.tushare.cache import ResearchCache
from app.research.tushare.client import (
    TokenMissingError,
    TushareClient,
    TushareRequestError,
    require_token,
)
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.execution_canonical import SENTINEL_UP
from app.research.tushare.fetch import TushareFetcher
from app.research.tushare.full_tradability import (
    classify_allowed_divergence,
    full_tradability_side,
    semantic_bucket,
)
from app.research.tushare.limits import lookup_stk_limit_pair, parse_limit_price
from app.research.tushare.mapping import (
    RESEARCH_START_DATE,
    UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START,
    archive_fetch_start,
    board_of,
    daily_to_raw_ohlcv,
    parse_tushare_date,
    risk_intervals_from_stock_st,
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
    PIT_AUDIT_NAME,
)
from app.research.tushare.stage_c import (
    EXECUTION_C_AUDIT_NAME,
    SAMPLE_C_AUDIT_NAME,
    STAGE_C_AUDIT_NAME,
    _run_matrix_execution,
)
from app.research.universe import HistoricalUniverse

STAGE_C_FULL_AUDIT_NAME = "stage_C_2017_boundary_full_tradability"
EXECUTION_FULL_AUDIT_NAME = "execution_full_tradability_C_2017_boundary"
PIT_AFTER_NAME = "pit_validation_C_2017_boundary_after_cache_fill"
STAGE_C_AFTER_NAME = f"{STAGE_C_AUDIT_NAME}_after_cache_fill"
EXECUTION_AFTER_NAME = f"{EXECUTION_C_AUDIT_NAME}_after_cache_fill"
FROZEN_SAMPLE_SHA256 = "51c6f793f20f897ae2b6fb63ccdac12105453e8710c9fd06efd0a5aa97f85f75"
PRESERVED_AUDIT_NAMES = (
    PIT_AUDIT_NAME,
    SAMPLE_C_AUDIT_NAME,
    STAGE_C_AUDIT_NAME,
    STAGE_C_AFTER_NAME,
    EXECUTION_AFTER_NAME,
    PIT_AFTER_NAME,
    FORENSIC_AUDIT_NAME,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def research_window_calendar(fetcher: TushareFetcher) -> list[date]:
    """Open days for the frozen Stage C window, cache-first.

    trade_cal(is_open=1, end=cn_today()) misses when the on-disk calendar
    stops at FROZEN_STAGE_B_END. That miss records a fetch failure and
    leaves window_days empty, so Gate never marks snapshots eligible.
    """
    days, _ok = fetcher._open_trading_days(
        UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START, FROZEN_STAGE_B_END,
    )
    if days:
        return days
    return fetcher.trade_cal(
        UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START, FROZEN_STAGE_B_END, "SSE",
    )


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


def run_stage_c_full_tradability(
    *,
    client: TushareClient,
    cache: ResearchCache,
    stage_audit_name: str = STAGE_C_FULL_AUDIT_NAME,
    execution_audit_name: str = EXECUTION_FULL_AUDIT_NAME,
    extra_preserved: tuple[str, ...] = (),
) -> dict[str, Any]:
    audit_root = cache.root / "audit"
    preserved_names = tuple(dict.fromkeys((*PRESERVED_AUDIT_NAMES, *extra_preserved)))
    preserved = {
        name: (audit_root / f"{name}.json").read_bytes()
        for name in preserved_names
        if (audit_root / f"{name}.json").exists()
        and name not in {stage_audit_name, execution_audit_name}
    }
    sample_path = audit_root / f"{SAMPLE_C_AUDIT_NAME}.json"
    sample_sha_before = _sha256(sample_path)
    if sample_sha_before != FROZEN_SAMPLE_SHA256:
        raise RuntimeError(f"frozen sample SHA changed: {sample_sha_before}")
    sample = load_json(sample_path)
    pit_after = load_json(audit_root / f"{PIT_AFTER_NAME}.json")
    forensic = load_json(audit_root / f"{FORENSIC_AUDIT_NAME}.json")
    stage_after = load_json(audit_root / f"{STAGE_C_AFTER_NAME}.json")
    members = list(sample.get("members") or [])
    fetcher = TushareFetcher(client, cache)
    basics = fetcher.stock_basic()
    basic_by_symbol = {str(row["ts_code"]): row for row in basics.iter_rows(named=True)}
    cal = research_window_calendar(fetcher)
    start, end = FROZEN_STAGE_B_START, FROZEN_STAGE_B_END
    window_days = [day for day in cal if start <= day <= end]
    fetch_start = archive_fetch_start("C", start)
    st_result = fetcher.stock_st_range(start, end)

    boards: dict[str, str] = {}
    listing: dict[str, str] = {}
    primaries: dict[str, str] = {}
    list_dates: dict[str, date | None] = {}
    delist_dates: dict[str, date | None] = {}
    present: set[tuple[str, date]] = set()
    bars: dict[tuple[str, date], dict[str, Any]] = {}
    limits_by_key: dict[tuple[str, date], dict[str, Any]] = {}
    suspend_by_symbol: dict[str, dict[date, list[dict[str, Any]]]] = {}
    panel_rows: list[dict[str, Any]] = []
    lifetimes = []
    snapshots = []
    st_status_map: dict[tuple[str, date], str] = {}
    expected_keys: set[tuple[str, date]] = set()

    for member in members:
        symbol = str(member["symbol"])
        row = basic_by_symbol.get(symbol)
        if row is None:
            continue
        lifetime = lifetime_from_stock_basic(row)
        boards[symbol] = board_of(symbol, str(row.get("market") or ""))
        listing[symbol] = listed_vs_delisted(lifetime)
        primaries[symbol] = str(member.get("primary") or "")
        list_dates[symbol] = lifetime.list_date
        delist_dates[symbol] = lifetime.delist_date
        expected = expected_days(
            window_days, list_date=lifetime.list_date, delist_date=lifetime.delist_date,
            study_start=start, study_end=end,
        )
        for day in expected:
            expected_keys.add((symbol, day))
        daily = fetcher.daily(symbol, fetch_start, end)
        adj = fetcher.adj_factor(symbol, fetch_start, end)
        limits = fetcher.stk_limit(symbol, fetch_start, end)
        halted = fetcher.suspend_d(symbol, fetch_start, end)
        by_day: dict[date, list[dict[str, Any]]] = {}
        if halted is not None and not halted.is_empty():
            for item in halted.iter_rows(named=True):
                day = parse_tushare_date(item.get("trade_date"))
                if day is not None:
                    by_day.setdefault(day, []).append(item)
        suspend_by_symbol[symbol] = by_day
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

    verdicts, _coverage = evaluate_snapshots(
        snapshots, present_dates=present, boards=boards, listing=listing,
        categories={item["symbol"]: tuple(item.get("categories") or ()) for item in members},
        primaries=primaries,
    )
    eligible_map = {(v.symbol, v.trade_date): v.eligibility == "eligible" for v in verdicts}
    universe = HistoricalUniverse.from_lifetimes(lifetimes)

    def limit_lookup(symbol: str, day: date) -> tuple[float | None, float | None, str]:
        row_limit = limits_by_key.get((symbol, day), {})
        return lookup_stk_limit_pair(row_limit.get("up_limit"), row_limit.get("down_limit"))

    def eligible_lookup(symbol: str, day: date) -> bool:
        return bool(eligible_map.get((symbol, day), False))

    print("stage_c_full starting matrix execution", flush=True)
    execution = _run_matrix_execution(
        panel_rows, universe=universe, limit_lookup=limit_lookup,
        eligible_lookup=eligible_lookup, limits_by_key=limits_by_key,
        st_status_map=st_status_map, window_days=window_days, present=present,
        start=start, end=end, boards=boards, primaries=primaries, listing=listing,
        list_dates=list_dates, delist_dates=delist_dates,
    )
    print(
        f"stage_c_full compared={execution['compared_symbol_days']} "
        f"price_diff={execution['price_differences']} "
        f"old_price_side_diff={execution['tradability_differences']}",
        flush=True,
    )

    annotated: list[dict[str, Any]] = []
    full_allowed_matches = full_reject_matches = full_diffs = 0
    semantic_disagreements = 0
    ref_reasons: Counter[str] = Counter()
    engine_reasons: Counter[str] = Counter()
    semantic_pairs: Counter[str] = Counter()
    divergence_rows: list[dict[str, Any]] = []
    cause_counts: Counter[str] = Counter()
    frozen_rows: list[dict[str, Any]] = []
    sentinel_rows: list[dict[str, Any]] = []
    ipo_rows: list[dict[str, Any]] = []

    for row in execution["rows"]:
        symbol = str(row["ts_code"])
        day = date.fromisoformat(str(row["trade_date"]))
        listed = list_dates.get(symbol)
        delisted = delist_dates.get(symbol)
        bar_row = bars.get((symbol, day), {})
        limit_row = limits_by_key.get((symbol, day), {})
        stk_up = limit_row.get("up_limit")
        stk_down = limit_row.get("down_limit")
        pre_close = parse_limit_price(limit_row.get("pre_close"))
        market = _bar_from_raw(bar_row, previous_close=pre_close)
        fill = parse_limit_price(row.get("fill"))
        eligible = eligible_lookup(symbol, day)
        st_status = str(row.get("st_status") or "unknown")
        buy_ref = full_tradability_side(
            symbol=symbol, trade_date=day, side="buy", bar=market, fill=fill,
            list_date=listed, delist_date=delisted, eligible=eligible, st_status=st_status,
            actual_up=stk_up, actual_down=stk_down, pre_close=pre_close,
        )
        sell_ref = full_tradability_side(
            symbol=symbol, trade_date=day, side="sell", bar=market, fill=fill,
            list_date=listed, delist_date=delisted, eligible=eligible, st_status=st_status,
            actual_up=stk_up, actual_down=stk_down, pre_close=pre_close,
        )
        engine_buy = bool(row.get("engine_buy_allowed"))
        engine_sell = bool(row.get("engine_sell_allowed"))
        buy_match = engine_buy == buy_ref.allowed
        sell_match = engine_sell == sell_ref.allowed
        if buy_match and sell_match:
            if engine_buy:
                full_allowed_matches += 1
            else:
                full_reject_matches += 1
        else:
            full_diffs += 1
        engine_reason = str(row.get("engine_buy_reason") or "")
        ref_reasons[buy_ref.reason] += 1
        engine_reasons[engine_reason] += 1
        if semantic_bucket(engine_reason) != semantic_bucket(buy_ref.reason):
            semantic_disagreements += 1
            semantic_pairs[f"{semantic_bucket(engine_reason)}|{semantic_bucket(buy_ref.reason)}"] += 1
        before_listing = listed is not None and day < listed
        cause = classify_allowed_divergence(
            engine_allowed=engine_buy, reference_allowed=buy_ref.allowed,
            engine_reason=engine_reason, reference_reason=buy_ref.reason,
            before_listing=before_listing,
        )
        sell_cause = classify_allowed_divergence(
            engine_allowed=engine_sell, reference_allowed=sell_ref.allowed,
            engine_reason=str(row.get("engine_sell_reason") or ""),
            reference_reason=sell_ref.reason, before_listing=before_listing,
        )
        if not buy_match or not sell_match:
            root = cause if cause not in {None, "SEMANTIC_REASON_ONLY"} else (sell_cause or "DATA_AMBIGUITY")
            if root in {None, "SEMANTIC_REASON_ONLY"}:
                root = "DATA_AMBIGUITY"
            cause_counts[str(root)] += 1
            suspend_rows = suspend_by_symbol.get(symbol, {}).get(day, [])
            divergence_rows.append({
                "ts_code": symbol,
                "trade_date": day.isoformat(),
                "board": row.get("board"),
                "list_date": None if listed is None else listed.isoformat(),
                "delist_date": None if delisted is None else delisted.isoformat(),
                "st_status": st_status,
                "gate_eligibility": eligible,
                "raw_open": market.raw_open, "raw_high": market.raw_high,
                "raw_low": market.raw_low, "raw_close": market.raw_close,
                "volume": market.volume,
                "suspend_d": [
                    {"suspend_type": item.get("suspend_type"), "suspend_timing": item.get("suspend_timing")}
                    for item in suspend_rows
                ],
                "canonical_up": row.get("canonical_up"),
                "canonical_down": row.get("canonical_down"),
                "stk_limit_up": stk_up, "stk_limit_down": stk_down,
                "limit_source": buy_ref.limit_source,
                "fill": fill,
                "reference_buy_allowed": buy_ref.allowed,
                "reference_buy_reason": buy_ref.reason,
                "reference_sell_allowed": sell_ref.allowed,
                "reference_sell_reason": sell_ref.reason,
                "engine_buy_allowed": engine_buy,
                "engine_buy_reason": engine_reason,
                "engine_sell_allowed": engine_sell,
                "engine_sell_reason": row.get("engine_sell_reason"),
                "root_cause": root,
            })
        item = {
            "ts_code": symbol,
            "trade_date": day.isoformat(),
            "board": row.get("board"),
            "list_date": None if listed is None else listed.isoformat(),
            "st_status": st_status,
            "engine_buy_allowed": engine_buy,
            "engine_sell_allowed": engine_sell,
            "engine_buy_reason": engine_reason,
            "engine_sell_reason": row.get("engine_sell_reason"),
            "price_buy_allowed": row.get("canonical_buy_allowed"),
            "price_sell_allowed": row.get("canonical_sell_allowed"),
            "full_buy_allowed": buy_ref.allowed,
            "full_buy_reason": buy_ref.reason,
            "full_sell_allowed": sell_ref.allowed,
            "full_sell_reason": sell_ref.reason,
            "full_bar_status": buy_ref.bar_status,
            "full_limit_source": buy_ref.limit_source,
            "full_allowed_match": buy_match and sell_match,
            "canonical_up": row.get("canonical_up"),
        }
        annotated.append(item)
        if (
            day in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
            and st_status == "unknown"
            and limit_depends_on_risk_warning(symbol, day)
        ):
            frozen_rows.append(item)
        canon_up = parse_limit_price(row.get("canonical_up"))
        if canon_up is not None and canon_up >= SENTINEL_UP:
            sentinel_rows.append(item)
        if listed is not None and day == listed:
            ipo_rows.append(item)

    forensic_keys = {
        (str(item["ts_code"]), str(item["trade_date"]))
        for item in (forensic.get("cases") or [])
    }
    replay_940 = [item for item in annotated if (item["ts_code"], item["trade_date"]) in forensic_keys]
    old_fp = 0
    full_match_940 = 0
    remaining_940 = []
    for item in replay_940:
        if bool(item.get("engine_buy_allowed")) != bool(item.get("price_buy_allowed")) or bool(
            item.get("engine_sell_allowed")
        ) != bool(item.get("price_sell_allowed")):
            old_fp += 1
        if item.get("full_allowed_match"):
            full_match_940 += 1
        else:
            remaining_940.append(item)

    prelist_940 = [
        item for item in replay_940
        if item.get("list_date") and item["trade_date"] < item["list_date"]
    ]
    ipo_940 = [
        item for item in replay_940
        if item.get("list_date") and item["trade_date"] == item["list_date"]
    ]
    special_920680 = [
        item for item in annotated
        if item.get("ts_code") == "920680.BJ" and item.get("trade_date") == "2025-12-11"
    ]

    frozen_buy_ref = sum(int(bool(item.get("full_buy_allowed"))) for item in frozen_rows)
    frozen_sell_ref = sum(int(bool(item.get("full_sell_allowed"))) for item in frozen_rows)
    frozen_buy_eng = sum(int(bool(item.get("engine_buy_allowed"))) for item in frozen_rows)
    frozen_sell_eng = sum(int(bool(item.get("engine_sell_allowed"))) for item in frozen_rows)
    frozen_fail = frozen_buy_ref == 0 and frozen_sell_ref == 0 and frozen_buy_eng == 0 and frozen_sell_eng == 0

    sentinel_ref_allow = sum(int(bool(item.get("full_buy_allowed"))) for item in sentinel_rows)
    sentinel_eng_allow = sum(int(bool(item.get("engine_buy_allowed"))) for item in sentinel_rows)
    sentinel_div = sum(1 for item in sentinel_rows if not item.get("full_allowed_match"))

    ipo_allow = sum(int(bool(item.get("full_buy_allowed"))) for item in ipo_rows)
    ipo_sources = Counter(item.get("full_limit_source") for item in ipo_rows)
    ipo_reasons = Counter(item.get("full_buy_reason") for item in ipo_rows)

    pit_mismatch_raw = pit_after.get("mismatches")
    if isinstance(pit_mismatch_raw, list):
        pit_mismatch_n = len(pit_mismatch_raw)
    else:
        pit_mismatch_n = int(pit_mismatch_raw or pit_after.get("mismatch_count") or 0)
    pit_ok = (
        pit_after.get("verdict") == "PASS"
        and int(pit_after.get("tested") or 0) > 0
        and pit_after.get("poison_visible") is True
        and pit_mismatch_n == 0
    )
    lifecycle_invalid = before_listing_expected + after_delisting_expected
    price_diff = int(execution["price_differences"])
    reasons: list[str] = []
    verdict = "PASS"
    if lifecycle_invalid:
        verdict = "FAIL"
        reasons.append("lifecycle-invalid expected > 0")
    if not pit_ok:
        verdict = "FAIL" if lifecycle_invalid else "PARTIAL"
        reasons.append("Stage C PIT after-cache-fill did not meet PASS gates")
    if price_diff:
        verdict = "FAIL"
        reasons.append("PRICE differences remain")
    if full_diffs:
        verdict = "FAIL"
        reasons.append("FULL tradability allowed/rejected differences remain")
    if not frozen_fail:
        if verdict == "PASS":
            verdict = "PARTIAL"
        reasons.append("frozen UNKNOWN ST not fail-closed")
    if fetcher.failures:
        if verdict == "PASS":
            verdict = "PARTIAL"
        reasons.append("provider/fetch failures remain UNKNOWN")
    if not reasons:
        reasons.append("lifecycle, PIT, PRICE parity, FULL tradability parity, frozen fail-closed held")

    payload = {
        "kind": stage_audit_name,
        "verdict": verdict,
        "verdict_reason": "; ".join(reasons),
        "production_engine_changed": False,
        "gate_changed": False,
        "strategy_changed": False,
        "research_boundary": RESEARCH_START_DATE.isoformat(),
        "sample_sha256_before": sample_sha_before,
        "sample_sha256_after": _sha256(sample_path),
        "sample_sha_unchanged": sample_sha_before == FROZEN_SAMPLE_SHA256,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "compared_symbol_days": execution["compared_symbol_days"],
        "price_parity": {
            "exact_matches": execution["exact_price_matches"],
            "price_differences": price_diff,
            "old_price_side_differences": execution["tradability_differences"],
            "note": "canonical_side_allowed remains PRICE-only; not named tradability",
        },
        "full_tradability_parity": {
            "allowed_matches": full_allowed_matches,
            "reject_matches": full_reject_matches,
            "tradability_differences": full_diffs,
            "semantic_reason_disagreements": semantic_disagreements,
            "reference_reason_counts": dict(ref_reasons),
            "engine_reason_counts": dict(engine_reasons),
            "semantic_pair_counts": dict(semantic_pairs.most_common(40)),
            "root_cause_counts": dict(cause_counts),
        },
        "original_940": {
            "total": len(replay_940),
            "old_price_comparator_false_positives": old_fp,
            "full_reference_matches_engine": full_match_940,
            "remaining_divergences": len(remaining_940),
        },
        "prelist_917": {
            "count": len(prelist_940),
            "full_reject": sum(1 for item in prelist_940 if item.get("full_buy_allowed") is False),
            "reason_counts": dict(Counter(item.get("full_buy_reason") for item in prelist_940)),
            "allowed_matches": sum(1 for item in prelist_940 if item.get("full_allowed_match")),
        },
        "bj_ipo_first_session_940": {
            "count": len(ipo_940),
            "full_reasons": dict(Counter(item.get("full_buy_reason") for item in ipo_940)),
            "allowed_matches": sum(1 for item in ipo_940 if item.get("full_allowed_match")),
        },
        "case_920680_2025_12_11": special_920680[:1],
        "lifecycle": {
            "before_listing_expected": before_listing_expected,
            "after_delisting_expected": after_delisting_expected,
            "before_listing_observed_bars": before_listing_bars,
            "after_delisting_observed_bars": after_delisting_bars,
            "lifecycle_invalid_expected": lifecycle_invalid,
            "after_cache_fill_before_listing_observed_bars": (
                (stage_after.get("lifecycle") or {}).get("before_listing_observed_bars")
            ),
        },
        "frozen_anomaly": {
            "affected": len(frozen_rows),
            "reference_buy_allowed": frozen_buy_ref,
            "engine_buy_allowed": frozen_buy_eng,
            "reference_sell_allowed": frozen_sell_ref,
            "engine_sell_allowed": frozen_sell_eng,
            "fail_closed": frozen_fail,
        },
        "ipo_first_session": {
            "total": len(ipo_rows),
            "allowed": ipo_allow,
            "rejected": len(ipo_rows) - ipo_allow,
            "reasons": dict(ipo_reasons),
            "canonical_source": dict(ipo_sources),
            "bj": sum(1 for item in ipo_rows if item.get("board") == "bj"),
            "star": sum(1 for item in ipo_rows if item.get("board") == "star"),
            "chinext": sum(1 for item in ipo_rows if item.get("board") == "chinext"),
        },
        "sentinel": {
            "total": len(sentinel_rows),
            "reference_buy_allowed": sentinel_ref_allow,
            "engine_buy_allowed": sentinel_eng_allow,
            "divergences": sentinel_div,
        },
        "pit": {
            "source": PIT_AFTER_NAME,
            "verdict": pit_after.get("verdict"),
            "tested": pit_after.get("tested"),
            "mismatches": pit_mismatch_n,
            "poison_visible": pit_after.get("poison_visible"),
        },
        "divergence_root_causes": dict(cause_counts),
        "largest_remaining_gaps": [
            {"root_cause": key, "count": value} for key, value in cause_counts.most_common(5)
        ],
        "remaining_divergence_rows": divergence_rows[:500],
        "remaining_divergence_total": len(divergence_rows),
        "fetch_failures": [item.to_dict() for item in fetcher.failures],
    }
    written_stage = cache.write_audit(stage_audit_name, payload)
    cache.write_audit(execution_audit_name, {
        "kind": execution_audit_name,
        "compared_symbol_days": execution["compared_symbol_days"],
        "price_differences": price_diff,
        "full_tradability_differences": full_diffs,
        "full_allowed_matches": full_allowed_matches,
        "full_reject_matches": full_reject_matches,
        "old_price_side_differences": execution["tradability_differences"],
        "class_counts": execution.get("class_counts"),
        "reference_reason_counts": dict(ref_reasons),
        "engine_reason_counts": dict(engine_reasons),
        "root_cause_counts": dict(cause_counts),
        "original_940_keys": len(replay_940),
        "divergence_rows": divergence_rows[:500],
    })
    payload["audit_path"] = str(written_stage)
    if _sha256(sample_path) != FROZEN_SAMPLE_SHA256:
        raise RuntimeError("full tradability runner mutated frozen sample")
    for name, before in preserved.items():
        path = audit_root / f"{name}.json"
        if path.read_bytes() != before:
            raise RuntimeError(f"full tradability runner mutated preserved artifact {name}")
    return payload


def main() -> int:
    cache = ResearchCache.default()
    try:
        require_token()
        client = TushareClient()
    except TokenMissingError:
        def deny(_payload: dict) -> dict:
            raise TushareRequestError("cache-only: live API denied")
        client = TushareClient(transport=deny, min_interval=0, max_attempts=1)
    payload = run_stage_c_full_tradability(client=client, cache=cache)
    print(
        payload["verdict"],
        payload["full_tradability_parity"]["tradability_differences"],
        payload["original_940"],
        payload["lifecycle"],
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

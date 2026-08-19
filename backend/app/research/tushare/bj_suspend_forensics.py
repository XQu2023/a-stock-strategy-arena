"""BJ tradability-difference forensics. Does not change engine, Gate, comparator, or strategy."""
from __future__ import annotations

import inspect
import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from app.research.tradability import (
    MarketBar,
    TradabilityContext,
    TradabilityEngine,
    bar_is_halted,
    execution_reason,
)
from app.research.tushare.cache import ResearchCache
from app.research.tushare.client import (
    TokenMissingError,
    TushareClient,
    TushareRequestError,
    require_token,
)
from app.research.tushare.execution_canonical import canonical_side_allowed
from app.research.tushare.fetch import TushareFetcher
from app.research.tushare.limits import parse_limit_price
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
    _run_matrix_execution,
)
from app.research.universe import HistoricalUniverse

FORENSIC_AUDIT_NAME = "bj_suspend_forensics_C_2017_boundary_after_cache_fill"
EXECUTION_AFTER_NAME = f"{EXECUTION_C_AUDIT_NAME}_after_cache_fill"
PIT_AFTER_NAME = "pit_validation_C_2017_boundary_after_cache_fill"
JUSTIFIED_TRUE_REASONS = frozenset({
    "buy_suspended", "sell_suspended",
    "buy_no_volume", "sell_no_volume",
    "buy_unknown_volume", "sell_unknown_volume",
    "buy_no_bar", "sell_no_bar",
    "not_listed", "delisted", "not_in_universe", "unknown_listing_metadata",
})


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def comparator_checks_only_price(source: str) -> dict[str, bool]:
    """Inspect canonical_side_allowed without changing it."""
    return {
        "fill_vs_limit": "limit_price" in source and "at_limit" in source,
        "suspension": "suspend" in source or "halt" in source,
        "volume": "volume" in source,
        "eligibility": "eligib" in source,
        "unknown_st": "unknown_st" in source or "st_status" in source,
        "lifecycle": "list_date" in source or "delist" in source,
    }


def classify_suspend_timing(suspend_type: object, suspend_timing: object) -> str | None:
    kind = str(suspend_type or "").strip().upper()
    if kind != "S":
        return None
    timing = "" if suspend_timing is None else str(suspend_timing).strip()
    if timing == "" or timing.lower() in {"none", "null", "nan", "全天"}:
        return "full_day"
    return "intraday"


def classify_evidence(
    *,
    has_suspend_s: bool,
    timing_kinds: set[str],
    bar_halted: bool,
    has_bar: bool,
    volume_zero_or_missing: bool,
) -> str:
    if has_suspend_s and bar_halted:
        return "SUSPEND_D_AND_BAR_HALT"
    if has_suspend_s and "intraday" in timing_kinds and "full_day" not in timing_kinds:
        return "CONFIRMED_SUSPEND_D_INTRADAY"
    if has_suspend_s:
        return "CONFIRMED_SUSPEND_D_FULL_DAY"
    if bar_halted or (has_bar and volume_zero_or_missing):
        return "BAR_LEVEL_HALT_ONLY"
    return "UNKNOWN_SUSPENSION_EVIDENCE"


def engine_block_justified(
    *,
    true_reason: str,
    bar_halted: bool,
    volume_zero_or_missing: bool,
    has_suspend_s: bool,
    before_listing: bool,
    after_delisting: bool,
    ipo_first_session: bool = False,
) -> bool:
    if before_listing or after_delisting or ipo_first_session:
        return True
    if bar_halted or volume_zero_or_missing or has_suspend_s:
        return True
    return true_reason in JUSTIFIED_TRUE_REASONS


def primary_verdict(
    *,
    justified: bool,
    comparator_allows: bool,
    evidence: str,
    true_reason: str,
) -> str:
    if not comparator_allows and justified:
        return "EXPECTED_ENGINE_SUSPENSION_BLOCK"
    if justified and comparator_allows:
        return "COMPARATOR_FALSE_POSITIVE"
    if not justified:
        return "ENGINE_FALSE_REJECT"
    if evidence == "UNKNOWN_SUSPENSION_EVIDENCE" and true_reason not in JUSTIFIED_TRUE_REASONS:
        return "UNKNOWN"
    return "DATA_CONFLICT"


def refresh_case_verdicts(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Recompute evidence/verdict. Does not change engine, Gate, or comparator."""
    out: list[dict[str, Any]] = []
    for item in cases:
        row = dict(item)
        ipo = bool(row.get("ipo_first_session")) or row.get("list_date") == row.get("trade_date")
        volume = row.get("volume")
        try:
            volume_n = None if volume is None else float(volume)
        except (TypeError, ValueError):
            volume_n = None
        volume_bad = volume_n is None or not np.isfinite(volume_n) or volume_n <= 0
        has_s = any(str(kind).upper() == "S" for kind in (row.get("suspend_type") or []))
        evidence = str(row.get("evidence") or "")
        if evidence == "UNKNOWN_SUSPENSION_EVIDENCE" and (
            row.get("before_listing") or row.get("after_delisting") or ipo
        ):
            evidence = "OTHER"
        justified = engine_block_justified(
            true_reason=str(row.get("engine_true_buy_reason") or ""),
            bar_halted=bool(row.get("bar_halted_open_high_zero")),
            volume_zero_or_missing=volume_bad,
            has_suspend_s=has_s,
            before_listing=bool(row.get("before_listing")),
            after_delisting=bool(row.get("after_delisting")),
            ipo_first_session=ipo,
        )
        comparator_allows = bool(row.get("canonical_buy_allowed")) or bool(row.get("canonical_sell_allowed"))
        row["ipo_first_session"] = ipo
        row["evidence"] = evidence
        row["engine_block_justified"] = justified
        row["primary_verdict"] = primary_verdict(
            justified=justified,
            comparator_allows=comparator_allows,
            evidence=evidence,
            true_reason=str(row.get("engine_true_buy_reason") or ""),
        )
        out.append(row)
    return out


def _suspend_index(frame: pl.DataFrame | None) -> dict[date, list[dict[str, Any]]]:
    out: dict[date, list[dict[str, Any]]] = {}
    if frame is None or frame.is_empty():
        return out
    for row in frame.iter_rows(named=True):
        day = parse_tushare_date(row.get("trade_date"))
        if day is None:
            continue
        out.setdefault(day, []).append(row)
    return out


def run_bj_suspend_forensics(*, client: TushareClient, cache: ResearchCache) -> dict[str, Any]:
    from app.market_time import cn_today
    from app.research.tushare.audit import evaluate_snapshots
    from app.research.tushare.normalize import build_snapshots, expected_days

    pit_path = cache.root / "audit" / f"{PIT_AUDIT_NAME}.json"
    pit_after_path = cache.root / "audit" / f"{PIT_AFTER_NAME}.json"
    pit_before = pit_path.read_bytes() if pit_path.exists() else None
    pit_after_before = pit_after_path.read_bytes() if pit_after_path.exists() else None
    sample = load_json(cache.root / "audit" / f"{SAMPLE_C_AUDIT_NAME}.json")
    execution = load_json(cache.root / "audit" / f"{EXECUTION_AFTER_NAME}.json")
    expected_n = int(execution.get("tradability_differences") or 0)
    members = list(sample.get("members") or [])
    fetcher = TushareFetcher(client, cache)
    basics = fetcher.stock_basic()
    basic_by_symbol = {str(row["ts_code"]): row for row in basics.iter_rows(named=True)}
    cal = fetcher.trade_cal(UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START, cn_today(), "SSE")
    if not cal:
        cal = fetcher.trade_cal(UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START, FROZEN_STAGE_B_END, "SSE")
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
        daily = fetcher.daily(symbol, fetch_start, end)
        adj = fetcher.adj_factor(symbol, fetch_start, end)
        limits = fetcher.stk_limit(symbol, fetch_start, end)
        halted = fetcher.suspend_d(symbol, fetch_start, end)
        suspend_by_symbol[symbol] = _suspend_index(halted)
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

    verdicts, _coverage = evaluate_snapshots(
        snapshots, present_dates=present, boards=boards, listing=listing,
        categories={item["symbol"]: tuple(item.get("categories") or ()) for item in members},
        primaries=primaries,
    )
    eligible_map = {(v.symbol, v.trade_date): v.eligibility == "eligible" for v in verdicts}
    universe = HistoricalUniverse.from_lifetimes(lifetimes)
    engine = TradabilityEngine(universe, t_plus_one=True, fill_policy="conservative")

    def limit_lookup(symbol: str, day: date) -> tuple[float | None, float | None, str]:
        row_limit = limits_by_key.get((symbol, day), {})
        up = parse_limit_price(row_limit.get("up_limit"))
        down = parse_limit_price(row_limit.get("down_limit"))
        if up is None or down is None:
            return None, None, "unknown"
        return up, down, "stk_limit"

    def eligible_lookup(symbol: str, day: date) -> bool:
        return bool(eligible_map.get((symbol, day), False))

    execution_out = _run_matrix_execution(
        panel_rows, universe=universe, limit_lookup=limit_lookup,
        eligible_lookup=eligible_lookup, limits_by_key=limits_by_key,
        st_status_map=st_status_map, window_days=window_days, present=present,
        start=start, end=end, boards=boards, primaries=primaries, listing=listing,
        list_dates=list_dates, delist_dates=delist_dates,
    )
    diff_rows = [row for row in execution_out["rows"] if row["class"] == "TRADABILITY_DIFFERENCE"]
    cases: list[dict[str, Any]] = []
    for row in diff_rows:
        symbol = str(row["ts_code"])
        day = date.fromisoformat(str(row["trade_date"]))
        bar_row = bars.get((symbol, day), {})
        volume = bar_row.get("volume")
        try:
            volume_n = None if volume is None else float(volume)
        except (TypeError, ValueError):
            volume_n = None
        raw_open = parse_limit_price(bar_row.get("raw_open")) or parse_limit_price(bar_row.get("open"))
        raw_high = parse_limit_price(bar_row.get("raw_high")) or parse_limit_price(bar_row.get("high"))
        raw_low = parse_limit_price(bar_row.get("raw_low")) or parse_limit_price(bar_row.get("low"))
        raw_close = parse_limit_price(bar_row.get("raw_close")) or parse_limit_price(bar_row.get("close"))
        halted = False
        if raw_open is not None and raw_high is not None:
            halted = bool(bar_is_halted(raw_open, raw_high))
        has_bar = raw_close is not None or raw_open is not None
        volume_bad = volume_n is None or not np.isfinite(volume_n) or volume_n <= 0
        pre_close = parse_limit_price((limits_by_key.get((symbol, day), {}) or {}).get("pre_close"))
        market = MarketBar(
            open=raw_open, high=raw_high, low=raw_low, close=raw_close, volume=volume_n,
            previous_close=pre_close, raw_open=raw_open, raw_high=raw_high, raw_low=raw_low, raw_close=raw_close,
        )
        actual_up, actual_down, limit_source = limit_lookup(symbol, day)
        ctx = TradabilityContext(
            bar=market, asset_type="stock", fill_price=row.get("fill"),
            limit_up=actual_up, limit_down=actual_down, limit_source=limit_source,
            eligible=eligible_lookup(symbol, day),
        )
        buy = engine.can_buy(symbol, day, ctx)
        sell = engine.can_sell(symbol, day, ctx)
        mapped_buy = execution_reason(buy, side="buy") if not buy.allowed else ""
        suspend_rows = suspend_by_symbol.get(symbol, {}).get(day, [])
        types = [str(item.get("suspend_type") or "") for item in suspend_rows]
        timings = [item.get("suspend_timing") for item in suspend_rows]
        timing_kinds = {
            kind for kind in (
                classify_suspend_timing(item.get("suspend_type"), item.get("suspend_timing"))
                for item in suspend_rows
            )
            if kind
        }
        has_s = any(str(item.get("suspend_type") or "").upper() == "S" for item in suspend_rows)
        listed = list_dates.get(symbol)
        delisted = delist_dates.get(symbol)
        before_listing = listed is not None and day < listed
        after_delisting = delisted is not None and day >= delisted
        ipo_first_session = listed is not None and day == listed
        evidence = classify_evidence(
            has_suspend_s=has_s, timing_kinds=timing_kinds, bar_halted=halted,
            has_bar=has_bar, volume_zero_or_missing=volume_bad,
        )
        if evidence == "UNKNOWN_SUSPENSION_EVIDENCE" and (
            before_listing or after_delisting or ipo_first_session
        ):
            evidence = "OTHER"
        justified = engine_block_justified(
            true_reason=buy.reason, bar_halted=halted, volume_zero_or_missing=volume_bad,
            has_suspend_s=has_s, before_listing=before_listing, after_delisting=after_delisting,
            ipo_first_session=ipo_first_session,
        )
        comparator_allows = bool(row.get("canonical_buy_allowed")) or bool(row.get("canonical_sell_allowed"))
        verdict = primary_verdict(
            justified=justified, comparator_allows=comparator_allows,
            evidence=evidence, true_reason=buy.reason,
        )
        cases.append({
            "ts_code": symbol,
            "trade_date": day.isoformat(),
            "board": row.get("board"),
            "st_status": row.get("st_status"),
            "st_status_field_source": "stage_c_st_status_map: unknown if not snap.st_known else snap.st_status",
            "eligibility": eligible_map.get((symbol, day)),
            "engine_can_buy": row.get("engine_buy_allowed"),
            "engine_can_sell": row.get("engine_sell_allowed"),
            "engine_mapped_reason": row.get("engine_buy_reason"),
            "engine_true_buy_reason": buy.reason,
            "engine_true_sell_reason": sell.reason,
            "engine_mapped_from_execution_reason": mapped_buy,
            "canonical_up": row.get("canonical_up"),
            "canonical_down": row.get("canonical_down"),
            "canonical_buy_allowed": row.get("canonical_buy_allowed"),
            "canonical_sell_allowed": row.get("canonical_sell_allowed"),
            "raw_open": raw_open, "raw_high": raw_high, "raw_low": raw_low, "raw_close": raw_close,
            "volume": volume_n,
            "bar_halted_open_high_zero": halted,
            "gate_eligibility": eligible_lookup(symbol, day),
            "gate_does_not_classify_suspension": True,
            "matrix_block_source": buy.reason,
            "suspend_d_present": bool(suspend_rows),
            "suspend_type": types,
            "suspend_timing": timings,
            "sample_bucket": row.get("bucket"),
            "list_date": None if listed is None else listed.isoformat(),
            "before_listing": before_listing,
            "after_delisting": after_delisting,
            "ipo_first_session": ipo_first_session,
            "evidence": evidence,
            "engine_block_justified": justified,
            "primary_verdict": verdict,
        })

    cases = refresh_case_verdicts(cases)
    comparator_src = inspect.getsource(canonical_side_allowed)
    checks = comparator_checks_only_price(comparator_src)
    verdict_counts = Counter(item["primary_verdict"] for item in cases)
    evidence_counts = Counter(item["evidence"] for item in cases)
    true_reasons = Counter(item["engine_true_buy_reason"] for item in cases)
    mapped_st = Counter(f"{item['engine_mapped_reason']}|{item['board']}|{item['st_status']}" for item in cases)
    unknown_cases = [item for item in cases if item.get("st_status") == "unknown"]
    normal_cases = [item for item in cases if item.get("st_status") == "normal"]
    suspend_d_confirmed = sum(
        int(item["evidence"] in {
            "CONFIRMED_SUSPEND_D_FULL_DAY", "CONFIRMED_SUSPEND_D_INTRADAY", "SUSPEND_D_AND_BAR_HALT",
        })
        for item in cases
    )
    dates = sorted({item["trade_date"] for item in cases})
    payload = {
        "kind": FORENSIC_AUDIT_NAME,
        "reconstructed_total": len(cases),
        "artifact_tradability_differences": expected_n,
        "replay_tradability_differences": execution_out.get("tradability_differences"),
        "replay_class_counts": execution_out.get("class_counts"),
        "reconciliation_matches_940": len(cases) == 940 and expected_n == 940,
        "affected_unique_bj_symbols": sorted({item["ts_code"] for item in cases}),
        "affected_unique_symbol_count": len({item["ts_code"] for item in cases}),
        "affected_dates": dates,
        "affected_dates_count": len(dates),
        "affected_date_min": dates[0] if dates else None,
        "affected_date_max": dates[-1] if dates else None,
        "by_year": dict(sorted(Counter(item["trade_date"][:4] for item in cases).items())),
        "by_st_and_true_reason": dict(Counter(
            f"{item['st_status']}|{item['engine_true_buy_reason']}" for item in cases
        )),
        "unknown_st_count": len(unknown_cases),
        "normal_st_count": len(normal_cases),
        "unknown_st_true_reasons": dict(Counter(item["engine_true_buy_reason"] for item in unknown_cases)),
        "normal_st_true_reasons": dict(Counter(item["engine_true_buy_reason"] for item in normal_cases)),
        "unknown_st_before_listing": sum(1 for item in unknown_cases if item["before_listing"]),
        "normal_st_before_listing": sum(1 for item in normal_cases if item["before_listing"]),
        "suspend_d_confirmed_count": suspend_d_confirmed,
        "bar_halt_only_count": int(evidence_counts.get("BAR_LEVEL_HALT_ONLY") or 0),
        "unknown_evidence_count": int(evidence_counts.get("UNKNOWN_SUSPENSION_EVIDENCE") or 0),
        "other_evidence_count": int(evidence_counts.get("OTHER") or 0),
        "ipo_first_session_count": sum(1 for item in cases if item.get("ipo_first_session")),
        "verdict_sum": sum(verdict_counts.values()),
        "by_symbol": Counter(item["ts_code"] for item in cases).most_common(),
        "by_suspend_type": dict(Counter(
            ",".join(item["suspend_type"]) or "none" for item in cases
        )),
        "by_suspend_timing": dict(Counter(
            ",".join("" if t is None else str(t) for t in item["suspend_timing"]) or "none"
            for item in cases
        )),
        "by_st_status": dict(Counter(item["st_status"] for item in cases)),
        "evidence_counts": dict(evidence_counts),
        "primary_verdict_counts": dict(verdict_counts),
        "true_reason_counts": dict(true_reasons),
        "mapped_reason_st_counts": dict(mapped_st),
        "unknown_label_meaning": (
            "st_status=unknown means InstrumentLifetime.risk_warning_known is False "
            "or ST kind is unknown on that symbol-day (stock_st / Gate ST fact). "
            "It is not suspension-unknown and not a comparator class."
        ),
        "normal_label_meaning": (
            "st_status=normal means snap.st_known and snap.st_status==normal. "
            "The 23 normal rows are BJ IPO first sessions (plus 2 with intraday "
            "suspend_d). execution_reason() maps non-limit blocks to buy_suspended."
        ),
        "comparator_semantics": {
            "function": "canonical_side_allowed",
            "price_only": checks["fill_vs_limit"] and not any(
                checks[name] for name in ("suspension", "volume", "eligibility", "unknown_st", "lifecycle")
            ),
            "checks": checks,
            "note": "canonical price comparator != full tradability comparator",
        },
        "engine_semantics": {
            "true_reason_from": "TradabilityEngine.can_buy.reason",
            "mapped_reason_from": "execution_reason() in app.research.tradability",
            "mapped_collapses_non_limit_blocks_to_buy_suspended": True,
            "halt_rule": "bar_is_halted: raw open==0 and raw high==0",
            "ipo_first_session": (
                "matrix previous_close is the prior union timestamp, often NaN on BJ "
                "IPO day after a NEEQ gap; engine fail-closes. Not a live-tape halt."
            ),
        },
        "price_parity": int(execution.get("price_differences") or 0) == 0,
        "full_tradability_parity": len(cases) == 0,
        "future_full_tradability_comparator": [
            "eligibility", "suspension", "volume", "canonical up/down", "fill price",
            "lifecycle / not_listed", "IPO first-session previous-close availability",
        ],
        "execution_corruption": bool(verdict_counts.get("ENGINE_FALSE_REJECT")),
        "validation_harness_issue": int(verdict_counts.get("COMPARATOR_FALSE_POSITIVE") or 0) > 0,
        "change_tradability_engine": False,
        "change_gate": False,
        "change_strategy": False,
        "research_boundary": RESEARCH_START_DATE.isoformat(),
        "cases": cases,
    }
    written = cache.write_audit(FORENSIC_AUDIT_NAME, payload)
    payload["audit_path"] = str(written)
    if pit_before is not None and pit_path.read_bytes() != pit_before:
        raise RuntimeError("forensics mutated Phase 2.1 PIT artifact")
    if pit_after_before is not None and pit_after_path.read_bytes() != pit_after_before:
        raise RuntimeError("forensics mutated Stage C PIT after-cache-fill artifact")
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
    payload = run_bj_suspend_forensics(client=client, cache=cache)
    print(
        payload["reconstructed_total"],
        payload["primary_verdict_counts"],
        payload["evidence_counts"],
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

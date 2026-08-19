"""Stage A → B → C Tushare historical coverage audit. No strategy / returns."""
from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from typing import Any

import polars as pl

from app.market_time import cn_today
from app.research.tushare.attribution import (
    attribute_missing_ohlc,
    attribute_unknown_verdicts,
    summarize_unknown_records,
)
from app.research.tushare.audit import (
    AuditResult,
    CoverageTables,
    SuspensionStats,
    apply_limit_summary,
    compare_limits,
    decide_verdict,
    empty_anomaly_impact,
    evaluate_snapshots,
    pit_poison_test,
    suspension_stats,
)
from app.research.tushare.cache import ResearchCache
from app.research.tushare.client import TokenMissingError, TushareClient, require_token
from app.research.tushare.fetch import FetchFailure, TushareFetcher
from app.research.tushare.limits import parse_limit_price
from app.research.tushare.mapping import (
    MIN_FACTOR_CHANGES,
    RESEARCH_START_DATE,
    UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START,
    adj_factor_events,
    archive_fetch_start,
    board_of,
    count_factor_changes,
    daily_to_raw_ohlcv,
    parse_tushare_date,
    research_boundary,
    risk_intervals_from_stock_st,
    sample_audit_stem,
    stage_audit_stem,
    summary_audit_stem,
)
from app.research.tushare.normalize import (
    attach_st_intervals,
    build_snapshots,
    expected_days,
    lifetime_from_stock_basic,
    listed_vs_delisted,
)
from app.research.tushare.sample import (
    SampleComposition,
    classify_basics,
    not_applicable_categories,
    partition_window_candidates,
    st_tags_in_window,
    stratified_sample,
    symbols_from_suspend_d,
)
from app.research.universe import HistoricalUniverse

STAGE_A_START = date(2019, 1, 2)
STAGE_A_END = date(2019, 3, 29)
MULTI_ADJ_PROBE = 120


def latest_complete_session(trading_days: list[date]) -> date | None:
    today = cn_today()
    complete = [day for day in trading_days if day < today]
    return complete[-1] if complete else None


def study_window(stage: str, trading_days: list[date]) -> tuple[date, date]:
    end = latest_complete_session(trading_days) or (cn_today() - timedelta(days=1))
    if stage == "A":
        return STAGE_A_START, min(STAGE_A_END, end)
    return RESEARCH_START_DATE, end


def build_sample(
    fetcher: TushareFetcher,
    basics: pl.DataFrame,
    stage: str,
    start: date,
    end: date,
    trading_days: list[date],
    adj_horizon: date,
) -> SampleComposition:
    na = not_applicable_categories(end)
    eligible, _exclusions, _expected = partition_window_candidates(
        basics, stage_start=start, stage_end=end, trading_days=trading_days,
    )
    st_result = fetcher.stock_st_range(start, end)
    st_rows = st_result.frame
    st_symbols, star_st, cap_off = st_tags_in_window(
        st_rows, stage_start=start, stage_end=end, trading_days=trading_days,
    )
    suspend_result = fetcher.suspend_d_range(start, end)
    suspend_symbols = symbols_from_suspend_d(
        suspend_result.frame, stage_start=start, stage_end=end,
    )
    multi_adj, poison_pref = _discover_multi_adj(
        fetcher, sorted(eligible), start, end, adj_horizon,
        fetch_start=archive_fetch_start(stage, start),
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
    return stratified_sample(
        basics,
        buckets,
        stage=stage,
        stage_start=start,
        stage_end=end,
        trading_days=trading_days,
        not_applicable=na,
        poison_pref=poison_pref,
    )


def _discover_multi_adj(
    fetcher: TushareFetcher,
    eligible: list[str],
    start: date,
    end: date,
    adj_horizon: date,
    fetch_start: date,
) -> tuple[set[str], set[str]]:
    """J_multi_adj from real factor changes. Prefer a change after stage cutoff."""
    del start
    multi: set[str] = set()
    poison: set[str] = set()
    for symbol in eligible[:MULTI_ADJ_PROBE]:
        frame = fetcher.adj_factor(symbol, fetch_start, adj_horizon)
        if frame is None or frame.is_empty():
            continue
        counts = count_factor_changes(frame)
        n_change = counts.get(symbol, 0)
        if n_change < MIN_FACTOR_CHANGES:
            continue
        multi.add(symbol)
        events = adj_factor_events(frame)
        event_dates = [
            parse_tushare_date(value) for value in events["trade_date"].to_list()
        ]
        if any(day is not None and day > end for day in event_dates):
            poison.add(symbol)
    return multi, poison


def audit_stage(
    stage: str,
    *,
    client: TushareClient,
    cache: ResearchCache,
) -> dict[str, Any]:
    fetcher = TushareFetcher(client, cache)
    basics = fetcher.stock_basic()
    if basics.is_empty():
        result = AuditResult(
            stage=stage,
            start=RESEARCH_START_DATE if stage in {"B", "C"} else STAGE_A_START,
            end=cn_today(),
            coverage=CoverageTables(),
            suspension=SuspensionStats(),
            api=client.failure_counts(),
            fetch_failures=[item.to_dict() for item in fetcher.failures],
            verdict="FAIL",
            verdict_reason="stock_basic returned no rows",
            gaps=["STOCK_BASIC_EMPTY"],
        )
        payload = result.to_dict()
        cache.write_audit(stage_audit_stem(stage, result.start), payload)
        return payload

    cal = fetcher.trade_cal(UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START, cn_today(), "SSE")
    start, end = study_window(stage, cal)
    window_days = [day for day in cal if start <= day <= end]
    fetch_start = archive_fetch_start(stage, start)
    adj_horizon = latest_complete_session(cal) or cn_today()
    composition = build_sample(
        fetcher, basics, stage, start, end, window_days, adj_horizon,
    )
    st_result = fetcher.last_stock_st_range
    if st_result is None:
        st_result = fetcher.stock_st_range(start, end)
    basic_by_symbol = {
        str(row["ts_code"]): row for row in basics.iter_rows(named=True)
    }

    snapshots = []
    present: set[tuple[str, date]] = set()
    bars: dict[tuple[str, date], dict] = {}
    suspend_keys: set[tuple[str, date]] = set()
    boards: dict[str, str] = {}
    listing: dict[str, str] = {}
    categories: dict[str, tuple[str, ...]] = {}
    primaries: dict[str, str] = {}
    lifetimes = []
    ohlcv_frames: list[pl.DataFrame] = []
    factor_frames: list[pl.DataFrame] = []
    limit_match = 0
    limit_mismatch = 0
    limit_missing = 0
    mismatches = []
    changed_symbols: list[str] = []
    last_change: dict[str, date] = {}
    observed_st_dates: dict[str, list[date]] = {}
    list_dates: dict[str, date | None] = {}
    delist_dates: dict[str, date | None] = {}
    daily_cache_missing_symbols: set[str] = set()

    for member in composition.members:
        row = basic_by_symbol.get(member.symbol)
        if row is None:
            fetcher.failures.append(
                FetchFailure("stock_basic", member.symbol, "missing from catalog")
            )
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
        adj = fetcher.adj_factor(member.symbol, fetch_start, adj_horizon)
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
                changed_symbols.append(member.symbol)
                dates = [parse_tushare_date(v) for v in events["trade_date"].to_list()]
                known = [d for d in dates if d is not None]
                if known:
                    last_change[member.symbol] = max(known)
            factor_frames.append(events)

        if daily is None:
            daily = pl.DataFrame()
        raw = daily_to_raw_ohlcv(daily)
        if not raw.is_empty():
            ohlcv_frames.append(raw)
            for bar in raw.iter_rows(named=True):
                key = (member.symbol, bar["date"])
                present.add(key)
                bars[key] = bar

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
                continue
            if (
                parse_limit_price(row_limit.get("up_limit")) is None
                or parse_limit_price(row_limit.get("down_limit")) is None
            ):
                limit_missing += 1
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
            else:
                limit_mismatch += 1
                if mismatch is not None:
                    mismatches.append(mismatch)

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
    suspend = suspension_stats(
        expected=expected_keys, bars=bars, suspend_dates=suspend_keys,
    )
    ohlcv = pl.concat(ohlcv_frames, how="vertical_relaxed") if ohlcv_frames else pl.DataFrame()
    factors = pl.concat(factor_frames, how="vertical_relaxed") if factor_frames else pl.DataFrame()
    poison_symbols = [
        symbol for symbol in changed_symbols
        if last_change.get(symbol) is not None and last_change[symbol] > end
    ][:20]
    pit = pit_poison_test(ohlcv, factors, symbols=[], cutoff=end, later=end)
    if poison_symbols:
        later = max(last_change[symbol] for symbol in poison_symbols)
        universe = HistoricalUniverse.from_lifetimes(lifetimes) if lifetimes else None
        pit = pit_poison_test(
            ohlcv, factors, symbols=poison_symbols, cutoff=end, later=later,
            universe=universe,
        )
    verdict, reason, gaps = decide_verdict(
        coverage,
        pit_verdict=str(pit.get("verdict") or "NOT_TESTED"),
        api_failures=len(fetcher.failures),
        pit_required=True,
        sample_zero_expected=composition.sample_zero_expected_days,
    )
    result = AuditResult(
        stage=stage,
        start=start,
        end=end,
        coverage=coverage,
        suspension=suspend,
        limit_match=limit_match,
        limit_mismatch=limit_mismatch,
        limit_missing=limit_missing,
        mismatches=mismatches,
        pit_poison=pit,
        api=client.failure_counts(),
        fetch_failures=[item.to_dict() for item in fetcher.failures],
        verdict=verdict,
        verdict_reason=reason,
        gaps=gaps,
    )
    apply_limit_summary(result)
    payload = result.to_dict()
    payload["sample"] = composition.to_dict()
    payload["sample_requested"] = composition.requested
    payload["sample_actual"] = composition.actual
    payload["sample_with_expected_days"] = composition.sample_with_expected_days
    payload["sample_zero_expected_days"] = composition.sample_zero_expected_days
    payload["verdicts_checked"] = len(verdicts)
    payload["stock_st"] = st_result.to_dict()
    payload["st_empty_day_anomaly"] = empty_anomaly_impact(
        snapshots,
        verdicts,
        present_dates=present,
        anomaly_days=set(st_result.suspicious_zero_days),
    )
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
    payload["unknown_st_attribution"] = summarize_unknown_records(unknown_records)
    payload["missing_ohlc_attribution"] = attribute_missing_ohlc(
        expected_keys,
        present_dates=present,
        suspend_dates=suspend_keys,
        list_dates=list_dates,
        delist_dates=delist_dates,
        daily_cache_missing_symbols=daily_cache_missing_symbols,
    )
    payload["research_boundary"] = research_boundary(window_start=start, window_end=end)
    payload["cache_reuse"] = {
        "archive_fetch_start": fetch_start.isoformat(),
        "research_start": start.isoformat(),
        "stock_st_days_from_cache": st_result.days_from_cache,
        "stock_st_days_live": st_result.days_live,
    }
    if fetcher.last_suspend_range is not None:
        payload["suspend_d"] = fetcher.last_suspend_range.to_dict()
        if not fetcher.last_suspend_range.complete:
            payload["gaps"] = [*list(payload.get("gaps") or []), "SUSPEND_D_INCOMPLETE"]
    cache.write_audit(stage_audit_stem(stage, start), payload)
    cache.write_audit(sample_audit_stem(stage, start), composition.to_dict())
    return payload


def run_all_stages(client: TushareClient, cache: ResearchCache) -> dict[str, Any]:
    reports: dict[str, Any] = {}
    for stage in ("A", "B", "C"):
        reports[stage] = audit_stage(stage, client=client, cache=cache)
        if (
            stage == "A"
            and reports[stage].get("verdict") == "FAIL"
            and reports[stage].get("expected_symbol_days", 0) == 0
        ):
            # Stage A schema/API failure stops the live ladder. Coverage-only
            # FAIL (low eligible %) still continues to B/C.
            reports["B"] = {"stage": "B", "verdict": "NOT_RUN", "verdict_reason": "Stage A produced no expected days"}
            reports["C"] = {"stage": "C", "verdict": "NOT_RUN", "verdict_reason": "Stage A produced no expected days"}
            break
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tushare historical coverage audit")
    parser.add_argument("--stage", choices=("A", "B", "C", "all"), default="all")
    args = parser.parse_args(argv)
    try:
        require_token()
    except TokenMissingError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    cache = ResearchCache.default()
    client = TushareClient()
    if args.stage == "all":
        reports = run_all_stages(client, cache)
        cache.write_audit("summary", reports)
    else:
        payload = audit_stage(args.stage, client=client, cache=cache)
        start_raw = payload.get("start")
        start = date.fromisoformat(str(start_raw)[:10]) if start_raw else None
        cache.write_audit(summary_audit_stem(args.stage, start), {args.stage: payload})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Stage B diagnostics only. Does not change Gate, sampling, or eligibility."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from app.research.gate import (
    UNKNOWN_ST_STATUS,
    DataReadinessGate,
    SymbolDaySnapshot,
    SymbolDayVerdict,
)
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.mapping import STOCK_ST_HISTORY_START, st_coverage_start

UnknownPrimaryReason = Literal[
    "ST_EMPTY_DAY_ANOMALY",
    "BEFORE_ST_COVERAGE_START",
    "STOCK_ST_DAY_FAILED",
    "STOCK_ST_CAP_HIT",
    "STOCK_ST_CACHE_MISSING",
    "STOCK_ST_CONTENT_UNKNOWN_OTHER",
]

UnknownNature = Literal[
    "DATA_PROVIDER_GAP",
    "OUR_PIPELINE_GAP",
    "LEGITIMATE_UNKNOWN",
    "ANOMALY_FROZEN",
]

PRIMARY_REASONS: tuple[UnknownPrimaryReason, ...] = (
    "ST_EMPTY_DAY_ANOMALY",
    "BEFORE_ST_COVERAGE_START",
    "STOCK_ST_DAY_FAILED",
    "STOCK_ST_CAP_HIT",
    "STOCK_ST_CACHE_MISSING",
    "STOCK_ST_CONTENT_UNKNOWN_OTHER",
)


@dataclass(frozen=True)
class SampleMemberView:
    symbol: str
    board: str
    list_status: str
    list_date: date | None
    delist_date: date | None
    primary_category: str
    expected_days: int


@dataclass(frozen=True)
class UnknownStRecord:
    symbol: str
    trade_date: date
    primary_reason: UnknownPrimaryReason
    nature: UnknownNature
    year: int
    board: str
    list_status: str
    frozen_anomaly: bool
    row_count: int | None
    has_daily_bar: bool
    in_suspend_d: bool


def assign_primary_reason(
    trade_date: date,
    *,
    coverage_start: date,
    successful_days: set[date],
    failed_days: set[date],
    cap_hit_days: set[date],
    suspicious_zero_days: set[date],
    frozen_days: set[date] | None = None,
) -> UnknownPrimaryReason:
    """Mutually exclusive reason for one unknown-ST day. First match wins."""
    frozen = frozen_days if frozen_days is not None else set(FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS)
    if trade_date in suspicious_zero_days or trade_date in frozen:
        return "ST_EMPTY_DAY_ANOMALY"
    if trade_date in failed_days:
        return "STOCK_ST_DAY_FAILED"
    if trade_date in cap_hit_days:
        return "STOCK_ST_CAP_HIT"
    if trade_date not in successful_days:
        return "STOCK_ST_CACHE_MISSING"
    if trade_date < coverage_start:
        return "BEFORE_ST_COVERAGE_START"
    return "STOCK_ST_CONTENT_UNKNOWN_OTHER"


def nature_for(reason: UnknownPrimaryReason) -> UnknownNature:
    if reason == "ST_EMPTY_DAY_ANOMALY":
        return "ANOMALY_FROZEN"
    if reason == "BEFORE_ST_COVERAGE_START":
        return "LEGITIMATE_UNKNOWN"
    if reason in {"STOCK_ST_DAY_FAILED", "STOCK_ST_CAP_HIT"}:
        return "DATA_PROVIDER_GAP"
    return "OUR_PIPELINE_GAP"


def coverage_start_for_symbol(observed_dates: list[date]) -> date:
    return st_coverage_start(observed_dates)


def is_unknown_st_status(snapshot: SymbolDaySnapshot, *, gate: DataReadinessGate | None = None) -> bool:
    """True only when Gate itself emits UNKNOWN_ST_STATUS. Diagnostics never change that."""
    verdict = (gate or DataReadinessGate()).evaluate(snapshot)
    return UNKNOWN_ST_STATUS in verdict.reasons


def attribute_unknown_verdicts(
    snapshots: list[SymbolDaySnapshot],
    verdicts: list[SymbolDayVerdict],
    *,
    boards: dict[str, str],
    listing: dict[str, str],
    observed_st_dates: dict[str, list[date]],
    successful_days: set[date],
    failed_days: set[date],
    cap_hit_days: set[date],
    suspicious_zero_days: set[date],
    day_row_counts: dict[date, int],
    present_dates: set[tuple[str, date]],
    suspend_dates: set[tuple[str, date]],
    frozen_days: set[date] | None = None,
) -> list[UnknownStRecord]:
    frozen = frozen_days if frozen_days is not None else set(FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS)
    records: list[UnknownStRecord] = []
    coverage_by_symbol = {
        symbol: coverage_start_for_symbol(dates) for symbol, dates in observed_st_dates.items()
    }
    for snap, verdict in zip(snapshots, verdicts, strict=True):
        if UNKNOWN_ST_STATUS not in verdict.reasons:
            continue
        reason = assign_primary_reason(
            snap.trade_date,
            coverage_start=coverage_by_symbol.get(snap.symbol, STOCK_ST_HISTORY_START),
            successful_days=successful_days,
            failed_days=failed_days,
            cap_hit_days=cap_hit_days,
            suspicious_zero_days=suspicious_zero_days,
            frozen_days=frozen,
        )
        records.append(UnknownStRecord(
            symbol=snap.symbol,
            trade_date=snap.trade_date,
            primary_reason=reason,
            nature=nature_for(reason),
            year=snap.trade_date.year,
            board=boards.get(snap.symbol, "unknown"),
            list_status=listing.get(snap.symbol, "unknown"),
            frozen_anomaly=snap.trade_date in frozen or snap.trade_date in suspicious_zero_days,
            row_count=day_row_counts.get(snap.trade_date),
            has_daily_bar=(snap.symbol, snap.trade_date) in present_dates,
            in_suspend_d=(snap.symbol, snap.trade_date) in suspend_dates,
        ))
    return records


def summarize_unknown_records(records: list[UnknownStRecord]) -> dict[str, Any]:
    reasons = Counter(item.primary_reason for item in records)
    natures = Counter(item.nature for item in records)
    by_year = Counter(item.year for item in records)
    by_board = Counter(item.board for item in records)
    by_listing = Counter(item.list_status for item in records)
    anomaly = sum(1 for item in records if item.frozen_anomaly)
    return {
        "unknown_st_attribution_total": len(records),
        "primary_reason_counts": {name: reasons.get(name, 0) for name in PRIMARY_REASONS},
        "primary_reason_pct": {
            name: round(100.0 * reasons.get(name, 0) / len(records), 4) if records else 0.0
            for name in PRIMARY_REASONS
        },
        "nature_counts": dict(natures),
        "nature_pct": {
            name: round(100.0 * natures.get(name, 0) / len(records), 4) if records else 0.0
            for name in ("DATA_PROVIDER_GAP", "OUR_PIPELINE_GAP", "LEGITIMATE_UNKNOWN", "ANOMALY_FROZEN")
        },
        "by_year": {str(year): by_year[year] for year in sorted(by_year)},
        "by_board": dict(sorted(by_board.items())),
        "by_listing": dict(sorted(by_listing.items())),
        "year_groups": {
            "2016": by_year.get(2016, 0),
            "2017": by_year.get(2017, 0),
            "2018": by_year.get(2018, 0),
            "2019": by_year.get(2019, 0),
            "2020": by_year.get(2020, 0),
            "2021_plus": sum(count for year, count in by_year.items() if year >= 2021),
        },
        "anomaly_20_days_contribution": anomaly,
        "non_anomaly_unknown": len(records) - anomaly,
        "other_pct": (
            round(100.0 * reasons.get("STOCK_ST_CONTENT_UNKNOWN_OTHER", 0) / len(records), 4)
            if records else 0.0
        ),
        "sum_primary_equals_total": sum(reasons.values()) == len(records),
    }


def member_from_audit(row: dict[str, Any]) -> SampleMemberView:
    list_raw = row.get("list_date")
    delist_raw = row.get("delist_date")
    return SampleMemberView(
        symbol=str(row["symbol"]),
        board=str(row.get("board") or "unknown"),
        list_status=str(row.get("list_status") or "unknown"),
        list_date=None if not list_raw else date.fromisoformat(str(list_raw)[:10]),
        delist_date=None if not delist_raw else date.fromisoformat(str(delist_raw)[:10]),
        primary_category=str(row.get("primary") or row.get("primary_category") or "unknown"),
        expected_days=int(row.get("expected_days_in_window") or row.get("expected_days") or 0),
    )


def diff_samples(
    old_members: list[SampleMemberView],
    new_members: list[SampleMemberView],
) -> dict[str, Any]:
    old_map = {item.symbol: item for item in old_members}
    new_map = {item.symbol: item for item in new_members}
    old_only = sorted(set(old_map) - set(new_map))
    new_only = sorted(set(new_map) - set(old_map))
    common = sorted(set(old_map) & set(new_map))
    return {
        "old_sample_count": len(old_map),
        "new_sample_count": len(new_map),
        "old_only": [_member_row(old_map[symbol]) for symbol in old_only],
        "new_only": [_member_row(new_map[symbol]) for symbol in new_only],
        "common": common,
        "common_count": len(common),
    }


def reconcile_expected(
    old_members: list[SampleMemberView],
    new_members: list[SampleMemberView],
    *,
    old_expected: int,
    new_expected: int,
) -> dict[str, Any]:
    old_map = {item.symbol: item for item in old_members}
    new_map = {item.symbol: item for item in new_members}
    old_only = set(old_map) - set(new_map)
    new_only = set(new_map) - set(old_map)
    common = set(old_map) & set(new_map)
    additions = sum(new_map[symbol].expected_days for symbol in new_only)
    removals = sum(old_map[symbol].expected_days for symbol in old_only)
    adjustments = sum(
        new_map[symbol].expected_days - old_map[symbol].expected_days for symbol in common
    )
    reconstructed = old_expected + additions - removals + adjustments
    return {
        "old_expected": old_expected,
        "new_expected": new_expected,
        "delta": new_expected - old_expected,
        "additions_new_symbols": additions,
        "removals_old_symbols": removals,
        "lifecycle_window_adjustments": adjustments,
        "reconstructed": reconstructed,
        "residual": new_expected - reconstructed,
        "exact": reconstructed == new_expected,
        "member_expected_sum_old": sum(item.expected_days for item in old_members),
        "member_expected_sum_new": sum(item.expected_days for item in new_members),
        "new_only_symbols": sorted(new_only),
        "old_only_symbols": sorted(old_only),
        "adjusted_common_symbols": sorted(
            symbol for symbol in common
            if new_map[symbol].expected_days != old_map[symbol].expected_days
        ),
    }


def attribute_missing_ohlc(
    expected: list[tuple[str, date]],
    *,
    present_dates: set[tuple[str, date]],
    suspend_dates: set[tuple[str, date]],
    list_dates: dict[str, date | None],
    delist_dates: dict[str, date | None],
    daily_cache_missing_symbols: set[str],
) -> dict[str, Any]:
    missing = [key for key in expected if key not in present_dates]
    confirmed_suspend = 0
    not_in_suspend = 0
    before_listing = 0
    after_delisting = 0
    api_cache_missing = 0
    other = 0
    not_suspend_breakdown: Counter[str] = Counter()
    for symbol, day in missing:
        halted = (symbol, day) in suspend_dates
        if halted:
            confirmed_suspend += 1
            continue
        not_in_suspend += 1
        listed = list_dates.get(symbol)
        delisted = delist_dates.get(symbol)
        if listed is not None and day < listed:
            before_listing += 1
            not_suspend_breakdown["before_listing"] += 1
        elif delisted is not None and day >= delisted:
            after_delisting += 1
            not_suspend_breakdown["after_delisting"] += 1
        elif symbol in daily_cache_missing_symbols:
            api_cache_missing += 1
            not_suspend_breakdown["api_or_cache_missing_symbol"] += 1
        else:
            other += 1
            not_suspend_breakdown["no_bar_not_in_suspend_d"] += 1
    return {
        "missing_raw_ohlc_total": len(missing),
        "confirmed_suspend_d": confirmed_suspend,
        "not_in_suspend_d": not_in_suspend,
        "before_listing": before_listing,
        "after_delisting": after_delisting,
        "api_cache_missing": api_cache_missing,
        "other": other,
        "not_in_suspend_breakdown": dict(not_suspend_breakdown),
        "sum_parts": confirmed_suspend + not_in_suspend,
    }


def by_primary_category_counts(
    records: list[UnknownStRecord],
    primaries: dict[str, str],
) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for item in records:
        counts[primaries.get(item.symbol, "unknown")] += 1
    return dict(sorted(counts.items()))


def _member_row(item: SampleMemberView) -> dict[str, Any]:
    return {
        "symbol": item.symbol,
        "board": item.board,
        "list_date": None if item.list_date is None else item.list_date.isoformat(),
        "delist_date": None if item.delist_date is None else item.delist_date.isoformat(),
        "primary_category": item.primary_category,
        "expected_days": item.expected_days,
        "list_status": item.list_status,
    }


def pit_not_tested_reason(*, stage_end: date, adj_horizon: date, changed_symbols: int) -> dict[str, Any]:
    """Explain tested=0 without changing cutoff semantics."""
    no_later = adj_horizon <= stage_end
    return {
        "tested": 0,
        "stage_end": stage_end.isoformat(),
        "adj_horizon": adj_horizon.isoformat(),
        "changed_symbols_with_factor_events": changed_symbols,
        "no_factor_dates_after_stage_end": no_later,
        "reason": (
            "Stage B end equals the latest complete session used as adj_horizon, "
            "so last_change > end is empty and pit_poison_test is called with symbols=[]."
            if no_later else
            "adj_horizon is after stage_end but no sampled symbol has a factor change after end."
        ),
        "classification": (
            "WINDOW_EQUALS_FACTOR_HORIZON"
            if no_later else
            "POISON_SAMPLE_EMPTY"
        ),
    }

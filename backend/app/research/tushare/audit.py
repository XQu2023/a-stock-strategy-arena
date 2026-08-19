"""Coverage audit over DataReadinessGate verdicts. Two denominators, no fake PASS."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import polars as pl

from app.price_limits import limit_depends_on_risk_warning
from app.research.gate import DataReadinessGate, SymbolDaySnapshot, SymbolDayVerdict
from app.research.pit import DataView
from app.research.tradability import MarketBar, TradabilityContext, TradabilityEngine
from app.research.tushare.empty_days import ST_EMPTY_DAY_ANOMALY
from app.research.tushare.limits import classify_limit_row, summarize_limit_classifications
from app.research.tushare.mapping import parse_tushare_date
from app.research.universe import HistoricalUniverse


@dataclass
class LimitMismatch:
    symbol: str
    trade_date: date
    board: str
    st_status: str
    pre_close: float | None
    expected_up: float | None
    expected_down: float | None
    actual_up: float | None
    actual_down: float | None
    abs_diff_up: float | None = None
    abs_diff_down: float | None = None
    pct_rule_expected: float | None = None
    pct_rule_inferred_from_actual: float | None = None
    classification: str = "DATA_CONFLICT_OTHER"
    exclude_from_rule_validation: bool = False


@dataclass
class CoverageTables:
    expected_symbol_days: int = 0
    present_symbol_days: int = 0
    eligible_symbol_days: int = 0
    ineligible_symbol_days: int = 0
    untradable_symbol_days: int = 0
    reason_counts: dict[str, int] = field(default_factory=dict)
    by_year: dict[str, dict[str, int]] = field(default_factory=dict)
    by_board: dict[str, dict[str, int]] = field(default_factory=dict)
    by_listing: dict[str, dict[str, int]] = field(default_factory=dict)
    by_st: dict[str, dict[str, int]] = field(default_factory=dict)
    by_category: dict[str, dict[str, int]] = field(default_factory=dict)
    by_primary_category: dict[str, dict[str, int]] = field(default_factory=dict)
    by_category_overlapping: bool = True

    @property
    def expected_eligible_pct(self) -> float:
        if self.expected_symbol_days <= 0:
            return 0.0
        return round(100.0 * self.eligible_symbol_days / self.expected_symbol_days, 4)

    @property
    def observed_eligible_pct(self) -> float:
        if self.present_symbol_days <= 0:
            return 0.0
        return round(100.0 * self.eligible_symbol_days / self.present_symbol_days, 4)

    @property
    def present_coverage_pct(self) -> float:
        if self.expected_symbol_days <= 0:
            return 0.0
        return round(100.0 * self.present_symbol_days / self.expected_symbol_days, 4)


@dataclass
class SuspensionStats:
    expected_days: int = 0
    daily_missing: int = 0
    volume_zero: int = 0
    suspend_d: int = 0
    missing_and_suspend: int = 0
    volume_zero_and_suspend: int = 0
    missing_not_in_suspend: int = 0
    volume_zero_not_in_suspend: int = 0
    suspend_with_volume: int = 0

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class AuditResult:
    stage: str
    start: date
    end: date
    coverage: CoverageTables
    suspension: SuspensionStats
    limit_match: int = 0
    limit_mismatch: int = 0
    limit_missing: int = 0
    limit_classification: dict[str, int] = field(default_factory=dict)
    missing_pre_close: int = 0
    rounding_only: int = 0
    special_rule: int = 0
    actionable_rule_mismatch: int = 0
    unresolved_limit: int = 0
    mismatches: list[LimitMismatch] = field(default_factory=list)
    pit_poison: dict[str, Any] = field(default_factory=dict)
    api: dict[str, int] = field(default_factory=dict)
    fetch_failures: list[dict[str, str]] = field(default_factory=list)
    verdict: str = "FAIL"
    verdict_reason: str = ""
    gaps: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        cov = self.coverage
        return {
            "stage": self.stage,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "expected_symbol_days": cov.expected_symbol_days,
            "present_symbol_days": cov.present_symbol_days,
            "eligible_symbol_days": cov.eligible_symbol_days,
            "ineligible_symbol_days": cov.ineligible_symbol_days,
            "untradable_symbol_days": cov.untradable_symbol_days,
            "eligible_coverage_pct": cov.expected_eligible_pct,
            "present_coverage_pct": cov.present_coverage_pct,
            "observed_bar_eligible_coverage_pct": cov.observed_eligible_pct,
            "by_year": cov.by_year,
            "by_board": cov.by_board,
            "by_listing": cov.by_listing,
            "by_st": cov.by_st,
            "by_primary_category": cov.by_primary_category,
            "by_category": cov.by_category,
            "by_category_overlapping": True,
            "reason_counts": cov.reason_counts,
            "suspension": self.suspension.to_dict(),
            "limit_match": self.limit_match,
            "limit_mismatch": self.limit_mismatch,
            "limit_missing": self.limit_missing,
            "limit_classification": dict(self.limit_classification),
            "missing_pre_close": self.missing_pre_close,
            "rounding_only": self.rounding_only,
            "special_rule": self.special_rule,
            "actionable_rule_mismatch": self.actionable_rule_mismatch,
            "unresolved_limit": self.unresolved_limit,
            "limit_mismatches": [
                {
                    "symbol": item.symbol,
                    "trade_date": item.trade_date.isoformat(),
                    "board": item.board,
                    "st_status": item.st_status,
                    "pre_close": item.pre_close,
                    "expected_up": item.expected_up,
                    "expected_down": item.expected_down,
                    "actual_up": item.actual_up,
                    "actual_down": item.actual_down,
                    "abs_diff_up": item.abs_diff_up,
                    "abs_diff_down": item.abs_diff_down,
                    "pct_rule_expected": item.pct_rule_expected,
                    "pct_rule_inferred_from_actual": item.pct_rule_inferred_from_actual,
                    "classification": item.classification,
                    "exclude_from_rule_validation": item.exclude_from_rule_validation,
                }
                for item in self.mismatches[:200]
            ],
            "pit_poison": self.pit_poison,
            "api": self.api,
            "fetch_failures": self.fetch_failures[:200],
            "verdict": self.verdict,
            "verdict_reason": self.verdict_reason,
            "gaps": self.gaps,
        }


def evaluate_snapshots(
    snapshots: list[SymbolDaySnapshot],
    *,
    present_dates: set[tuple[str, date]],
    boards: dict[str, str],
    listing: dict[str, str],
    categories: dict[str, tuple[str, ...]],
    primaries: dict[str, str] | None = None,
    gate: DataReadinessGate | None = None,
    empty_anomaly_days: set[date] | None = None,
) -> tuple[list[SymbolDayVerdict], CoverageTables]:
    gate = gate or DataReadinessGate()
    verdicts = [gate.evaluate(item) for item in snapshots]
    tables = CoverageTables()
    reason_counts: Counter[str] = Counter()
    anomaly_days = empty_anomaly_days or set()
    buckets = {
        "by_year": defaultdict(lambda: Counter()),
        "by_board": defaultdict(lambda: Counter()),
        "by_listing": defaultdict(lambda: Counter()),
        "by_st": defaultdict(lambda: Counter()),
        "by_category": defaultdict(lambda: Counter()),
        "by_primary_category": defaultdict(lambda: Counter()),
    }
    primaries = primaries or {}
    for snap, verdict in zip(snapshots, verdicts, strict=True):
        tables.expected_symbol_days += 1
        present = (snap.symbol, snap.trade_date) in present_dates
        if present:
            tables.present_symbol_days += 1
        if verdict.eligible:
            tables.eligible_symbol_days += 1
        else:
            tables.ineligible_symbol_days += 1
        if verdict.eligible and not verdict.tradable:
            tables.untradable_symbol_days += 1
        for reason in verdict.reasons:
            reason_counts[reason] += 1
        if snap.trade_date in anomaly_days:
            reason_counts[ST_EMPTY_DAY_ANOMALY] += 1
        keys = {
            "by_year": str(snap.trade_date.year),
            "by_board": boards.get(snap.symbol, "unknown"),
            "by_listing": listing.get(snap.symbol, "unknown"),
            "by_st": verdict.st_status,
        }
        for table_name, key in keys.items():
            _tally(buckets[table_name][key], present, verdict)
        primary = primaries.get(snap.symbol)
        if primary:
            _tally(buckets["by_primary_category"][primary], present, verdict)
        for category in categories.get(snap.symbol, ()):
            _tally(buckets["by_category"][category], present, verdict)
    tables.reason_counts = dict(reason_counts)
    tables.by_year = {key: dict(val) for key, val in sorted(buckets["by_year"].items())}
    tables.by_board = {key: dict(val) for key, val in sorted(buckets["by_board"].items())}
    tables.by_listing = {key: dict(val) for key, val in sorted(buckets["by_listing"].items())}
    tables.by_st = {key: dict(val) for key, val in sorted(buckets["by_st"].items())}
    tables.by_category = {key: dict(val) for key, val in sorted(buckets["by_category"].items())}
    tables.by_primary_category = {
        key: dict(val) for key, val in sorted(buckets["by_primary_category"].items())
    }
    return verdicts, tables


def empty_anomaly_impact(
    snapshots: list[SymbolDaySnapshot],
    verdicts: list[SymbolDayVerdict],
    *,
    present_dates: set[tuple[str, date]],
    anomaly_days: set[date],
) -> dict[str, Any]:
    """Exact Stage B impact of frozen/suspicious stock_st empty days. No estimates."""
    stats = {
        "dates": [day.isoformat() for day in sorted(anomaly_days)],
        "expected_symbol_days": 0,
        "present_symbol_days": 0,
        "ineligible_symbol_days": 0,
        "eligible_symbol_days": 0,
        "st_dependent_regime_days": 0,
        "unknown_status_days": 0,
        "normal_status_days": 0,
    }
    for snap, verdict in zip(snapshots, verdicts, strict=True):
        if snap.trade_date not in anomaly_days:
            continue
        stats["expected_symbol_days"] += 1
        if (snap.symbol, snap.trade_date) in present_dates:
            stats["present_symbol_days"] += 1
        if verdict.eligible:
            stats["eligible_symbol_days"] += 1
        else:
            stats["ineligible_symbol_days"] += 1
        if limit_depends_on_risk_warning(snap.symbol, snap.trade_date):
            stats["st_dependent_regime_days"] += 1
        if snap.st_status == "unknown":
            stats["unknown_status_days"] += 1
        if snap.st_status == "normal":
            stats["normal_status_days"] += 1
    return stats


def _tally(counter: Counter[str], present: bool, verdict: SymbolDayVerdict) -> None:
    counter["expected"] += 1
    if present:
        counter["present"] += 1
    if verdict.eligible:
        counter["eligible"] += 1
    else:
        counter["ineligible"] += 1
    if present:
        counter["observed_eligible"] += int(verdict.eligible)


def compare_limits(
    *,
    symbol: str,
    trade_date: date,
    board: str,
    st_status: str,
    pre_close: object,
    actual_up: object,
    actual_down: object,
    list_date: date | None = None,
) -> tuple[bool, LimitMismatch | None]:
    check = classify_limit_row(
        symbol=symbol,
        trade_date=trade_date,
        board=board,
        st_status=st_status,
        pre_close_raw=pre_close,
        actual_up_raw=actual_up,
        actual_down_raw=actual_down,
        list_date=list_date,
    )
    if check.matched:
        return True, None
    return False, LimitMismatch(
        symbol=check.symbol,
        trade_date=check.trade_date,
        board=check.board,
        st_status=check.st_status,
        pre_close=check.pre_close,
        expected_up=check.expected_up,
        expected_down=check.expected_down,
        actual_up=check.actual_up,
        actual_down=check.actual_down,
        abs_diff_up=check.abs_diff_up,
        abs_diff_down=check.abs_diff_down,
        pct_rule_expected=check.pct_rule_expected,
        pct_rule_inferred_from_actual=check.pct_rule_inferred_from_actual,
        classification=check.classification,
        exclude_from_rule_validation=check.exclude_from_rule_validation,
    )


def apply_limit_summary(result: AuditResult) -> AuditResult:
    summary = summarize_limit_classifications(
        [item.classification for item in result.mismatches]
    )
    result.limit_classification = dict(
        Counter(item.classification for item in result.mismatches)
    )
    result.missing_pre_close = summary["missing_pre_close"]
    result.rounding_only = summary["rounding_only"]
    result.special_rule = summary["special_rule"]
    result.actionable_rule_mismatch = summary["actionable_rule_mismatch"]
    result.unresolved_limit = summary["unresolved"]
    return result


def suspension_stats(
    *,
    expected: list[tuple[str, date]],
    bars: dict[tuple[str, date], dict],
    suspend_dates: set[tuple[str, date]],
) -> SuspensionStats:
    stats = SuspensionStats(expected_days=len(expected))
    for key in expected:
        bar = bars.get(key)
        missing = bar is None
        volume = None if bar is None else bar.get("volume")
        zero = volume is not None and float(volume) <= 0
        halted = key in suspend_dates
        if missing:
            stats.daily_missing += 1
        if zero:
            stats.volume_zero += 1
        if halted:
            stats.suspend_d += 1
        if missing and halted:
            stats.missing_and_suspend += 1
        if zero and halted:
            stats.volume_zero_and_suspend += 1
        if missing and not halted:
            stats.missing_not_in_suspend += 1
        if zero and not halted:
            stats.volume_zero_not_in_suspend += 1
        if halted and bar is not None and volume is not None and float(volume) > 0:
            stats.suspend_with_volume += 1
    return stats


def pit_poison_test(
    ohlcv: pl.DataFrame,
    factors: pl.DataFrame,
    *,
    symbols: list[str],
    cutoff: date,
    later: date,
    universe: HistoricalUniverse | None = None,
) -> dict[str, Any]:
    """Future adj events must not change canonical research results before cutoff."""
    if not symbols:
        return {
            "tested": 0,
            "verdict": "NOT_TESTED",
            "pit_stable": None,
            "poison_visible": None,
            "mismatches": [],
            "poison_symbols": [],
            "pass": False,
        }
    early_view = DataView.from_frames(ohlcv, factors, universe).as_of(cutoff)
    late_view = DataView.from_frames(ohlcv, factors, universe).as_of(later)
    pit_view = late_view.as_of(cutoff)
    mismatches: list[str] = []
    poison_visible: list[str] = []
    for symbol in symbols:
        early = _closes(early_view.adjusted_ohlcv(symbol=symbol))
        pit = _closes(pit_view.adjusted_ohlcv(symbol=symbol))
        late = _closes(late_view.adjusted_ohlcv(symbol=symbol, end=cutoff))
        if early != pit:
            mismatches.append(symbol)
        if early != late:
            poison_visible.append(symbol)
    pit_stable = not mismatches
    visible = bool(poison_visible)
    verdict = "PASS" if pit_stable and visible else "FAIL"
    return {
        "tested": len(symbols),
        "cutoff": cutoff.isoformat(),
        "later": later.isoformat(),
        "verdict": verdict,
        "pit_stable": pit_stable,
        "poison_visible": visible,
        "mismatches": mismatches,
        "poison_symbols": poison_visible,
        "pass": verdict == "PASS",
    }


def decide_verdict(
    coverage: CoverageTables,
    *,
    pit_verdict: str,
    api_failures: int,
    pit_required: bool = True,
    sample_zero_expected: int = 0,
) -> tuple[str, str, list[str]]:
    expected_pct = coverage.expected_eligible_pct
    observed_pct = coverage.observed_eligible_pct
    present_pct = coverage.present_coverage_pct
    gaps: list[str] = []
    reasons = coverage.reason_counts
    ranked = sorted(reasons.items(), key=lambda item: item[1], reverse=True)
    for code, _count in ranked[:8]:
        if code in {
            "MISSING_RAW_OHLC", "UNKNOWN_ST_STATUS", "UNKNOWN_LIFECYCLE",
            "MISSING_ADJUSTMENT", "FUTURE_ADJUSTMENT_RISK", "DUPLICATE_BAR",
            "MISSING_VOLUME", "INVALID_OHLC",
        }:
            gaps.append(code)
    gaps = gaps[:3]
    if sample_zero_expected > 0:
        return "FAIL", (
            f"{sample_zero_expected} actual sample members have 0 expected days in window"
        ), gaps or ["ZERO_EXPECTED_DAYS"]
    if api_failures and coverage.expected_symbol_days == 0:
        return "FAIL", "API failures prevented coverage measurement", gaps or ["API_FETCH_FAILED"]
    if pit_verdict == "FAIL":
        return "FAIL", "PIT adjustment poison test failed: future factors changed cutoff results", gaps
    coverage_verdict, reason = _coverage_verdict(expected_pct, observed_pct, present_pct)
    if pit_required and pit_verdict == "NOT_TESTED":
        if coverage_verdict == "PASS":
            return "PARTIAL", (
                "coverage is high but PIT poison is NOT_TESTED; Stage cannot PASS"
            ), [*gaps, "PIT_NOT_TESTED"][:3]
        extra = "; PIT poison NOT_TESTED"
        return coverage_verdict, reason + extra, [*gaps, "PIT_NOT_TESTED"][:3]
    return coverage_verdict, reason, gaps


def _coverage_verdict(
    expected_pct: float, observed_pct: float, present_pct: float,
) -> tuple[str, str]:
    if expected_pct >= 90 and abs(observed_pct - expected_pct) <= 10:
        return "PASS", (
            f"expected-day eligible {expected_pct}% and observed-bar eligible "
            f"{observed_pct}% are both high and consistent"
        )
    if observed_pct >= 90 and expected_pct < 80:
        return "PARTIAL", (
            f"observed-bar eligible {observed_pct}% is high but expected-day eligible "
            f"{expected_pct}% is materially lower (present coverage {present_pct}%). "
            "Cannot declare PASS."
        )
    if expected_pct >= 70 or observed_pct >= 70:
        return "PARTIAL", (
            f"eligible coverage is mixed: expected-day {expected_pct}%, "
            f"observed-bar {observed_pct}%"
        )
    return "FAIL", (
        f"eligible coverage is too low for a primary research source: "
        f"expected-day {expected_pct}%, observed-bar {observed_pct}%"
    )


def tradability_untradable_count(
    snapshots: list[SymbolDaySnapshot],
    verdicts: list[SymbolDayVerdict],
    universe: HistoricalUniverse,
) -> int:
    engine = TradabilityEngine(universe)
    untradable = 0
    for snap, verdict in zip(snapshots, verdicts, strict=True):
        if not verdict.eligible:
            continue
        bar = MarketBar(
            open=snap.raw_open,
            high=snap.raw_high,
            low=snap.raw_low,
            close=snap.raw_close,
            volume=snap.volume,
            raw_open=snap.raw_open,
            raw_high=snap.raw_high,
            raw_low=snap.raw_low,
            raw_close=snap.raw_close,
            previous_close=None,
        )
        decision = engine.can_buy(
            snap.symbol,
            snap.trade_date,
            TradabilityContext(bar=bar, asset_type="stock"),
        )
        if not decision.allowed:
            untradable += 1
    return untradable


def _closes(frame: pl.DataFrame) -> list[tuple[date, float]]:
    if frame.is_empty() or "close" not in frame.columns:
        return []
    date_col = "date" if "date" in frame.columns else "trade_date"
    out: list[tuple[date, float]] = []
    for row in frame.select(date_col, "close").iter_rows(named=True):
        day = parse_tushare_date(row[date_col])
        if day is None:
            continue
        out.append((day, round(float(row["close"]), 6)))
    return out

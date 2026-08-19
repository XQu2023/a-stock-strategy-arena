"""stock_st empty-day integrity: success+0 rows is not automatically NORMAL."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Literal

from app.price_limits import CHINEXT_REFORM_DATE

ST_EMPTY_DAY_ANOMALY = "ST_EMPTY_DAY_ANOMALY"
DATA_INCONSISTENT_RETRY = "DATA_INCONSISTENT_RETRY"

# Live-rechecked 2016-01-01 → 2026-08-18: success+0 rows, still 0 on retry.
# Frozen as UNKNOWN. Do not NORMAL / forward-fill / back-fill.
FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS = frozenset({
    date(2017, 1, 17),
    date(2017, 6, 23),
    date(2019, 4, 1),
    date(2019, 10, 24),
    date(2019, 11, 4),
    date(2019, 11, 28),
    date(2020, 1, 2),
    date(2020, 2, 20),
    date(2020, 2, 25),
    date(2020, 3, 16),
    date(2020, 4, 23),
    date(2020, 6, 18),
    date(2020, 7, 8),
    date(2020, 7, 20),
    date(2020, 8, 3),
    date(2020, 8, 4),
    date(2020, 8, 24),
    date(2020, 11, 20),
    date(2021, 1, 29),
    date(2021, 3, 16),
})

ZeroDayClass = Literal[
    "ISOLATED_ZERO_BETWEEN_NONZERO",
    "ZERO_BLOCK",
    "COVERAGE_BOUNDARY_ZERO",
    "UNVERIFIED_ZERO",
    "LEGITIMATE_ZERO",
]


@dataclass(frozen=True)
class ZeroDayDiagnostic:
    trade_date: date
    row_count: int
    previous_open_day: date | None
    previous_count: int | None
    next_open_day: date | None
    next_count: int | None
    classification: ZeroDayClass
    reason: str = ST_EMPTY_DAY_ANOMALY
    block_size: int = 1
    calendar_gap_before: bool = False
    calendar_gap_after: bool = False
    near_regime_change: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "trade_date": self.trade_date.isoformat(),
            "row_count": self.row_count,
            "previous_open_day": None if self.previous_open_day is None else self.previous_open_day.isoformat(),
            "previous_count": self.previous_count,
            "next_open_day": None if self.next_open_day is None else self.next_open_day.isoformat(),
            "next_count": self.next_count,
            "classification": self.classification,
            "reason": self.reason,
            "block_size": self.block_size,
            "calendar_gap_before": self.calendar_gap_before,
            "calendar_gap_after": self.calendar_gap_after,
            "near_regime_change": self.near_regime_change,
        }


@dataclass
class StockSTEmptyScan:
    total_open_days: int = 0
    nonzero_days: int = 0
    zero_days: list[date] = field(default_factory=list)
    missing_cache_days: list[date] = field(default_factory=list)
    failed_days: list[date] = field(default_factory=list)
    diagnostics: list[ZeroDayDiagnostic] = field(default_factory=list)
    suspicious_zero_days: list[date] = field(default_factory=list)
    legitimate_zero_days: list[date] = field(default_factory=list)
    zero_blocks: list[tuple[date, date, int]] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "total_open_days": self.total_open_days,
            "nonzero_days": self.nonzero_days,
            "zero_days": [day.isoformat() for day in self.zero_days],
            "missing_cache_days": [day.isoformat() for day in self.missing_cache_days],
            "failed_days": [day.isoformat() for day in self.failed_days],
            "suspicious_zero_days": [day.isoformat() for day in self.suspicious_zero_days],
            "legitimate_zero_days": [day.isoformat() for day in self.legitimate_zero_days],
            "zero_blocks": [
                {"start": start.isoformat(), "end": end.isoformat(), "length": length}
                for start, end, length in self.zero_blocks
            ],
            "diagnostics": [item.to_dict() for item in self.diagnostics],
        }


@dataclass
class StockSTRecheck:
    trade_date: date
    cached_count: int
    live_count: int
    inconsistent: bool
    reason: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "trade_date": self.trade_date.isoformat(),
            "cached_count": self.cached_count,
            "live_count": self.live_count,
            "inconsistent": self.inconsistent,
            "reason": self.reason,
        }


def _count_on(counts: dict[date, int], day: date | None) -> int | None:
    if day is None:
        return None
    if day not in counts:
        return None
    return counts[day]


def _zero_blocks(ordered: Sequence[date], zero: set[date]) -> list[tuple[date, date, int]]:
    blocks: list[tuple[date, date, int]] = []
    idx = 0
    while idx < len(ordered):
        day = ordered[idx]
        if day not in zero:
            idx += 1
            continue
        start = day
        end = day
        length = 1
        idx += 1
        while idx < len(ordered) and ordered[idx] in zero:
            end = ordered[idx]
            length += 1
            idx += 1
        if length >= 2:
            blocks.append((start, end, length))
    return blocks


def classify_zero_days(
    ordered_open_days: Sequence[date],
    counts: dict[date, int],
    *,
    legitimate_zero_days: set[date] | None = None,
) -> StockSTEmptyScan:
    """Classify successful empty days. Does not forward-fill or back-fill ST state."""
    proven = set(legitimate_zero_days or ())
    zero = [day for day in ordered_open_days if counts.get(day) == 0]
    nonzero = [day for day in ordered_open_days if (counts.get(day) or 0) > 0]
    missing = [day for day in ordered_open_days if day not in counts]
    scan = StockSTEmptyScan(
        total_open_days=len(ordered_open_days),
        nonzero_days=len(nonzero),
        zero_days=list(zero),
        missing_cache_days=missing,
        zero_blocks=_zero_blocks(ordered_open_days, set(zero)),
    )
    block_size_by_day: dict[date, int] = {}
    for start, end, length in scan.zero_blocks:
        for day in ordered_open_days:
            if start <= day <= end and day in set(zero):
                block_size_by_day[day] = length
    first_nonzero = min(nonzero) if nonzero else None
    last_nonzero = max(nonzero) if nonzero else None
    ordered = list(ordered_open_days)
    for pos, day in enumerate(ordered):
        if day not in set(zero):
            continue
        prev_day = ordered[pos - 1] if pos > 0 else None
        next_day = ordered[pos + 1] if pos + 1 < len(ordered) else None
        prev_count = _count_on(counts, prev_day)
        next_count = _count_on(counts, next_day)
        if day in proven:
            classification: ZeroDayClass = "LEGITIMATE_ZERO"
        elif (
            prev_count is not None
            and prev_count > 0
            and next_count is not None
            and next_count > 0
        ):
            classification = "ISOLATED_ZERO_BETWEEN_NONZERO"
        elif block_size_by_day.get(day, 1) >= 2:
            classification = "ZERO_BLOCK"
        elif prev_day is None or next_day is None or (
            first_nonzero is not None and day < first_nonzero
        ) or (
            last_nonzero is not None and day > last_nonzero
        ):
            classification = "COVERAGE_BOUNDARY_ZERO"
        else:
            classification = "UNVERIFIED_ZERO"
        diagnostic = ZeroDayDiagnostic(
            trade_date=day,
            row_count=0,
            previous_open_day=prev_day,
            previous_count=prev_count,
            next_open_day=next_day,
            next_count=next_count,
            classification=classification,
            reason="" if classification == "LEGITIMATE_ZERO" else ST_EMPTY_DAY_ANOMALY,
            block_size=block_size_by_day.get(day, 1),
            calendar_gap_before=prev_day is not None and (day - prev_day) > timedelta(days=1),
            calendar_gap_after=next_day is not None and (next_day - day) > timedelta(days=1),
            near_regime_change=abs((day - CHINEXT_REFORM_DATE).days) <= 3,
        )
        scan.diagnostics.append(diagnostic)
        if classification == "LEGITIMATE_ZERO":
            scan.legitimate_zero_days.append(day)
        else:
            scan.suspicious_zero_days.append(day)
    return scan

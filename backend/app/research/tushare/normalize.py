"""Build Phase 1 snapshots from Tushare tables. Reuse DataReadinessGate as-is."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from typing import Literal

import polars as pl

from app.research.gate import AdjustmentStatus, SymbolDaySnapshot
from app.research.tushare.mapping import (
    daily_to_raw_ohlcv,
    parse_tushare_date,
    resolve_st_status,
    st_coverage_start,
    st_kind_from_row,
)
from app.research.universe import InstrumentLifetime, NameInterval, RiskWarningInterval

LifecycleSource = Literal["authoritative", "inferred", "unknown"]


def lifetime_from_stock_basic(row: dict) -> InstrumentLifetime:
    symbol = str(row.get("ts_code") or row.get("symbol") or "")
    list_date = parse_tushare_date(row.get("list_date"))
    delist_date = parse_tushare_date(row.get("delist_date"))
    status_raw = str(row.get("list_status") or "").upper()
    if status_raw == "D" or delist_date is not None:
        status = "delisted"
    elif status_raw == "P":
        status = "suspended"
    elif status_raw == "L":
        status = "listed"
    else:
        status = "unknown"
    name = str(row.get("name") or "").strip()
    names = (NameInterval(name, list_date or date.min, None, source="historical"),) if name else ()
    list_source: LifecycleSource = "authoritative" if list_date is not None else "unknown"
    # Empty delist_date on a listed name is authoritative "still listed".
    # Missing delist_date on a delisted name is unknown — do not infer from last bar.
    if status_raw == "D" and delist_date is None:
        delist_source: LifecycleSource = "unknown"
        delist_known = False
    else:
        delist_source = "authoritative"
        delist_known = True
    return InstrumentLifetime(
        symbol=symbol,
        asset_type="stock",
        list_date=list_date,
        delist_date=delist_date,
        list_date_known=list_date is not None,
        delist_date_known=delist_known,
        names=names,
        names_known=bool(names),
        risk_warnings=(),
        risk_warnings_known=False,
        status=status,  # type: ignore[arg-type]
        list_date_source=list_source,
        delist_date_source=delist_source,
    )


def attach_st_intervals(
    lifetime: InstrumentLifetime,
    intervals: tuple[RiskWarningInterval, ...],
    *,
    known: bool,
) -> InstrumentLifetime:
    return InstrumentLifetime(
        symbol=lifetime.symbol,
        asset_type=lifetime.asset_type,
        list_date=lifetime.list_date,
        delist_date=lifetime.delist_date,
        list_date_known=lifetime.list_date_known,
        delist_date_known=lifetime.delist_date_known,
        names=lifetime.names,
        names_known=lifetime.names_known,
        risk_warnings=intervals,
        risk_warnings_known=known,
        status=lifetime.status,
        list_date_source=lifetime.list_date_source,
        delist_date_source=lifetime.delist_date_source,
    )


def expected_days(
    trading_days: Sequence[date],
    *,
    list_date: date | None,
    delist_date: date | None,
    study_start: date,
    study_end: date,
) -> list[date]:
    start = study_start
    if list_date is not None:
        start = max(start, list_date)
    end = study_end
    if delist_date is not None:
        end = min(end, delist_date - timedelta(days=1))
    if start > end:
        return []
    return [day for day in trading_days if start <= day <= end]


def st_index(rows: pl.DataFrame) -> dict[date, str]:
    out: dict[date, str] = {}
    if rows.is_empty():
        return out
    for row in rows.iter_rows(named=True):
        day = parse_tushare_date(row.get("trade_date"))
        if day is None:
            continue
        out[day] = st_kind_from_row(row.get("name"), row.get("type"))
    return out


def duplicate_dates(frame: pl.DataFrame, date_col: str = "date") -> set[date]:
    if frame.is_empty() or date_col not in frame.columns:
        return set()
    counts = frame.group_by(date_col).len().rename({"len": "n"})
    return {
        parse_tushare_date(row[date_col])
        for row in counts.filter(pl.col("n") > 1).iter_rows(named=True)
        if parse_tushare_date(row[date_col]) is not None
    }


def adjustment_status_for_day(
    *,
    has_any_factor: bool,
    pit_factor: float | None,
) -> AdjustmentStatus:
    if not has_any_factor:
        return "missing"
    if pit_factor is None:
        return "missing"
    return "pit"


def build_snapshots(
    *,
    symbol: str,
    lifetime: InstrumentLifetime,
    expected: Sequence[date],
    daily: pl.DataFrame,
    st_rows: pl.DataFrame,
    st_query_ok: bool,
    st_coverage_complete: bool,
    study_end: date,
    adj_by_date: dict[date, float],
    st_complete_days: set[date] | None = None,
) -> list[SymbolDaySnapshot]:
    raw = daily_to_raw_ohlcv(daily) if not daily.is_empty() else daily_to_raw_ohlcv(pl.DataFrame())
    bars = {
        row["date"]: row
        for row in raw.iter_rows(named=True)
        if row.get("date") is not None
    }
    dups = duplicate_dates(raw)
    kinds = st_index(st_rows)
    observed = list(kinds)
    coverage_start = st_coverage_start(observed)
    has_factor = bool(adj_by_date)
    snapshots: list[SymbolDaySnapshot] = []
    for day in expected:
        bar = bars.get(day)
        pit_factor = _pit_factor(adj_by_date, day)
        day_ok = (
            day in st_complete_days
            if st_complete_days is not None
            else (st_query_ok and st_coverage_complete)
        )
        st_status, st_known, _prov = resolve_st_status(
            trade_date=day,
            query_ok=day_ok,
            coverage_complete=day_ok,
            coverage_start=coverage_start,
            coverage_end=study_end if day_ok else None,
            row_kind=kinds.get(day),  # type: ignore[arg-type]
        )
        snapshots.append(SymbolDaySnapshot(
            symbol=symbol,
            trade_date=day,
            asset_type="stock",
            raw_open=_opt_float(bar.get("raw_open") if bar else None),
            raw_high=_opt_float(bar.get("raw_high") if bar else None),
            raw_low=_opt_float(bar.get("raw_low") if bar else None),
            raw_close=_opt_float(bar.get("raw_close") if bar else None),
            volume=_opt_float(bar.get("volume") if bar else None),
            list_date=lifetime.list_date,
            delist_date=lifetime.delist_date,
            list_date_source=lifetime.list_date_source,
            delist_date_source=lifetime.delist_date_source,
            st_status=st_status,
            st_known=st_known,
            adjustment=adjustment_status_for_day(
                has_any_factor=has_factor, pit_factor=pit_factor,
            ),
            duplicate=day in dups,
        ))
    return snapshots


def _pit_factor(adj_by_date: dict[date, float], day: date) -> float | None:
    if not adj_by_date:
        return None
    if day in adj_by_date:
        return adj_by_date[day]
    earlier = [key for key in adj_by_date if key <= day]
    if not earlier:
        return None
    return adj_by_date[max(earlier)]


def _opt_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return number


def listed_vs_delisted(lifetime: InstrumentLifetime) -> str:
    if lifetime.delist_date is not None or lifetime.status == "delisted":
        return "delisted"
    return "listed"

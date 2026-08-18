"""Data Readiness Gate: symbol-day research eligibility before canonical backtest.

Fail closed. A halt or volume=0 day is untradable but not a permanent delist.
Missing raw prices never fall back to full-sample adjusted OHLC.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import numpy as np
import polars as pl

from app.price_limits import limit_depends_on_risk_warning
from app.research.universe import HistoricalUniverse, InstrumentLifetime

AssetType = Literal["stock", "etf"]
Eligibility = Literal["eligible", "ineligible"]
ResearchEligibility = Eligibility
LifecycleSource = Literal["authoritative", "inferred", "unknown"]
AdjustmentStatus = Literal["identity", "pit", "missing", "future_risk"]

MISSING_RAW_OHLC = "MISSING_RAW_OHLC"
MISSING_VOLUME = "MISSING_VOLUME"
UNKNOWN_LIFECYCLE = "UNKNOWN_LIFECYCLE"
INFERRED_LIFECYCLE = "INFERRED_LIFECYCLE"
UNKNOWN_ST_STATUS = "UNKNOWN_ST_STATUS"
FUTURE_ADJUSTMENT_RISK = "FUTURE_ADJUSTMENT_RISK"
MISSING_ADJUSTMENT = "MISSING_ADJUSTMENT"
ADJUSTMENT_IDENTITY = "ADJUSTMENT_IDENTITY"
INVALID_OHLC = "INVALID_OHLC"
DUPLICATE_BAR = "DUPLICATE_BAR"
SUSPENDED = "SUSPENDED"
NOT_LISTED = "NOT_LISTED"
DELISTED = "DELISTED"

BLOCKING_REASONS = frozenset({
    MISSING_RAW_OHLC,
    MISSING_VOLUME,
    UNKNOWN_LIFECYCLE,
    UNKNOWN_ST_STATUS,
    FUTURE_ADJUSTMENT_RISK,
    MISSING_ADJUSTMENT,
    INVALID_OHLC,
    DUPLICATE_BAR,
    NOT_LISTED,
    DELISTED,
})


@dataclass(frozen=True)
class SymbolDaySnapshot:
    symbol: str
    trade_date: date
    asset_type: AssetType = "stock"
    raw_open: float | None = None
    raw_high: float | None = None
    raw_low: float | None = None
    raw_close: float | None = None
    volume: float | None = None
    list_date: date | None = None
    delist_date: date | None = None
    list_date_source: LifecycleSource = "unknown"
    delist_date_source: LifecycleSource = "unknown"
    st_status: str = "unknown"
    st_known: bool = False
    adjustment: AdjustmentStatus = "identity"
    duplicate: bool = False


@dataclass(frozen=True)
class SymbolDayVerdict:
    symbol: str
    trade_date: date
    eligibility: Eligibility
    tradable: bool
    reasons: tuple[str, ...]
    lifecycle_source: LifecycleSource
    st_status: str
    adjustment: AdjustmentStatus

    @property
    def eligible(self) -> bool:
        return self.eligibility == "eligible"


@dataclass
class DataReadinessReport:
    start: date | None
    end: date | None
    eligible_symbol_days: int = 0
    ineligible_symbol_days: int = 0
    untradable_symbol_days: int = 0
    present_symbol_days: int = 0
    reason_counts: dict[str, int] = field(default_factory=dict)
    by_asset_type: dict[str, dict[str, int]] = field(default_factory=dict)
    coverage_pct: float = 0.0

    def to_dict(self) -> dict:
        return {
            "start": self.start.isoformat() if self.start else None,
            "end": self.end.isoformat() if self.end else None,
            "eligible_symbol_days": self.eligible_symbol_days,
            "ineligible_symbol_days": self.ineligible_symbol_days,
            "untradable_symbol_days": self.untradable_symbol_days,
            "present_symbol_days": self.present_symbol_days,
            "eligible_coverage_pct": self.coverage_pct,
            "reason_counts": dict(self.reason_counts),
            "by_asset_type": dict(self.by_asset_type),
        }


class DataReadinessGate:
    """Canonical research may not emit signal/order/fill/PnL on ineligible days."""

    def evaluate(self, snapshot: SymbolDaySnapshot) -> SymbolDayVerdict:
        reasons: list[str] = []
        if snapshot.duplicate:
            reasons.append(DUPLICATE_BAR)
        raw_ok = all(
            _valid_price(value)
            for value in (
                snapshot.raw_open, snapshot.raw_high, snapshot.raw_low, snapshot.raw_close,
            )
        )
        if not raw_ok:
            reasons.append(MISSING_RAW_OHLC)
        elif not _valid_ohlc(
            snapshot.raw_open, snapshot.raw_high, snapshot.raw_low, snapshot.raw_close,
        ):
            reasons.append(INVALID_OHLC)
        volume_state = _volume_state(snapshot.volume)
        if volume_state == "missing":
            reasons.append(MISSING_VOLUME)
        elif volume_state == "zero":
            reasons.append(SUSPENDED)

        lifecycle = snapshot.list_date_source
        if snapshot.list_date is None:
            reasons.append(UNKNOWN_LIFECYCLE)
            lifecycle = "unknown"
        elif (
            snapshot.list_date_source in {"inferred", "unknown"}
            or snapshot.delist_date_source == "inferred"
        ):
            reasons.append(INFERRED_LIFECYCLE)
            lifecycle = "inferred"
        if snapshot.list_date is not None and snapshot.trade_date < snapshot.list_date:
            reasons.append(NOT_LISTED)
        if snapshot.delist_date is not None and snapshot.trade_date >= snapshot.delist_date:
            reasons.append(DELISTED)

        st_status = snapshot.st_status
        if snapshot.asset_type == "etf":
            st_status = "not_applicable"
        elif not snapshot.st_known:
            st_status = "unknown"
            if limit_depends_on_risk_warning(snapshot.symbol, snapshot.trade_date):
                reasons.append(UNKNOWN_ST_STATUS)

        if snapshot.adjustment == "future_risk":
            reasons.append(FUTURE_ADJUSTMENT_RISK)
        elif snapshot.adjustment == "missing":
            reasons.append(MISSING_ADJUSTMENT)
        elif snapshot.adjustment == "identity":
            reasons.append(ADJUSTMENT_IDENTITY)

        blocking = tuple(reason for reason in reasons if reason in BLOCKING_REASONS)
        eligibility: Eligibility = "ineligible" if blocking else "eligible"
        tradable = eligibility == "eligible" and volume_state == "ok" and SUSPENDED not in reasons
        return SymbolDayVerdict(
            symbol=snapshot.symbol,
            trade_date=snapshot.trade_date,
            eligibility=eligibility,
            tradable=tradable,
            reasons=tuple(dict.fromkeys(reasons)),
            lifecycle_source=lifecycle,
            st_status=st_status,
            adjustment=snapshot.adjustment,
        )

    def evaluate_frame(self, frame: pl.DataFrame, *, asset_type: AssetType = "stock") -> list[SymbolDayVerdict]:
        if frame.is_empty():
            return []
        required = {"symbol", "date"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"readiness frame missing columns: {sorted(missing)}")
        counts = (
            frame.group_by(["symbol", "date"])
            .len()
            .rename({"len": "n"})
        )
        duplicates = {
            (str(row["symbol"]), _as_date(row["date"]))
            for row in counts.filter(pl.col("n") > 1).iter_rows(named=True)
        }
        verdicts: list[SymbolDayVerdict] = []
        for row in frame.iter_rows(named=True):
            symbol = str(row["symbol"])
            trade_date = _as_date(row["date"])
            snapshot = SymbolDaySnapshot(
                symbol=symbol,
                trade_date=trade_date,
                asset_type=asset_type,  # type: ignore[arg-type]
                raw_open=_optional_float(row.get("raw_open")),
                raw_high=_optional_float(row.get("raw_high")),
                raw_low=_optional_float(row.get("raw_low")),
                raw_close=_optional_float(row.get("raw_close")),
                volume=_optional_float(row.get("volume")),
                list_date=_as_date(row["list_date"]) if row.get("list_date") else None,
                delist_date=_as_date(row["delist_date"]) if row.get("delist_date") else None,
                list_date_source=row.get("list_date_source") or "unknown",
                delist_date_source=row.get("delist_date_source") or "unknown",
                st_status=str(row.get("st_status") or "unknown"),
                st_known=bool(row.get("st_known", False)),
                adjustment=row.get("adjustment") or "identity",
                duplicate=(symbol, trade_date) in duplicates,
            )
            verdicts.append(self.evaluate(snapshot))
        return verdicts


def evaluate_market_matrix(
    *,
    symbols: tuple[str, ...],
    dates: list[date],
    asset_type: str,
    raw_open: np.ndarray,
    raw_high: np.ndarray,
    raw_low: np.ndarray,
    raw_close: np.ndarray,
    volume: np.ndarray,
    universe: HistoricalUniverse | None,
    lifetimes: tuple[InstrumentLifetime, ...] = (),
    adjustment: AdjustmentStatus = "identity",
) -> tuple[np.ndarray, np.ndarray, DataReadinessReport]:
    """Vector-friendly loop over a compact matrix. Returns eligible, tradable masks."""
    gate = DataReadinessGate()
    n_time, n_asset = raw_close.shape
    eligible = np.zeros((n_time, n_asset), dtype=np.uint8)
    tradable = np.zeros((n_time, n_asset), dtype=np.uint8)
    reason_counts: Counter[str] = Counter()
    by_type: dict[str, Counter[str]] = {
        "stock": Counter(),
        "etf": Counter(),
    }
    lifetime_by_symbol = {item.symbol: item for item in lifetimes}
    present_days = 0
    untradable_days = 0
    resolved_type: AssetType = "etf" if asset_type == "etf" else "stock"

    for time_id, day in enumerate(dates):
        for asset_id, symbol in enumerate(symbols):
            lifetime = lifetime_by_symbol.get(symbol)
            record = universe.get(symbol, day) if universe is not None else None
            st_known = False
            st_status = "unknown"
            cell_type: AssetType = resolved_type
            if lifetime is not None:
                cell_type = lifetime.asset_type
            if cell_type == "etf":
                st_known = True
                st_status = "not_applicable"
            elif record is not None:
                st_known = record.risk_warning_known
                st_status = record.risk_warning_kind
            elif universe is not None:
                membership = universe.membership(symbol, day)
                if membership.record is not None:
                    st_known = membership.record.risk_warning_known
                    st_status = membership.record.risk_warning_kind
            list_date = lifetime.list_date if lifetime is not None else None
            delist_date = lifetime.delist_date if lifetime is not None else None
            list_source: LifecycleSource = getattr(lifetime, "list_date_source", "unknown") if lifetime else "unknown"
            delist_source: LifecycleSource = getattr(lifetime, "delist_date_source", "unknown") if lifetime else "unknown"
            snapshot = SymbolDaySnapshot(
                symbol=symbol,
                trade_date=day,
                asset_type=cell_type,
                raw_open=_cell(raw_open, time_id, asset_id),
                raw_high=_cell(raw_high, time_id, asset_id),
                raw_low=_cell(raw_low, time_id, asset_id),
                raw_close=_cell(raw_close, time_id, asset_id),
                volume=_cell(volume, time_id, asset_id),
                list_date=list_date,
                delist_date=delist_date,
                list_date_source=list_source,
                delist_date_source=delist_source,
                st_status=st_status,
                st_known=st_known,
                adjustment=adjustment,
            )
            if not _cell_present(snapshot):
                continue
            present_days += 1
            verdict = gate.evaluate(snapshot)
            for reason in verdict.reasons:
                reason_counts[reason] += 1
            bucket = by_type.setdefault(cell_type, Counter())
            if verdict.eligible:
                eligible[time_id, asset_id] = 1
                bucket["eligible"] += 1
                if verdict.tradable:
                    tradable[time_id, asset_id] = 1
                    bucket["tradable"] += 1
                else:
                    untradable_days += 1
                    bucket["untradable"] += 1
            else:
                bucket["ineligible"] += 1

    ineligible_days = int(present_days - int(eligible.sum()))
    coverage = (float(eligible.sum()) / present_days * 100.0) if present_days else 0.0
    report = DataReadinessReport(
        start=dates[0] if dates else None,
        end=dates[-1] if dates else None,
        eligible_symbol_days=int(eligible.sum()),
        ineligible_symbol_days=ineligible_days,
        untradable_symbol_days=untradable_days,
        present_symbol_days=present_days,
        reason_counts=dict(reason_counts),
        by_asset_type={
            name: dict(counts) for name, counts in by_type.items() if counts
        },
        coverage_pct=round(coverage, 4),
    )
    return eligible, tradable, report


def _valid_price(value: float | None) -> bool:
    if value is None:
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(number) and number > 0)


def _valid_ohlc(open_, high, low, close) -> bool:
    prices = (float(open_), float(high), float(low), float(close))
    if any(price <= 0 or not np.isfinite(price) for price in prices):
        return False
    open_px, high_px, low_px, close_px = prices
    return high_px >= low_px and high_px + 1e-9 >= max(open_px, close_px) and low_px - 1e-9 <= min(open_px, close_px)


def _volume_state(volume: float | None) -> Literal["ok", "zero", "missing"]:
    if volume is None:
        return "missing"
    try:
        number = float(volume)
    except (TypeError, ValueError):
        return "missing"
    if not np.isfinite(number):
        return "missing"
    if number <= 0:
        return "zero"
    return "ok"


def _optional_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def _as_date(value: object) -> date:
    if type(value) is date:
        return value
    return date.fromisoformat(str(value)[:10])


def _cell(matrix: np.ndarray, time_id: int, asset_id: int) -> float | None:
    value = float(matrix[time_id, asset_id])
    if not np.isfinite(value):
        return None
    return value


def _cell_present(snapshot: SymbolDaySnapshot) -> bool:
    return any(
        value is not None
        for value in (
            snapshot.raw_open, snapshot.raw_high, snapshot.raw_low, snapshot.raw_close, snapshot.volume,
        )
    )

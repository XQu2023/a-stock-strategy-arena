"""A-share price-limit rules shared by indicators, backtests, and APIs.

Percentages come from a point-in-time regime table, not from ticker prefix alone.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

# --- Board existence (listing start) ---
CHINEXT_BOARD_START = date(2009, 10, 30)
STAR_BOARD_START = date(2019, 7, 22)
BJ_BOARD_START = date(2021, 11, 15)

# --- Regime effective dates (first session of the new rule) ---
# ChiNext registration-system reform: last 10% session 2020-08-21, first 20% 2020-08-24.
CHINEXT_REFORM_DATE = date(2020, 8, 24)
CHINEXT_REFORM_LAST_LEGACY_DATE = date(2020, 8, 21)
MAIN_BOARD_ST_LIMIT_CHANGE_DATE = date(2026, 7, 6)

MAIN_BOARD_LIMIT = 0.10
LEGACY_MAIN_BOARD_ST_LIMIT = 0.05
GROWTH_BOARD_LIMIT = 0.20
BEIJING_BOARD_LIMIT = 0.30
CHINEXT_LEGACY_LIMIT = 0.10
CHINEXT_LEGACY_ST_LIMIT = 0.05

KNOWN_LIMIT_PCTS = (0.05, 0.10, 0.20, 0.30)


@dataclass(frozen=True)
class LimitRegime:
    """One PIT band. st_depends means ST/normal use different percentages."""

    key: str
    limit_pct: float
    st_limit_pct: float
    st_depends: bool


# (board, start_inclusive, end_exclusive, regime). First matching row wins.
_LIMIT_REGIMES: tuple[tuple[str, date | None, date | None, LimitRegime], ...] = (
    ("bj", BJ_BOARD_START, None, LimitRegime("BJ_REGIME", 0.30, 0.30, False)),
    ("star", STAR_BOARD_START, None, LimitRegime("STAR_REGIME", 0.20, 0.20, False)),
    (
        "chinext",
        None,
        CHINEXT_REFORM_DATE,
        LimitRegime("CHINEXT_PRE_2020_REGIME", 0.10, 0.05, True),
    ),
    (
        "chinext",
        CHINEXT_REFORM_DATE,
        None,
        LimitRegime("CHINEXT_POST_REFORM_REGIME", 0.20, 0.20, False),
    ),
    (
        "main",
        None,
        MAIN_BOARD_ST_LIMIT_CHANGE_DATE,
        LimitRegime("NORMAL_MAIN_10PCT", 0.10, 0.05, True),
    ),
    (
        "main",
        MAIN_BOARD_ST_LIMIT_CHANGE_DATE,
        None,
        LimitRegime("NORMAL_MAIN_10PCT", 0.10, 0.10, False),
    ),
)


def is_risk_warning_name(name: str | None) -> bool:
    return "ST" in str(name or "").upper()


def board_kind(symbol: str) -> str:
    """Board identity from listing code. Not a percentage."""
    code = str(symbol or "")
    if code.endswith(".BJ"):
        return "bj"
    if code.startswith(("688", "689")):
        return "star"
    if code.startswith(("300", "301")):
        return "chinext"
    return "main"


def resolve_limit_regime(symbol: str, trade_date: date) -> LimitRegime:
    kind = board_kind(symbol)
    for board, start, end, regime in _LIMIT_REGIMES:
        if board != kind:
            continue
        if start is not None and trade_date < start:
            continue
        if end is not None and trade_date >= end:
            continue
        return regime
    return LimitRegime("UNKNOWN_RULE", MAIN_BOARD_LIMIT, MAIN_BOARD_LIMIT, False)


def board_limit_pct(symbol: str, trade_date: date | None = None) -> float:
    """Normal-share (non-ST) band as of trade_date. None = current rules."""
    day = trade_date if trade_date is not None else date.max
    return resolve_limit_regime(symbol, day).limit_pct


def limit_depends_on_risk_warning(symbol: str, trade_date: date) -> bool:
    """True only when ST vs normal changes the limit percentage on that day."""
    return resolve_limit_regime(symbol, trade_date).st_depends


def price_limit_pct(
    symbol: str,
    trade_date: date,
    *,
    is_risk_warning: bool = False,
) -> float:
    regime = resolve_limit_regime(symbol, trade_date)
    if is_risk_warning:
        return regime.st_limit_pct
    return regime.limit_pct


def polars_price_limit_pct(
    symbol: pl.Expr,
    trade_date: pl.Expr,
    is_risk_warning: pl.Expr,
) -> pl.Expr:
    """Return a vectorized Polars expression for the effective daily limit."""
    is_growth = symbol.str.starts_with("300") | symbol.str.starts_with("301")
    star_prefix = symbol.str.starts_with("688") | symbol.str.starts_with("689")
    bj_prefix = symbol.str.ends_with(".BJ")
    is_star = star_prefix & (trade_date >= pl.lit(STAR_BOARD_START))
    is_beijing = bj_prefix & (trade_date >= pl.lit(BJ_BOARD_START))
    is_st = is_risk_warning.fill_null(False)
    chinext_legacy = is_growth & (trade_date < pl.lit(CHINEXT_REFORM_DATE))
    chinext_new = is_growth & (trade_date >= pl.lit(CHINEXT_REFORM_DATE))
    legacy_main_st = (
        is_st
        & ~is_growth
        & ~star_prefix
        & ~bj_prefix
        & (trade_date < pl.lit(MAIN_BOARD_ST_LIMIT_CHANGE_DATE))
    )
    return (
        pl.when(is_beijing).then(BEIJING_BOARD_LIMIT)
        .when(is_star).then(GROWTH_BOARD_LIMIT)
        .when(chinext_legacy & is_st).then(CHINEXT_LEGACY_ST_LIMIT)
        .when(chinext_legacy).then(CHINEXT_LEGACY_LIMIT)
        .when(chinext_new).then(GROWTH_BOARD_LIMIT)
        .when(legacy_main_st).then(LEGACY_MAIN_BOARD_ST_LIMIT)
        .otherwise(MAIN_BOARD_LIMIT)
        .cast(pl.Float64)
    )


def polars_is_risk_warning_name(name: pl.Expr) -> pl.Expr:
    """Return whether an instrument name contains the ST risk-warning marker."""
    return name.fill_null("").str.to_uppercase().str.contains("ST", literal=True)


def polars_limit_price(previous: pl.Expr, limit_pct: pl.Expr, *, up: bool) -> pl.Expr:
    """Calculate exchange half-up prices with integer-cent arithmetic."""
    sign = 1 if up else -1
    numerator = ((1 + sign * limit_pct) * 100).round(0).cast(pl.Int64)
    cents = (previous * 100 + 0.5).floor().cast(pl.Int64)
    return ((cents * numerator + 50) // 100) / 100


def numpy_limit_pct_vectors(
    symbols: Sequence[str],
    names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return pre/post 2026-07-06 vectors at *current* board bands.

    ChiNext 2019 vs 2020 is handled by :func:`write_numpy_price_limit_matrix`,
    not by this two-vector helper.
    """
    current = np.fromiter(
        (board_limit_pct(str(symbol), date.max) for symbol in symbols),
        dtype=np.float64,
        count=len(symbols),
    )
    legacy = current.copy()
    for asset_id, (symbol, name) in enumerate(zip(symbols, names, strict=True)):
        if board_kind(symbol) == "main" and is_risk_warning_name(name):
            legacy[asset_id] = LEGACY_MAIN_BOARD_ST_LIMIT
    return legacy, current


def numpy_limit_pct_row(
    trade_date: date,
    symbols: Sequence[str],
    names: Sequence[str],
) -> np.ndarray:
    """PIT limit percentage vector for one session."""
    return np.fromiter(
        (
            price_limit_pct(
                str(symbol),
                trade_date,
                is_risk_warning=is_risk_warning_name(name),
            )
            for symbol, name in zip(symbols, names, strict=True)
        ),
        dtype=np.float64,
        count=len(symbols),
    )


def numpy_price_limit_matrix(
    trading_dates: Sequence[date],
    symbols: Sequence[str],
    names: Sequence[str],
) -> np.ndarray:
    """Build a float32 time-by-asset matrix only for strategies that request it."""
    result = np.empty((len(trading_dates), len(symbols)), dtype=np.float32)
    return write_numpy_price_limit_matrix(result, trading_dates, symbols, names)


def write_numpy_price_limit_matrix(
    target: np.ndarray,
    trading_dates: Sequence[date],
    symbols: Sequence[str],
    names: Sequence[str],
    *,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """Write date-aware limits directly into an existing matrix or memmap."""
    expected_shape = (len(trading_dates), len(symbols))
    if target.shape != expected_shape:
        raise ValueError("price-limit output shape mismatch")
    if valid is not None and valid.shape != expected_shape:
        raise ValueError("price-limit validity mask shape mismatch")

    kinds = np.array([board_kind(str(symbol)) for symbol in symbols])
    st_flags = np.array([is_risk_warning_name(name) for name in names], dtype=bool)
    for time_id, day in enumerate(trading_dates):
        row = np.empty(len(symbols), dtype=np.float64)
        for kind in ("main", "chinext", "star", "bj"):
            mask = kinds == kind
            if not mask.any():
                continue
            probe = next(symbol for symbol, flag in zip(symbols, mask, strict=True) if flag)
            regime = resolve_limit_regime(probe, day)
            row[mask] = np.where(st_flags[mask], regime.st_limit_pct, regime.limit_pct)
        target[time_id] = row.astype(np.float32, copy=False)
    if valid is not None:
        target[~valid] = np.nan
    return target


def numpy_limit_price(
    previous: np.ndarray,
    limit_pct: np.ndarray,
    *,
    up: bool,
) -> np.ndarray:
    """NumPy counterpart of :func:`polars_limit_price`."""
    sign = 1 if up else -1
    numerator = np.rint((1.0 + sign * limit_pct) * 100.0).astype(np.int64)
    result = np.full(previous.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(previous)
    cents = np.floor(previous[finite] * 100.0 + 0.5).astype(np.int64)
    result[finite] = (
        ((cents * numerator[finite] + 50) // 100).astype(np.float64) / 100.0
    )
    return result

"""Canonical research view on MarketDataMatrix.

Load raw OHLCV, apply point-in-time forward adj as of the evaluation cutoff,
rebuild tradable/limit flags without current-name ST leakage, and mask days
outside HistoricalUniverse membership.
"""
from __future__ import annotations

from datetime import date
from types import MappingProxyType

import numpy as np
import polars as pl

from app.backtest.matrix import MarketDataMatrix, _limit_lock_matrices, _make_read_only
from app.research.gate import DataReadinessReport
from app.research.pit import DataView
from app.research.tradability import integrity_tradable_matrix
from app.research.universe import HistoricalUniverse


def matrix_dates(market: MarketDataMatrix) -> list[date]:
    return [date.fromisoformat(label[:10]) for label in market.timestamp_labels]


def present_mask(market: MarketDataMatrix) -> np.ndarray:
    return (
        np.isfinite(market.open)
        | np.isfinite(market.high)
        | np.isfinite(market.low)
        | np.isfinite(market.close)
        | np.isfinite(market.volume)
    )


def raw_price_matrix(market: MarketDataMatrix, name: str) -> np.ndarray:
    """Return the named raw field. Never fall back to adjusted/enriched OHLC."""
    values = market.fields.get(name)
    if values is None:
        return np.full(market.shape, np.nan, dtype=np.float64)
    return np.array(values, copy=True)


def use_raw_ohlcv(market: MarketDataMatrix) -> MarketDataMatrix:
    """Research prices are raw. Missing raw_* stays NaN; no adj-close fallback."""
    open_ = raw_price_matrix(market, "raw_open")
    high = raw_price_matrix(market, "raw_high")
    low = raw_price_matrix(market, "raw_low")
    close = raw_price_matrix(market, "raw_close")
    fields = {name: np.array(values, copy=True) for name, values in market.fields.items()}
    fields["raw_open"] = open_
    fields["raw_high"] = high
    fields["raw_low"] = low
    fields["raw_close"] = close
    tradable = integrity_tradable_matrix(open_, high, low, close, market.volume)
    names = tuple("" for _ in market.symbols)
    up, down = _limit_lock_matrices(
        close,
        close,
        present_mask(market),
        matrix_dates(market),
        list(market.symbols),
        list(names),
        {"limit_up": np.full(len(market.symbols), np.nan, dtype=np.float32),
         "limit_down": np.full(len(market.symbols), np.nan, dtype=np.float32)},
        apply_latest_limits=False,
    )
    return _rebuild_market(
        market,
        open_=open_,
        high=high,
        low=low,
        close=close,
        tradable=tradable,
        limit_up=up,
        limit_down=down,
        names=names,
        fields=fields,
    )


def finalize_canonical_market(
    market: MarketDataMatrix,
    cutoff: date,
    *,
    adj_factors: pl.DataFrame | None = None,
    universe: HistoricalUniverse | None = None,
    asset_type: str = "stock",
    lifetimes: tuple = (),
) -> tuple[MarketDataMatrix, DataReadinessReport]:
    """PIT adj as of cutoff, then Gate masks ineligible symbol-days."""
    from app.research.gate import evaluate_market_matrix

    factors = adj_factors if adj_factors is not None else pl.DataFrame()
    base = use_raw_ohlcv(market)
    adjusted = _pit_adjust(base, cutoff, factors)
    dates = matrix_dates(adjusted)
    raw_open = raw_price_matrix(adjusted, "raw_open")
    raw_high = raw_price_matrix(adjusted, "raw_high")
    raw_low = raw_price_matrix(adjusted, "raw_low")
    raw_close = raw_price_matrix(adjusted, "raw_close")
    adjustment = "identity" if factors.is_empty() else "pit"
    resolved_lifetimes = lifetimes
    if not resolved_lifetimes and universe is not None:
        resolved_lifetimes = getattr(universe, "_lifetimes", ())
    eligible, gate_tradable, report = evaluate_market_matrix(
        symbols=adjusted.symbols,
        dates=dates,
        asset_type=asset_type,
        raw_open=raw_open,
        raw_high=raw_high,
        raw_low=raw_low,
        raw_close=raw_close,
        volume=adjusted.volume,
        universe=universe,
        lifetimes=resolved_lifetimes,
        adjustment=adjustment,
    )
    halt_tradable = integrity_tradable_matrix(
        adjusted.open, adjusted.high, adjusted.low, adjusted.close, adjusted.volume,
    )
    tradable = (gate_tradable.astype(np.uint8) & halt_tradable).astype(np.uint8)
    names = tuple("" for _ in adjusted.symbols)
    up, down = _limit_lock_matrices(
        adjusted.close,
        raw_close,
        present_mask(adjusted),
        dates,
        list(adjusted.symbols),
        list(names),
        {"limit_up": np.full(len(adjusted.symbols), np.nan, dtype=np.float32),
         "limit_down": np.full(len(adjusted.symbols), np.nan, dtype=np.float32)},
        apply_latest_limits=False,
    )
    fields = {name: np.array(values, copy=True) for name, values in adjusted.fields.items()}
    fields["research_eligible"] = eligible.astype(np.uint8, copy=False)
    rebuilt = _rebuild_market(
        adjusted,
        open_=np.array(adjusted.open, copy=True),
        high=np.array(adjusted.high, copy=True),
        low=np.array(adjusted.low, copy=True),
        close=np.array(adjusted.close, copy=True),
        tradable=tradable,
        limit_up=up,
        limit_down=down,
        names=names,
        fields=fields,
    )
    return rebuilt, report


def apply_research_eligibility(market: MarketDataMatrix, signals):
    """Ineligible symbol-days must not produce entry or exit signals."""
    from app.backtest.matrix import make_signal_matrix

    mask = market.fields.get("research_eligible")
    if mask is None:
        return signals
    entry = np.array(signals.entry, copy=True)
    exit_ = np.array(signals.exit, copy=True)
    blocked = mask == 0
    entry[blocked] = 0
    exit_[blocked] = 0
    return make_signal_matrix(
        market.shape,
        entry=entry,
        exit=exit_,
        score=signals.score,
        entry_signal_code=signals.entry_signal_code,
        exit_signal_code=signals.exit_signal_code,
        entry_signal_ids=signals.entry_signal_ids,
        exit_signal_ids=signals.exit_signal_ids,
    )


def _pit_adjust(
    market: MarketDataMatrix,
    cutoff: date,
    factors: pl.DataFrame,
) -> MarketDataMatrix:
    dates = matrix_dates(market)
    raw_open = raw_price_matrix(market, "raw_open")
    raw_high = raw_price_matrix(market, "raw_high")
    raw_low = raw_price_matrix(market, "raw_low")
    raw_close = raw_price_matrix(market, "raw_close")
    fields = {name: np.array(values, copy=True) for name, values in market.fields.items()}
    fields["raw_open"] = raw_open
    fields["raw_high"] = raw_high
    fields["raw_low"] = raw_low
    fields["raw_close"] = raw_close
    open_ = np.array(raw_open, copy=True)
    high = np.array(raw_high, copy=True)
    low = np.array(raw_low, copy=True)
    close = np.array(raw_close, copy=True)
    if factors.is_empty():
        return _rebuild_market(
            market,
            open_=open_,
            high=high,
            low=low,
            close=close,
            tradable=np.array(market.tradable, copy=True),
            limit_up=np.array(market.limit_up_locked, copy=True),
            limit_down=np.array(market.limit_down_locked, copy=True),
            names=market.names,
            fields=fields,
        )
    n_time, n_asset = market.shape
    symbols = np.tile(np.asarray(market.symbols, dtype=object), n_time)
    date_values = np.repeat(np.asarray(dates, dtype="datetime64[D]"), n_asset)
    frame = pl.DataFrame({
        "symbol": symbols,
        "date": date_values,
        "open": raw_open.reshape(-1),
        "high": raw_high.reshape(-1),
        "low": raw_low.reshape(-1),
        "close": raw_close.reshape(-1),
        "raw_open": raw_open.reshape(-1),
        "raw_high": raw_high.reshape(-1),
        "raw_low": raw_low.reshape(-1),
        "raw_close": raw_close.reshape(-1),
        "volume": market.volume.reshape(-1),
    }).with_columns(pl.col("date").cast(pl.Date))
    finite = (
        pl.col("close").is_finite()
        | pl.col("open").is_finite()
        | pl.col("high").is_finite()
        | pl.col("low").is_finite()
    )
    frame = frame.filter(finite)
    view = DataView.from_frames(frame, factors).as_of(cutoff)
    adjusted = view.adjusted_ohlcv()
    if not adjusted.is_empty():
        date_index = {day: idx for idx, day in enumerate(dates)}
        symbol_index = {symbol: idx for idx, symbol in enumerate(market.symbols)}
        for row in adjusted.iter_rows(named=True):
            time_id = date_index.get(row["date"])
            asset_id = symbol_index.get(str(row["symbol"]))
            if time_id is None or asset_id is None:
                continue
            open_[time_id, asset_id] = float(row["open"])
            high[time_id, asset_id] = float(row["high"])
            low[time_id, asset_id] = float(row["low"])
            close[time_id, asset_id] = float(row["close"])
    return _rebuild_market(
        market,
        open_=open_,
        high=high,
        low=low,
        close=close,
        tradable=np.array(market.tradable, copy=True),
        limit_up=np.array(market.limit_up_locked, copy=True),
        limit_down=np.array(market.limit_down_locked, copy=True),
        names=market.names,
        fields=fields,
    )


def _rebuild_market(
    market: MarketDataMatrix,
    *,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    tradable: np.ndarray,
    limit_up: np.ndarray,
    limit_down: np.ndarray,
    names: tuple[str, ...],
    fields: dict[str, np.ndarray],
) -> MarketDataMatrix:
    _make_read_only(
        open_, high, low, close, tradable, limit_up, limit_down, *fields.values(),
    )
    return MarketDataMatrix(
        timestamps=market.timestamps,
        timestamp_labels=market.timestamp_labels,
        session_ids=market.session_ids,
        symbols=market.symbols,
        names=names,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=market.volume,
        tradable=tradable,
        limit_up_locked=limit_up,
        limit_down_locked=limit_down,
        fields=MappingProxyType(fields),
        cache_status=market.cache_status,
        cache_path=market.cache_path,
        cache_lease=market.cache_lease,
        vector_fields=market.vector_fields,
        cache_timing_ms=market.cache_timing_ms,
    )

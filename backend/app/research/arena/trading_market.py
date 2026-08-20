"""Trading-arena market: SelectionMarket plus limits, ST kind, and listing universe."""
from __future__ import annotations

import gc
from collections import defaultdict
from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from app.research.arena.selection_market import (
    SelectionMarket,
    _dummy_client,
    _fill_frame,
    load_selection_market,
)
from app.research.tushare.cache import ResearchCache, cache_key
from app.research.tushare.dynamic_universe import historical_universe, members_from_stock_basic
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.fetch import ST_FIELDS, TushareFetcher
from app.research.tushare.full_market_fill import FullMarketCacheFillPlan, process_rss_mb
from app.research.tushare.limits import lookup_stk_limit_pair
from app.research.tushare.mapping import yyyymmdd
from app.research.universe import HistoricalUniverse, InstrumentRecord


@dataclass
class TradingMarket:
    selection: SelectionMarket
    up_limit: np.ndarray
    down_limit: np.ndarray
    st_risk: np.ndarray
    universe: HistoricalUniverse
    peak_rss_mb: float

    @property
    def symbols(self) -> tuple[str, ...]:
        return self.selection.symbols

    @property
    def dates(self) -> tuple[date, ...]:
        return self.selection.dates

    def limit_pair(self, time_id: int, asset_id: int) -> tuple[float | None, float | None, str]:
        return lookup_stk_limit_pair(self.up_limit[time_id, asset_id], self.down_limit[time_id, asset_id])

    def instrument(self, time_id: int, asset_id: int) -> InstrumentRecord:
        known = bool(self.selection.st_known[time_id, asset_id])
        risk = bool(self.st_risk[time_id, asset_id])
        kind = "ST" if risk else ("unknown" if not known else "normal")
        day = self.dates[time_id]
        symbol = self.symbols[asset_id]
        rec = self.universe.get(symbol, day)
        if rec is None:
            return InstrumentRecord(
                symbol=symbol,
                asset_type="stock",
                as_of=day,
                list_date=None,
                delist_date=None,
                status="unknown",
                name=None,
                name_known=False,
                risk_warning_kind=kind,  # type: ignore[arg-type]
                risk_warning_known=known and kind != "unknown",
                metadata_completeness="partial",
            )
        return InstrumentRecord(
            symbol=rec.symbol,
            asset_type=rec.asset_type,
            as_of=rec.as_of,
            list_date=rec.list_date,
            delist_date=rec.delist_date,
            status=rec.status,
            name=rec.name,
            name_known=rec.name_known,
            risk_warning_kind=kind,  # type: ignore[arg-type]
            risk_warning_known=known and kind != "unknown",
            metadata_completeness=rec.metadata_completeness,
        )


def align_members_to_symbols(members: list, symbols: tuple[str, ...]) -> list:
    """Join by ts_code. Never reuse a second stock_basic() row order as matrix j."""
    by_sym = {member.symbol: member for member in members}
    missing = [symbol for symbol in symbols if symbol not in by_sym]
    if missing:
        raise RuntimeError(f"member join missing symbols: {missing[:8]}")
    return [by_sym[symbol] for symbol in symbols]


def load_trading_market(*, max_symbols: int | None = None) -> TradingMarket:
    selection = load_selection_market(max_symbols=max_symbols)
    peak = selection.peak_rss_mb
    cache = ResearchCache.default()
    fetcher = TushareFetcher(_dummy_client(), cache)
    members = align_members_to_symbols(
        members_from_stock_basic(fetcher.stock_basic()),
        selection.symbols,
    )
    universe = historical_universe(members)
    n_days, n_sym = selection.close.shape
    days = list(selection.dates)
    symbols = selection.symbols
    day_index = {day: i for i, day in enumerate(days)}
    symbol_index = {symbol: j for j, symbol in enumerate(symbols)}
    up = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    down = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    st_risk = np.zeros((n_days, n_sym), dtype=bool)
    plan = FullMarketCacheFillPlan.build(members, days, cache)
    limit_tasks: dict[str, list] = defaultdict(list)
    for task in plan.tasks:
        if task.api == "stk_limit":
            limit_tasks[task.symbol].append(task)
    for j, member in enumerate(members):
        for task in limit_tasks.get(member.symbol, ()):
            frame = cache.load_raw(task.cache_id)
            _fill_frame(frame, col="up_limit", day_index=day_index, dest=up, j=j)
            _fill_frame(frame, col="down_limit", day_index=day_index, dest=down, j=j)
        if j % 400 == 0:
            gc.collect()
            peak = max(peak, process_rss_mb())
            print(f"limits {j}/{n_sym} rss={peak:.1f}", flush=True)
    for day in days:
        if day in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS:
            continue
        key = cache_key("stock_st", {"trade_date": yyyymmdd(day)}, ST_FIELDS)
        parquet = cache.raw_path(key)
        if not parquet.exists():
            continue
        frame = pl.read_parquet(parquet)
        if frame.is_empty() or "ts_code" not in frame.columns:
            continue
        i = day_index[day]
        for symbol in frame["ts_code"].to_list():
            j = symbol_index.get(str(symbol))
            if j is not None:
                st_risk[i, j] = True
        frame = None
    peak = max(peak, process_rss_mb())
    return TradingMarket(
        selection=selection,
        up_limit=up,
        down_limit=down,
        st_risk=st_risk,
        universe=universe,
        peak_rss_mb=peak,
    )

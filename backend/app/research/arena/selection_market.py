"""Load compact full-market arrays from the existing Tushare research cache. Cache-only."""
from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

from app.price_limits import (
    CHINEXT_REFORM_DATE,
    MAIN_BOARD_ST_LIMIT_CHANGE_DATE,
    board_kind,
)
from app.research.arena.selection_features import history_ok
from app.research.arena.selection_spec import MIN_HISTORY_SESSIONS, UNIVERSE_SHA
from app.research.tushare.cache import ResearchCache, cache_key
from app.research.tushare.client import TushareClient, TushareRequestError
from app.research.tushare.dynamic_universe import (
    listed_mask,
    members_from_stock_basic,
)
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.fetch import ST_FIELDS, TushareFetcher
from app.research.tushare.full_market_fill import (
    FullMarketCacheFillPlan,
    process_rss_mb,
    universe_fingerprint,
)
from app.research.tushare.full_market_final_validation import FROZEN_UNIVERSE_SHA
from app.research.tushare.mapping import parse_tushare_date, yyyymmdd
from app.research.tushare.pit_validation import FROZEN_STAGE_B_END, FROZEN_STAGE_B_START
from app.research.tushare.stage_c_full import research_window_calendar

MEMORY_GROWTH_LEAK = "MEMORY_GROWTH_LEAK"


def _dummy_client() -> TushareClient:
    return TushareClient(
        transport=lambda _: (_ for _ in ()).throw(TushareRequestError("cache-only")),
        min_interval=0,
        max_attempts=1,
    )


def _fill_frame(
    frame: pl.DataFrame | None,
    *,
    col: str,
    day_index: dict[date, int],
    dest: np.ndarray,
    j: int,
) -> None:
    if frame is None or frame.is_empty() or "trade_date" not in frame.columns or col not in frame.columns:
        return
    dates = frame["trade_date"].to_list()
    values = frame[col].to_list()
    for raw_day, value in zip(dates, values, strict=False):
        day = parse_tushare_date(raw_day)
        if day is None or value is None:
            continue
        i = day_index.get(day)
        if i is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number):
            dest[i, j] = number


@dataclass
class SelectionMarket:
    symbols: tuple[str, ...]
    dates: tuple[date, ...]
    later_delisted: np.ndarray
    listed: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    amount: np.ndarray
    adj: np.ndarray
    circ_mv: np.ndarray
    st_known: np.ndarray
    eligible: np.ndarray
    universe_sha: str
    peak_rss_mb: float
    leak: bool


def vectorized_gate(
    *,
    listed: np.ndarray,
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    adj: np.ndarray,
    st_known: np.ndarray,
    st_blocks: np.ndarray,
) -> np.ndarray:
    raw_ok = (
        np.isfinite(open_) & (open_ > 0)
        & np.isfinite(high) & (high > 0)
        & np.isfinite(low) & (low > 0)
        & np.isfinite(close) & (close > 0)
    )
    ohlc_ok = (high + 1e-9 >= np.maximum(open_, close)) & (low - 1e-9 <= np.minimum(open_, close)) & (high >= low)
    vol_ok = np.isfinite(volume)
    adj_ok = np.isfinite(adj) & (adj > 0)
    unknown_st_block = (~st_known) & st_blocks
    return listed & raw_ok & ohlc_ok & vol_ok & adj_ok & ~unknown_st_block


def load_selection_market(*, max_symbols: int | None = None) -> SelectionMarket:
    rss0 = process_rss_mb()
    peak = rss0
    cache = ResearchCache.default()
    fetcher = TushareFetcher(_dummy_client(), cache)
    members = members_from_stock_basic(fetcher.stock_basic())
    sha = universe_fingerprint(members)
    if sha != UNIVERSE_SHA or sha != FROZEN_UNIVERSE_SHA:
        raise RuntimeError("universe SHA changed")
    cal = research_window_calendar(fetcher)
    days = [day for day in cal if FROZEN_STAGE_B_START <= day <= FROZEN_STAGE_B_END]
    if max_symbols is not None:
        members = members[:max_symbols]
    n_sym = len(members)
    n_days = len(days)
    symbols = tuple(member.symbol for member in members)
    day_index = {day: i for i, day in enumerate(days)}
    listed = listed_mask(members, days, study_start=FROZEN_STAGE_B_START, study_end=FROZEN_STAGE_B_END)
    later = np.array([member.later_delisted for member in members], dtype=bool)

    open_ = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    high = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    low = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    close = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    volume = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    amount = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    adj = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    circ = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    st_known = np.zeros((n_days, n_sym), dtype=bool)

    plan = FullMarketCacheFillPlan.build(members, days, cache)
    daily_task = {task.symbol: task for task in plan.tasks if task.api == "daily"}
    adj_task = {task.symbol: task for task in plan.tasks if task.api == "adj_factor"}
    basic_task = {task.symbol: task for task in plan.tasks if task.api == "daily_basic"}

    leak = False
    for j, member in enumerate(members):
        daily = None if daily_task.get(member.symbol) is None else cache.load_raw(daily_task[member.symbol].cache_id)
        _fill_frame(daily, col="open", day_index=day_index, dest=open_, j=j)
        _fill_frame(daily, col="high", day_index=day_index, dest=high, j=j)
        _fill_frame(daily, col="low", day_index=day_index, dest=low, j=j)
        _fill_frame(daily, col="close", day_index=day_index, dest=close, j=j)
        _fill_frame(daily, col="vol", day_index=day_index, dest=volume, j=j)
        _fill_frame(daily, col="amount", day_index=day_index, dest=amount, j=j)
        daily = None
        af = None if adj_task.get(member.symbol) is None else cache.load_raw(adj_task[member.symbol].cache_id)
        _fill_frame(af, col="adj_factor", day_index=day_index, dest=adj, j=j)
        af = None
        basic = None if basic_task.get(member.symbol) is None else cache.load_raw(basic_task[member.symbol].cache_id)
        _fill_frame(basic, col="circ_mv", day_index=day_index, dest=circ, j=j)
        basic = None
        if j % 100 == 0:
            gc.collect()
            rss = process_rss_mb()
            if j >= 200 and rss > peak + 200:
                leak = True
            peak = max(peak, rss)
            print(f"load {j}/{n_sym} rss={rss:.1f}", flush=True)
    if leak:
        raise RuntimeError(MEMORY_GROWTH_LEAK)

    symbol_index = {symbol: j for j, symbol in enumerate(symbols)}
    for day in days:
        key = cache_key("stock_st", {"trade_date": yyyymmdd(day)}, ST_FIELDS)
        meta_path = cache.meta_path(key)
        parquet = cache.raw_path(key)
        if day in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS:
            continue
        if not meta_path.exists() or not parquet.exists():
            continue
        try:
            json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        i = day_index[day]
        st_known[i, listed[i]] = True
        frame = pl.read_parquet(parquet)
        if frame.is_empty() or "ts_code" not in frame.columns:
            frame = None
            continue
        for symbol in frame["ts_code"].to_list():
            j = symbol_index.get(str(symbol))
            if j is not None:
                st_known[i, j] = True
        frame = None

    st_blocks = np.zeros((n_days, n_sym), dtype=bool)
    day_ord = np.array([day.toordinal() for day in days], dtype=np.int32)
    chinxt_legacy = day_ord < CHINEXT_REFORM_DATE.toordinal()
    main_st = day_ord < MAIN_BOARD_ST_LIMIT_CHANGE_DATE.toordinal()
    for j, symbol in enumerate(symbols):
        kind = board_kind(symbol)
        if kind == "main":
            st_blocks[:, j] = main_st
        elif kind == "chinext":
            st_blocks[:, j] = chinxt_legacy

    gate = vectorized_gate(
        listed=listed, open_=open_, high=high, low=low, close=close,
        volume=volume, adj=adj, st_known=st_known, st_blocks=st_blocks,
    )
    adj_close = np.where(np.isfinite(close) & np.isfinite(adj), close.astype(np.float64) * adj.astype(np.float64), np.nan)
    hist = history_ok(adj_close, MIN_HISTORY_SESSIONS)
    eligible = gate & hist & np.isfinite(circ) & np.isfinite(adj_close)
    peak = max(peak, process_rss_mb())
    return SelectionMarket(
        symbols=symbols,
        dates=tuple(days),
        later_delisted=later,
        listed=listed,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        amount=amount,
        adj=adj,
        circ_mv=circ,
        st_known=st_known,
        eligible=eligible,
        universe_sha=sha,
        peak_rss_mb=peak,
        leak=leak,
    )

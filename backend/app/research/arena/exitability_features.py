"""PIT exitability predictors. Every value is known on or before signal day D."""
from __future__ import annotations

import gc

import numpy as np

from app.price_limits import board_kind
from app.research.arena.exitability_spec import CONTINUOUS_FEATURES, INITIAL_CAPITAL, LOT_SIZE
from app.research.arena.selection_features import (
    cross_section_rank,
    lagged_return,
    rolling_max,
    rolling_mean,
    rolling_median,
    shift,
)
from app.research.arena.selection_market import _dummy_client, _fill_frame
from app.research.arena.trading_market import TradingMarket, align_members_to_symbols
from app.research.tushare.cache import ResearchCache
from app.research.tushare.dynamic_universe import members_from_stock_basic
from app.research.tushare.fetch import TushareFetcher
from app.research.tushare.full_market_fill import FullMarketCacheFillPlan, process_rss_mb


def load_extra_basic(market: TradingMarket) -> dict[str, np.ndarray]:
    """Same-day daily_basic fields not stored on SelectionMarket. Cache-only."""
    cache = ResearchCache.default()
    fetcher = TushareFetcher(_dummy_client(), cache)
    symbols = market.symbols
    members = align_members_to_symbols(
        members_from_stock_basic(fetcher.stock_basic()),
        symbols,
    )
    n_days, n_sym = market.selection.close.shape
    day_index = {day: i for i, day in enumerate(market.dates)}
    total_mv = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    turnover = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    turnover_f = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    plan = FullMarketCacheFillPlan.build(members, list(market.dates), cache)
    basic_task = {task.symbol: task for task in plan.tasks if task.api == "daily_basic"}
    peak = process_rss_mb()
    for j, member in enumerate(members):
        task = basic_task.get(member.symbol)
        basic = None if task is None else cache.load_raw(task.cache_id)
        _fill_frame(basic, col="total_mv", day_index=day_index, dest=total_mv, j=j)
        _fill_frame(basic, col="turnover_rate", day_index=day_index, dest=turnover, j=j)
        _fill_frame(basic, col="turnover_rate_f", day_index=day_index, dest=turnover_f, j=j)
        if j % 400 == 0:
            gc.collect()
            peak = max(peak, process_rss_mb())
    return {
        "total_mv": total_mv,
        "turnover_rate": turnover,
        "turnover_rate_f": turnover_f,
        "peak_rss_mb": np.array([peak], dtype=np.float64),
    }


def _rolling_sum(mask: np.ndarray, window: int) -> np.ndarray:
    val = mask.astype(np.float64)
    cs = np.cumsum(val, axis=0)
    out = cs.copy()
    out[window:] = cs[window:] - cs[:-window]
    out[: window - 1] = np.nan
    return out


def _sessions_since(mask: np.ndarray) -> np.ndarray:
    n_days, n_sym = mask.shape
    out = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    last = np.full(n_sym, -1, dtype=np.int32)
    for i in range(n_days):
        hit = mask[i]
        last[hit] = i
        known = last >= 0
        out[i, known] = i - last[known]
    return out


def _sessions_listed(listed: np.ndarray) -> np.ndarray:
    n_days, n_sym = listed.shape
    out = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    first = np.full(n_sym, -1, dtype=np.int32)
    for i in range(n_days):
        born = listed[i] & (first < 0)
        first[born] = i
        known = listed[i] & (first >= 0)
        out[i, known] = i - first[known] + 1
    return out


def _take(matrix: np.ndarray, signal_i: np.ndarray, asset_j: np.ndarray) -> np.ndarray:
    return np.asarray(matrix[signal_i, asset_j], dtype=np.float64)


def build_opportunity_features(
    market: TradingMarket,
    flags: dict[str, np.ndarray],
    extra: dict[str, np.ndarray],
    adj_close: np.ndarray,
    signal_i: np.ndarray,
    asset_j: np.ndarray,
    *,
    selectors: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute PIT features one matrix at a time, then keep only opportunity rows."""
    raw = market.selection
    close = raw.close.astype(np.float64)
    open_ = raw.open.astype(np.float64)
    high = raw.high.astype(np.float64)
    low = raw.low.astype(np.float64)
    amount = raw.amount.astype(np.float64)
    volume = raw.volume.astype(np.float64)
    circ = raw.circ_mv.astype(np.float64)
    total = extra["total_mv"].astype(np.float64)
    turnover = extra["turnover_rate"].astype(np.float64)
    turnover_f = extra["turnover_rate_f"].astype(np.float64)
    eligible = raw.eligible
    halt = flags["halted"]
    halt_prev = np.zeros_like(halt)
    halt_prev[1:] = halt[:-1]
    halt_event = halt & ~halt_prev
    st = market.st_risk
    st_prev = np.zeros_like(st)
    st_prev[1:] = st[:-1]
    st_enter = st & ~st_prev & raw.st_known
    st_exit = ~st & st_prev & raw.st_known
    rows: dict[str, np.ndarray] = {}
    rows["amount_d"] = _take(amount, signal_i, asset_j)
    rows["volume_d"] = _take(volume, signal_i, asset_j)
    rows["turnover_rate_d"] = _take(turnover, signal_i, asset_j)
    rows["turnover_rate_f_d"] = _take(turnover_f, signal_i, asset_j)
    med5 = rolling_median(amount, 5)
    rows["amount_med5"] = _take(med5, signal_i, asset_j)
    del med5
    med20 = rolling_median(amount, 20)
    rows["amount_med20"] = _take(med20, signal_i, asset_j)
    del med20
    gc.collect()
    tmed5 = rolling_median(turnover, 5)
    rows["turnover_med5"] = _take(tmed5, signal_i, asset_j)
    del tmed5
    tmed20 = rolling_median(turnover, 20)
    rows["turnover_med20"] = _take(tmed20, signal_i, asset_j)
    del tmed20
    rows["amount_d_over_med20"] = np.where(
        rows["amount_med20"] > 0, rows["amount_d"] / rows["amount_med20"], np.nan,
    )
    rows["amount_med5_over_med20"] = np.where(
        rows["amount_med20"] > 0, rows["amount_med5"] / rows["amount_med20"], np.nan,
    )
    prev = shift(close, 1)
    rows["ret_d_raw"] = _take(np.where(prev > 0, close / prev - 1.0, np.nan), signal_i, asset_j)
    rows["ret5_adj"] = _take(lagged_return(adj_close, 5), signal_i, asset_j)
    rows["ret20_adj"] = _take(lagged_return(adj_close, 20), signal_i, asset_j)
    up = market.up_limit.astype(np.float64)
    down = market.down_limit.astype(np.float64)
    rows["dist_limit_up"] = _take(
        np.where((close > 0) & np.isfinite(up) & (up > 0), (up - close) / close, np.nan),
        signal_i, asset_j,
    )
    rows["dist_limit_down"] = _take(
        np.where((close > 0) & np.isfinite(down) & (down > 0), (close - down) / close, np.nan),
        signal_i, asset_j,
    )
    for name, src, win in (
        ("n_limit_up_5", flags["limit_up"], 5),
        ("n_limit_up_20", flags["limit_up"], 20),
        ("n_limit_down_5", flags["limit_down"], 5),
        ("n_limit_down_20", flags["limit_down"], 20),
        ("n_one_price_5", flags["one_price"], 5),
        ("n_one_price_20", flags["one_price"], 20),
        ("n_suspend_events_20", halt_event, 20),
        ("n_suspend_events_60", halt_event, 60),
        ("n_suspend_events_120", halt_event, 120),
        ("n_suspend_sessions_20", halt, 20),
        ("n_suspend_sessions_60", halt, 60),
        ("n_suspend_sessions_120", halt, 120),
        ("n_st_sessions_20", st, 20),
        ("n_st_sessions_60", st, 60),
        ("n_st_sessions_120", st, 120),
        ("st_enter_20", st_enter, 20),
        ("st_exit_20", st_exit, 20),
    ):
        rows[name] = _take(_rolling_sum(src, win), signal_i, asset_j)
    rng = np.where((close > 0) & np.isfinite(high) & np.isfinite(low), (high - low) / close, np.nan)
    rows["range_mean_5"] = _take(rolling_mean(rng, 5), signal_i, asset_j)
    rows["range_mean_20"] = _take(rolling_mean(rng, 20), signal_i, asset_j)
    peak20 = rolling_max(adj_close, 20)
    mdd20 = np.where((peak20 > 0) & np.isfinite(adj_close), adj_close / peak20 - 1.0, np.nan)
    rows["mdd_20"] = _take(mdd20, signal_i, asset_j)
    del peak20, mdd20, rng
    gc.collect()
    rows["sessions_since_suspend"] = _take(_sessions_since(halt), signal_i, asset_j)
    rows["circ_mv_d"] = _take(circ, signal_i, asset_j)
    rows["total_mv_d"] = _take(total, signal_i, asset_j)
    rows["circ_mv_pct_d"] = _take(cross_section_rank(circ, eligible & np.isfinite(circ)), signal_i, asset_j)
    rows["total_mv_pct_d"] = _take(cross_section_rank(total, eligible & np.isfinite(total)), signal_i, asset_j)
    rows["close_d"] = _take(close, signal_i, asset_j)
    rows["open_d"] = _take(open_, signal_i, asset_j)
    rows["lot_value_d"] = rows["close_d"] * float(LOT_SIZE)
    rows["lot_value_over_100k"] = rows["lot_value_d"] / float(INITIAL_CAPITAL)
    rows["sessions_listed"] = _take(_sessions_listed(raw.listed), signal_i, asset_j)
    boards = np.array([board_kind(s) for s in market.symbols], dtype=object)
    rows["board"] = boards[asset_j]
    rows["selector"] = selectors
    rows["st_status_d"] = st_status_at(market, signal_i, asset_j)
    return rows


def st_status_at(market: TradingMarket, signal_i: np.ndarray, asset_j: np.ndarray) -> np.ndarray:
    known = market.selection.st_known[signal_i, asset_j]
    risk = market.st_risk[signal_i, asset_j]
    out = np.empty(signal_i.size, dtype=object)
    out[:] = "UNKNOWN"
    out[known & ~risk] = "normal"
    out[known & risk] = "ST"
    return out


def coverage_report(rows: dict[str, np.ndarray], mask: np.ndarray | None = None) -> dict[str, dict[str, float]]:
    take = slice(None) if mask is None else mask
    out: dict[str, dict[str, float]] = {}
    n = int(np.sum(mask)) if mask is not None else next(iter(rows.values())).shape[0]
    if n <= 0:
        return out
    for name in CONTINUOUS_FEATURES:
        vals = rows[name][take]
        missing = ~np.isfinite(vals)
        out[name] = {
            "n": float(n),
            "missing_pct": float(missing.mean() * 100.0),
            "coverage_pct": float((~missing).mean() * 100.0),
            "unknown_pct": 0.0,
        }
    st = rows["st_status_d"][take]
    unk = np.array([x == "UNKNOWN" for x in st], dtype=bool)
    out["st_status_d"] = {
        "n": float(n),
        "missing_pct": 0.0,
        "coverage_pct": float((~unk).mean() * 100.0),
        "unknown_pct": float(unk.mean() * 100.0),
    }
    return out

"""PIT-safe feature matrices. Rolling windows end at bar T; never read T+1."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.research.arena.data import ArenaMarket
from app.research.tradability import quoted_prices_equal
from app.research.tushare.limits import interpret_limit_pair


@dataclass
class ArenaFeatures:
    adj_close: np.ndarray
    adj_open: np.ndarray
    adj_high: np.ndarray
    adj_low: np.ndarray
    ret_1d: np.ndarray
    ret_3d: np.ndarray
    ret_5d: np.ndarray
    ret_10d: np.ndarray
    ret_20d: np.ndarray
    ret_60d: np.ndarray
    ma20: np.ndarray
    ma60: np.ndarray
    vol_ma20: np.ndarray
    atr5: np.ndarray
    atr15: np.ndarray
    high_10d: np.ndarray
    high_15d: np.ndarray
    high_20d: np.ndarray
    low_20d: np.ndarray
    range_10d: np.ndarray
    rs20_rank: np.ndarray
    rs60_rank: np.ndarray
    universe_median_ret20: np.ndarray
    ordinary_limit_up: np.ndarray
    volume_ratio: np.ndarray


def _rolling_sum(values: np.ndarray, window: int) -> np.ndarray:
    valid = np.isfinite(values).astype(np.float64)
    filled = np.where(np.isfinite(values), values, 0.0)
    cs = np.cumsum(filled, axis=0)
    cv = np.cumsum(valid, axis=0)
    out_s = cs.copy()
    out_c = cv.copy()
    out_s[window:] = cs[window:] - cs[:-window]
    out_c[window:] = cv[window:] - cv[:-window]
    out_s[: window - 1] = np.nan
    out_c[: window - 1] = np.nan
    return out_s, out_c


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    total, count = _rolling_sum(values, window)
    mean = total / np.where(count == window, count, np.nan)
    return mean


def rolling_max(values: np.ndarray, window: int) -> np.ndarray:
    return _rolling_extreme(values, window, np.nanmax)


def rolling_min(values: np.ndarray, window: int) -> np.ndarray:
    return _rolling_extreme(values, window, np.nanmin)


def _rolling_extreme(values: np.ndarray, window: int, reducer) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=np.float64)
    if values.shape[0] < window:
        return out
    windows = np.lib.stride_tricks.sliding_window_view(values, window, axis=0)
    finite = np.isfinite(windows).all(axis=-1)
    reduced = reducer(np.where(np.isfinite(windows), windows, np.nan), axis=-1)
    out[window - 1 :] = np.where(finite, reduced, np.nan)
    return out


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    prev = np.full_like(close, np.nan)
    prev[1:] = close[:-1]
    hl = high - low
    hc = np.abs(high - prev)
    lc = np.abs(low - prev)
    stacked = np.stack([hl, hc, lc])
    with np.errstate(all="ignore"):
        return np.nanmax(stacked, axis=0)


def lagged_return(adj_close: np.ndarray, lag: int) -> np.ndarray:
    out = np.full_like(adj_close, np.nan)
    out[lag:] = adj_close[lag:] / adj_close[:-lag] - 1.0
    invalid = ~np.isfinite(adj_close)
    out[invalid] = np.nan
    shifted = np.zeros_like(invalid)
    shifted[lag:] = invalid[:-lag]
    out[shifted] = np.nan
    return out


def cross_section_rank(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full_like(values, np.nan)
    for i in range(values.shape[0]):
        row = values[i]
        ok = mask[i] & np.isfinite(row)
        n_ok = int(ok.sum())
        if n_ok < 5:
            continue
        vals = row[ok]
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(n_ok, dtype=np.float64)
        ranks[order] = (np.arange(n_ok, dtype=np.float64) + 1.0) / n_ok
        out[i, ok] = ranks
    return out


def ordinary_limit_up(market: ArenaMarket) -> np.ndarray:
    out = np.zeros(market.close.shape, dtype=bool)
    t_count, n_count = market.close.shape
    for i in range(t_count):
        for j in range(n_count):
            if not market.present[i, j] or market.limit_source[i, j] != 1:
                continue
            pair = interpret_limit_pair(market.up_limit[i, j], market.down_limit[i, j])
            if pair.semantic != "ordinary" or pair.up is None:
                continue
            out[i, j] = quoted_prices_equal(market.close[i, j], pair.up)
    return out


def build_features(market: ArenaMarket) -> ArenaFeatures:
    adj = market.close * market.adj_factor
    adj_open = market.open * market.adj_factor
    adj_high = market.high * market.adj_factor
    adj_low = market.low * market.adj_factor
    adj[~market.present] = np.nan
    adj_open[~market.present] = np.nan
    adj_high[~market.present] = np.nan
    adj_low[~market.present] = np.nan
    ret_20d = lagged_return(adj, 20)
    ret_60d = lagged_return(adj, 60)
    eligible_present = market.present & market.eligible
    rs20 = cross_section_rank(ret_20d, eligible_present)
    rs60 = cross_section_rank(ret_60d, eligible_present)
    universe = np.full(adj.shape[0], np.nan)
    for i in range(adj.shape[0]):
        row = ret_20d[i, eligible_present[i]]
        row = row[np.isfinite(row)]
        if row.size >= 5:
            universe[i] = float(np.median(row))
    atr = true_range(adj_high, adj_low, adj)
    vol_ma = rolling_mean(market.volume, 20)
    return ArenaFeatures(
        adj_close=adj,
        adj_open=adj_open,
        adj_high=adj_high,
        adj_low=adj_low,
        ret_1d=lagged_return(adj, 1),
        ret_3d=lagged_return(adj, 3),
        ret_5d=lagged_return(adj, 5),
        ret_10d=lagged_return(adj, 10),
        ret_20d=ret_20d,
        ret_60d=ret_60d,
        ma20=rolling_mean(adj, 20),
        ma60=rolling_mean(adj, 60),
        vol_ma20=vol_ma,
        atr5=rolling_mean(atr, 5),
        atr15=rolling_mean(atr, 15),
        high_10d=rolling_max(adj_high, 10),
        high_15d=rolling_max(adj_high, 15),
        high_20d=rolling_max(adj_high, 20),
        low_20d=rolling_min(adj_low, 20),
        range_10d=rolling_max(adj_high, 10) - rolling_min(adj_low, 10),
        rs20_rank=rs20,
        rs60_rank=rs60,
        universe_median_ret20=universe,
        ordinary_limit_up=ordinary_limit_up(market),
        volume_ratio=np.where(vol_ma > 0, market.volume / vol_ma, np.nan),
    )

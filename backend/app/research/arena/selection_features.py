"""PIT selection features. Windows end at D; never read D+1 for ranks or filters."""
from __future__ import annotations

import hashlib

import numpy as np

from app.research.arena.selection_spec import MIN_HISTORY_SESSIONS, RANDOM_SEED


def lagged_return(adj_close: np.ndarray, lag: int) -> np.ndarray:
    out = np.full(adj_close.shape, np.nan, dtype=np.float64)
    out[lag:] = adj_close[lag:] / adj_close[:-lag] - 1.0
    invalid = ~np.isfinite(adj_close)
    out[invalid] = np.nan
    shifted = np.zeros_like(invalid)
    shifted[lag:] = invalid[:-lag]
    out[shifted] = np.nan
    return out


def rolling_reduce_axis0(values: np.ndarray, window: int, reducer, col_chunk: int = 256) -> np.ndarray:
    """Reduce along time without materializing a full (days, symbols, window) cube."""
    out = np.full(values.shape, np.nan, dtype=np.float64)
    n_days, n_sym = values.shape
    if n_days < window or window <= 0:
        return out
    for j0 in range(0, n_sym, col_chunk):
        j1 = min(n_sym, j0 + col_chunk)
        sl = np.asarray(values[:, j0:j1], dtype=np.float64)
        windows = np.lib.stride_tricks.sliding_window_view(sl, window, axis=0)
        finite = np.isfinite(windows).all(axis=-1)
        reduced = reducer(windows, axis=-1)
        out[window - 1 :, j0:j1] = np.where(finite, reduced, np.nan)
        del windows, sl, reduced, finite
    return out


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 0:
        return np.full(values.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(values)
    filled = np.where(valid, values, 0.0)
    cs = np.cumsum(filled, axis=0)
    cv = np.cumsum(valid.astype(np.float64), axis=0)
    total = cs.copy()
    count = cv.copy()
    total[window:] = cs[window:] - cs[:-window]
    count[window:] = cv[window:] - cv[:-window]
    out = np.full(values.shape, np.nan, dtype=np.float64)
    ok = count == float(window)
    ok[: window - 1] = False
    np.divide(total, count, out=out, where=ok)
    return out


def rolling_max(values: np.ndarray, window: int) -> np.ndarray:
    return rolling_reduce_axis0(values, window, np.nanmax)


def rolling_min(values: np.ndarray, window: int) -> np.ndarray:
    return rolling_reduce_axis0(values, window, np.nanmin)


def rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    return rolling_reduce_axis0(values, window, np.nanmedian)


def shift(values: np.ndarray, lag: int = 1) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=np.float64)
    if lag <= 0:
        return values.copy()
    out[lag:] = values[:-lag]
    return out


def _average_ranks(vals: np.ndarray) -> np.ndarray:
    """1-based average ranks for ties; stable mergesort on the original order."""
    n = vals.size
    order = np.argsort(vals, kind="mergesort")
    sorted_vals = vals[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg
        i = j
    return ranks


def cross_section_rank(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Higher value -> higher rank in (0, 1]. Average ties. Masked names only."""
    out = np.full(values.shape, np.nan, dtype=np.float64)
    for i in range(values.shape[0]):
        ok = mask[i] & np.isfinite(values[i])
        n_ok = int(ok.sum())
        if n_ok < 5:
            continue
        out[i, ok] = _average_ranks(values[i, ok]) / n_ok
    return out


def history_ok(adj_close: np.ndarray, sessions: int = MIN_HISTORY_SESSIONS) -> np.ndarray:
    finite = np.isfinite(adj_close)
    count = np.cumsum(finite.astype(np.int32), axis=0)
    return finite & (count >= sessions)


def prior_high_excluding_d(adj_high: np.ndarray, window: int) -> np.ndarray:
    """Max of the previous `window` highs, excluding D."""
    return shift(rolling_max(adj_high, window), 1)


def impulse_lookback_max(ret_window: np.ndarray, lookback: int) -> np.ndarray:
    """Max of ret_window on D-1..D-lookback (excludes D)."""
    return shift(rolling_max(ret_window, lookback), 1)


def impulse_end_lag(ret10: np.ndarray, lookback: int = 40) -> np.ndarray:
    """Lag k in 1..lookback of the most recent max 10d-return ending. 0 if none."""
    n_days, n_sym = ret10.shape
    chosen = np.zeros((n_days, n_sym), dtype=np.int16)
    max_ret = impulse_lookback_max(ret10, lookback)
    for k in range(lookback, 0, -1):
        lagged = shift(ret10, k)
        match = np.isfinite(max_ret) & np.isfinite(lagged) & (lagged == max_ret)
        chosen = np.where(match, k, chosen)
    return chosen


def drawdown_from_impulse_peak(adj_close: np.ndarray, end_lag: np.ndarray) -> np.ndarray:
    """Min close from impulse end through D, relative to impulse-end close."""
    out = np.full(adj_close.shape, np.nan, dtype=np.float64)
    max_k = int(end_lag.max()) if end_lag.size else 0
    if max_k <= 0:
        return out
    for k in range(1, max_k + 1):
        use = end_lag == k
        if not np.any(use):
            continue
        rmin = rolling_min(adj_close, k + 1)
        peak = shift(adj_close, k)
        with np.errstate(divide="ignore", invalid="ignore"):
            dd = rmin / peak - 1.0
        out = np.where(use, dd, out)
        del rmin, peak, dd, use
    return out


def forward_return(adj_close: np.ndarray, horizon: int) -> np.ndarray:
    """Label only. adj[D+h]/adj[D]-1. Does not feed selection."""
    out = np.full(adj_close.shape, np.nan, dtype=np.float64)
    if horizon <= 0 or adj_close.shape[0] <= horizon:
        return out
    out[:-horizon] = adj_close[horizon:] / adj_close[:-horizon] - 1.0
    invalid = ~np.isfinite(adj_close)
    out[invalid] = np.nan
    future_invalid = np.zeros_like(invalid)
    future_invalid[:-horizon] = invalid[horizon:]
    out[future_invalid] = np.nan
    return out


def excursion(path: np.ndarray, adj_close: np.ndarray, horizon: int, reducer) -> np.ndarray:
    """MFE/MAE labels over D+1..D+horizon versus close_D."""
    out = np.full(adj_close.shape, np.nan, dtype=np.float64)
    n = adj_close.shape[0]
    if horizon <= 0 or n <= horizon:
        return out
    for i in range(n - horizon):
        base = adj_close[i]
        window = path[i + 1 : i + 1 + horizon]
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = window / base[None, :] - 1.0
        rel[:, ~np.isfinite(base)] = np.nan
        out[i] = reducer(rel, axis=0)
    return out


def regime_of_ew(ew_close: np.ndarray, ma: int = 120) -> np.ndarray:
    """BULL=2, NEUTRAL=1, BEAR=0. Uses D EW close and D 20d EW return only."""
    labels = np.full(ew_close.shape[0], 1, dtype=np.int8)
    ma120 = rolling_mean(ew_close.reshape(-1, 1), ma)[:, 0]
    ret20 = lagged_return(ew_close.reshape(-1, 1), 20)[:, 0]
    finite = np.isfinite(ew_close) & np.isfinite(ma120) & np.isfinite(ret20)
    labels[finite & (ew_close > ma120) & (ret20 > 0)] = 2
    labels[finite & (ew_close < ma120) & (ret20 < 0)] = 0
    return labels


def symbol_day_hash(seed: int, day_iso: str, symbol: str) -> bytes:
    blob = f"{seed}|{day_iso}|{symbol}".encode()
    return hashlib.sha256(blob).digest()


def random_control_mask(
    eligible: np.ndarray,
    engine_counts: np.ndarray,
    symbols: tuple[str, ...],
    dates,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """Deterministic sample; k = median S1..S9 count on that D."""
    out = np.zeros(eligible.shape, dtype=bool)
    med = np.median(engine_counts, axis=1)
    for i, day in enumerate(dates):
        k = round(float(med[i]))
        if k <= 0:
            continue
        idx = np.flatnonzero(eligible[i])
        if idx.size == 0:
            continue
        day_iso = day.isoformat() if hasattr(day, "isoformat") else str(day)
        order = sorted(idx.tolist(), key=lambda j: symbol_day_hash(seed, day_iso, symbols[j]))
        take = order[: min(k, len(order))]
        out[i, take] = True
    return out

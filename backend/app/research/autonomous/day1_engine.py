"""Day 1 S9 exit path engine. Read-only Arena inputs. No audit writes."""
from __future__ import annotations

import gc
from typing import Any

import numpy as np

from app.research.arena.s9_practical_v1_information import apply_practical, practical_clause_masks
from app.research.arena.s9_profit_retention_exit import (
    close_return,
    extract_paths,
    high_return,
    running_mae,
    running_mfe,
)
from app.research.arena.s9_profit_retention_exit_v1_spec import WINDOWS
from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.selection_market import load_selection_market
from app.research.arena.selection_run import _ew_forward
from app.research.arena.si_c_v1_information import forward_from_next_open, two_tail_trim_mean
from app.research.arena.trading_run import _adj
from app.research.arena.trading_spec_v2 import S9_SIGNALS_FROZEN
from app.research.autonomous.constants import RESEARCH_CUTOFF
from app.research.autonomous.firewall import assert_research_visible_date

HORIZON = 20
BLOCKS = {
    "Y2017_2020": (2017, 2020),
    "Y2021_2023": (2021, 2023),
    "Y2024_2026": (2024, 2026),
}


def _mean(values: np.ndarray) -> float | None:
    arr = values[np.isfinite(values)]
    if arr.size == 0:
        return None
    return float(arr.mean())


def _median(values: np.ndarray) -> float | None:
    arr = values[np.isfinite(values)]
    if arr.size == 0:
        return None
    return float(np.median(arr))


def _rate(values: np.ndarray, pred) -> float | None:
    arr = values[np.isfinite(values)]
    if arr.size == 0:
        return None
    return float(np.mean(pred(arr)))


def _take_at(arr: np.ndarray, hold_k: np.ndarray) -> np.ndarray:
    out = np.full(arr.shape[0], np.nan, dtype=np.float64)
    ok = (hold_k >= 0) & (hold_k < arr.shape[1])
    out[ok] = arr[np.flatnonzero(ok), hold_k[ok]]
    return out


def extract_extra(
    frame: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    *,
    horizon: int = HORIZON,
) -> np.ndarray:
    n = int(rows.size)
    out = np.full((n, horizon), np.nan, dtype=np.float64)
    n_days = frame.shape[0]
    for k in range(horizon):
        t = rows + 1 + k
        ok = t < n_days
        out[ok, k] = frame[t[ok], cols[ok]]
    return out


def load_day1_pack() -> dict[str, Any]:
    assert_research_visible_date(RESEARCH_CUTOFF)
    market = load_selection_market()
    last = market.dates[-1]
    if last > RESEARCH_CUTOFF:
        raise RuntimeError(f"market last date {last} exceeds research cutoff")
    adj = _adj(market.close, market.adj)
    adj_open = _adj(market.open, market.adj)
    adj_high = _adj(market.high, market.adj)
    adj_low = _adj(market.low, market.adj)
    volume = market.volume.astype(np.float64)
    amount = market.amount.astype(np.float64)
    dates_iso = np.array([d.isoformat() for d in market.dates], dtype=object)
    full = (dates_iso >= WINDOWS["FULL"][0]) & (dates_iso <= WINDOWS["FULL"][1])
    feat = prepare_features(
        adj_open=adj_open, adj_high=adj_high, adj_low=adj_low, adj_close=adj,
        volume=volume, amount=amount, circ_mv=market.circ_mv.astype(np.float64),
        eligible=market.eligible,
    )
    s9 = build_engine_masks(feat)["S9"]
    if int(s9.sum()) != S9_SIGNALS_FROZEN:
        raise RuntimeError(f"S9 count {int(s9.sum())} != {S9_SIGNALS_FROZEN}")
    clauses = practical_clause_masks(raw_close=market.close.astype(np.float64), amount=amount)
    practical = apply_practical(s9, clauses) & full[:, None]
    del feat, clauses
    gc.collect()
    paths = extract_paths(adj_open, adj_high, adj_low, adj, practical, dates_iso)
    entry = paths["entry"]
    high = paths["high"]
    low = paths["low"]
    close = paths["close"]
    vol = extract_extra(volume, paths["rows"], paths["cols"])
    rng = extract_extra(adj_high - adj_low, paths["rows"], paths["cols"])
    pre = np.full(entry.size, np.nan, dtype=np.float64)
    rows = paths["rows"]
    cols = paths["cols"]
    for i, (r, c) in enumerate(zip(rows, cols, strict=True)):
        start = max(0, int(r) - 4)
        window = (adj_high[start:int(r) + 1, c] - adj_low[start:int(r) + 1, c])
        finite = window[np.isfinite(window)]
        if finite.size:
            pre[i] = float(finite.mean())
    mfe = running_mfe(high, entry)
    mae = running_mae(low, entry)
    close_ret = close_return(close, entry)
    hi_ret = high_return(high, entry)
    d20 = close_ret[:, -1]
    ew_by_h = np.full((entry.size, HORIZON), np.nan, dtype=np.float64)
    for h in range(1, HORIZON + 1):
        fwd = forward_from_next_open(adj, adj_open, h)
        ew_by_h[:, h - 1] = _ew_forward(fwd, market.eligible)[rows]
        del fwd
    pack = {
        "n_s9": int(s9.sum()),
        "n_practical": int(practical.sum()),
        "entry": entry,
        "high": high,
        "low": low,
        "close": close,
        "vol": vol,
        "rng": rng,
        "pre_range": pre,
        "mfe": mfe,
        "mae": mae,
        "close_ret": close_ret,
        "high_ret": hi_ret,
        "d20": d20,
        "ew_by_h": ew_by_h,
        "years": paths["years"],
        "day_iso": paths["day_iso"],
        "last_market_date": last.isoformat(),
    }
    del market, adj, adj_open, adj_high, adj_low, volume, amount, s9, practical
    gc.collect()
    return pack


def _top10_keep(d20: np.ndarray, realized: np.ndarray) -> float | None:
    finite = np.isfinite(d20)
    if int(finite.sum()) < 20:
        return None
    thresh = float(np.quantile(d20[finite], 0.90))
    top = finite & (d20 >= thresh)
    if int(top.sum()) == 0:
        return None
    kept = top & np.isfinite(realized) & (realized >= 0.70 * d20)
    return float(kept.sum() / top.sum())


def score_rule(pack: dict[str, Any], hold_k: np.ndarray) -> dict[str, Any]:
    close_ret = pack["close_ret"]
    mfe = pack["mfe"]
    mae = pack["mae"]
    d20 = pack["d20"]
    ew = pack["ew_by_h"]
    realized = _take_at(close_ret, hold_k)
    mfe_ex = _take_at(mfe, hold_k)
    mae_ex = _take_at(mae, hold_k)
    hold_days = np.where(hold_k >= 0, hold_k + 1.0, np.nan)
    finite = realized[np.isfinite(realized)]
    wins = finite[finite > 0]
    losses = finite[finite <= 0]
    payoff = None
    if wins.size and losses.size:
        loss_abs = float(np.mean(np.abs(losses)))
        if loss_abs > 0:
            payoff = float(np.mean(wins)) / loss_abs
    pcr = np.full(realized.shape, np.nan)
    pos = np.isfinite(mfe_ex) & (mfe_ex > 0) & np.isfinite(realized)
    pcr[pos] = realized[pos] / mfe_ex[pos]
    give = np.where(np.isfinite(mfe_ex) & np.isfinite(realized), mfe_ex - realized, np.nan)
    excess = np.full(realized.shape, np.nan)
    ok = (hold_k >= 0) & (hold_k < ew.shape[1])
    excess[ok] = realized[ok] - ew[np.flatnonzero(ok), hold_k[ok]]
    years = pack["years"]
    blocks = {}
    for name, (lo, hi) in BLOCKS.items():
        sel = (years >= lo) & (years <= hi)
        blocks[name] = {
            "n": int(np.isfinite(realized[sel]).sum()),
            "mean": _mean(realized[sel]),
            "d20_mean": _mean(d20[sel]),
            "exit_minus_d20_mean": _mean(realized[sel] - d20[sel]),
            "pcr_mean": _mean(pcr[sel]),
            "giveback_mean": _mean(give[sel]),
        }
    return {
        "n": int(np.isfinite(realized).sum()),
        "mean": _mean(realized),
        "median": _median(realized),
        "trimmed_mean": two_tail_trim_mean(realized),
        "win_rate": _rate(realized, lambda x: x > 0),
        "win_mean": _mean(wins) if wins.size else None,
        "loss_mean": _mean(losses) if losses.size else None,
        "payoff_ratio": payoff,
        "p_le_m10": _rate(realized, lambda x: x <= -0.10),
        "hold_mean": _mean(hold_days),
        "hold_median": _median(hold_days),
        "mfe_mean": _mean(mfe_ex),
        "mae_mean": _mean(mae_ex),
        "pcr_mean": _mean(pcr),
        "pcr_median": _median(pcr),
        "giveback_mean": _mean(give),
        "giveback_median": _median(give),
        "excess_mean": _mean(excess),
        "d20_mean": _mean(d20),
        "exit_minus_d20_mean": _mean(realized - d20),
        "early_exit_rate": float(np.mean(hold_k < HORIZON - 1)) if hold_k.size else None,
        "top10_keep": _top10_keep(d20, realized),
        "blocks": blocks,
    }


def baseline_map(pack: dict[str, Any]) -> dict[str, Any]:
    d20 = pack["d20"]
    mfe20 = pack["mfe"][:, -1]
    give = mfe20 - d20
    pcr = np.full(d20.shape, np.nan)
    pos = np.isfinite(mfe20) & (mfe20 > 0) & np.isfinite(d20)
    pcr[pos] = d20[pos] / mfe20[pos]
    meaningful = np.isfinite(mfe20) & (mfe20 >= 0.05)
    to_loser = meaningful & np.isfinite(d20) & (d20 <= 0)
    peak_k = np.zeros(pack["high_ret"].shape[0], dtype=np.int16)
    seen = np.full(pack["high_ret"].shape[0], -np.inf)
    for k in range(pack["high_ret"].shape[1]):
        hit = np.isfinite(pack["high_ret"][:, k]) & (pack["high_ret"][:, k] > seen)
        peak_k = np.where(hit, k, peak_k)
        seen = np.where(hit, pack["high_ret"][:, k], seen)
    peak_day = peak_k + 1
    by_peak = {}
    for h in (1, 2, 3, 5, 10, 20):
        sel = meaningful & (peak_day == h)
        by_peak[str(h)] = {
            "n": int(sel.sum()),
            "giveback_mean": _mean(give[sel]),
            "d20_mean": _mean(d20[sel]),
        }
    return {
        "n": int(np.isfinite(d20).sum()),
        "d20_mean": _mean(d20),
        "d20_median": _median(d20),
        "mfe20_mean": _mean(mfe20),
        "pcr20_mean": _mean(pcr),
        "pcr20_median": _median(pcr),
        "giveback20_mean": _mean(give),
        "giveback20_median": _median(give),
        "meaningful_n": int(meaningful.sum()),
        "profitable_to_loser_rate": None if int(meaningful.sum()) == 0 else float(to_loser.sum() / meaningful.sum()),
        "share_peak_by_d5": None if int(meaningful.sum()) == 0 else float(np.mean(peak_day[meaningful] <= 5)),
        "giveback_by_peak_day": by_peak,
    }


def hold_until(cond: np.ndarray) -> np.ndarray:
    n, horizon = cond.shape
    hold = np.full(n, horizon - 1, dtype=np.int16)
    chosen = np.zeros(n, dtype=bool)
    for k in range(horizon):
        hit = ~chosen & cond[:, k]
        hold = np.where(hit, k, hold)
        chosen = chosen | hit
    return hold


def exit_two_down_after_high(close: np.ndarray, high: np.ndarray) -> np.ndarray:
    n, horizon = close.shape
    cond = np.zeros((n, horizon), dtype=bool)
    seen_high = np.full(n, -np.inf)
    for k in range(1, horizon):
        prev_high = high[:, k - 1]
        ok_h = np.isfinite(prev_high)
        seen_high = np.where(ok_h, np.maximum(seen_high, prev_high), seen_high)
        down2 = (
            np.isfinite(close[:, k])
            & np.isfinite(close[:, k - 1])
            & (k >= 2)
            & np.isfinite(close[:, k - 2])
            & (close[:, k] < close[:, k - 1])
            & (close[:, k - 1] < close[:, k - 2])
            & (seen_high > -np.inf)
            & (close[:, k] < seen_high)
        )
        cond[:, k] = down2
    hold = hold_until(cond)
    hold[~np.isfinite(_take_at(close, hold))] = -1
    return hold


def exit_rs_lag(close_ret: np.ndarray, ew: np.ndarray, *, lag: float) -> np.ndarray:
    n, horizon = close_ret.shape
    cond = np.zeros((n, horizon), dtype=bool)
    for k in range(1, horizon):
        a = close_ret[:, k] - ew[:, k]
        b = close_ret[:, k - 1] - ew[:, k - 1]
        cond[:, k] = np.isfinite(a) & np.isfinite(b) & (a <= -lag) & (b <= -lag)
    hold = hold_until(cond)
    hold[~np.isfinite(_take_at(close_ret, hold))] = -1
    return hold


def exit_range_expansion(close: np.ndarray, rng: np.ndarray, pre: np.ndarray, *, multiple: float) -> np.ndarray:
    n, horizon = close.shape
    cond = np.zeros((n, horizon), dtype=bool)
    for k in range(2, horizon):
        r3 = np.nanmean(rng[:, k - 2:k + 1], axis=1)
        down = np.isfinite(close[:, k]) & np.isfinite(close[:, k - 1]) & (close[:, k] < close[:, k - 1])
        cond[:, k] = down & np.isfinite(r3) & np.isfinite(pre) & (pre > 0) & (r3 > multiple * pre)
    hold = hold_until(cond)
    hold[~np.isfinite(_take_at(close, hold))] = -1
    return hold


def exit_volume_fade(close: np.ndarray, vol: np.ndarray, *, multiple: float) -> np.ndarray:
    n, horizon = close.shape
    cond = np.zeros((n, horizon), dtype=bool)
    for k in range(2, horizon):
        prior = vol[:, :k]
        med = np.nanmedian(prior, axis=1)
        up_prev = np.isfinite(close[:, k - 1]) & np.isfinite(close[:, k - 2]) & (close[:, k - 1] > close[:, k - 2])
        down = np.isfinite(close[:, k]) & (close[:, k] < close[:, k - 1])
        fat = np.isfinite(vol[:, k]) & np.isfinite(med) & (med > 0) & (vol[:, k] > multiple * med)
        cond[:, k] = up_prev & down & fat
    hold = hold_until(cond)
    hold[~np.isfinite(_take_at(close, hold))] = -1
    return hold


def exit_failed_follow_through(close: np.ndarray) -> np.ndarray:
    n, horizon = close.shape
    cond = np.zeros((n, horizon), dtype=bool)
    first_up = np.full(n, -1, dtype=np.int16)
    idx = np.arange(n)
    for k in range(1, horizon):
        up = (first_up < 0) & np.isfinite(close[:, k]) & np.isfinite(close[:, k - 1]) & (close[:, k] > close[:, k - 1])
        first_up = np.where(up, k, first_up)
        prev = np.full(n, np.nan)
        ready = first_up >= 0
        prev[ready] = close[idx[ready], first_up[ready]]
        fail = ready & (k == first_up + 1) & np.isfinite(close[:, k]) & np.isfinite(prev) & (close[:, k] < prev)
        cond[:, k] = fail
    hold = hold_until(cond)
    hold[~np.isfinite(_take_at(close, hold))] = -1
    return hold


def exit_market_drag(close: np.ndarray, ew: np.ndarray) -> np.ndarray:
    n, horizon = close.shape
    cond = np.zeros((n, horizon), dtype=bool)
    peak = np.full(n, -np.inf)
    for k in range(horizon):
        ok = np.isfinite(close[:, k])
        peak = np.where(ok, np.maximum(peak, close[:, k]), peak)
        if k < 1:
            continue
        cond[:, k] = (
            np.isfinite(ew[:, k])
            & (ew[:, k] < 0)
            & ok
            & (peak > -np.inf)
            & (close[:, k] < peak)
        )
    hold = hold_until(cond)
    hold[~np.isfinite(_take_at(close, hold))] = -1
    return hold


def decide(score: dict[str, Any], baseline: dict[str, Any]) -> tuple[str, str]:
    n = int(score.get("n") or 0)
    if n < 500:
        return "FAILED", "n<500; trigger too rare or paths incomplete"
    delta = score.get("exit_minus_d20_mean")
    pcr = score.get("pcr_mean")
    base_pcr = baseline.get("pcr20_mean")
    give = score.get("giveback_mean")
    base_give = baseline.get("giveback20_mean")
    if delta is None or pcr is None or give is None or base_pcr is None or base_give is None:
        return "FAILED", "required metric unavailable"
    pcr_gain = pcr - base_pcr
    gb_cut = base_give - give
    block_nonneg = 0
    for block in (score.get("blocks") or {}).values():
        val = block.get("exit_minus_d20_mean")
        if val is not None and val >= -0.002:
            block_nonneg += 1
    if delta <= 0 and pcr_gain <= 0:
        return "FAILED", "does not beat D+20 close on mean or PCR"
    if delta > 0 and pcr_gain > 0 and gb_cut > 0 and block_nonneg >= 2:
        return "SURVIVED", "beats D+20 on mean, PCR and giveback in >=2 blocks"
    return "REJECTED", "mixed: not a clean cross-period improvement"

"""S9 profit-retention exit V1. Path study only. No portfolio. No S9 change."""
from __future__ import annotations

import gc
import json
import subprocess
from inspect import getsource
from pathlib import Path
from typing import Any

import numpy as np

from app.research.arena.exitability_spec import FORBIDDEN_PREDICTORS
from app.research.arena.s1_lifecycle_accounting_replay import _stop_if_hot
from app.research.arena.s9_practical_v1_information import (
    apply_practical,
    practical_clause_masks,
)
from app.research.arena.s9_practical_v1_information_spec import (
    TDX_AMOUNT_YUAN,
    TUSHARE_AMOUNT_THRESHOLD,
)
from app.research.arena.s9_profit_retention_exit_v1_spec import (
    ARM,
    GB_HALF,
    GB_TWOTHIRDS,
    KEEP_HALF,
    MAX_HORIZON,
    MFE_MARKS,
    REQUIRED_HEAD,
    RULE_IDS,
    TOP10_KEEP_MIN,
    WINDOWS,
    require_valid_spec,
)
from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.selection_market import load_selection_market
from app.research.arena.selection_run import _ew_forward
from app.research.arena.selection_spec import spec_sha256 as selection_spec_sha256
from app.research.arena.si_c_v1_information import (
    _clean,
    forward_from_next_open,
    two_tail_trim_mean,
)
from app.research.arena.trading_run import _adj
from app.research.arena.trading_spec_v2 import S9_SIGNALS_FROZEN, SELECTION_SHA_FROZEN
from app.research.tushare.cache import ResearchCache

AUDIT = "s9_profit_retention_exit_v1"
YEARS = tuple(range(2017, 2027))
BLOCKS = ("Y2017_2020", "Y2021_2023", "Y2024_2026")


def _head() -> str:
    root = Path(__file__).resolve().parents[4]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _write(payload: dict[str, Any]) -> Path:
    return ResearchCache.default().write_audit(AUDIT, payload)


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


def extract_paths(
    adj_open: np.ndarray,
    adj_high: np.ndarray,
    adj_low: np.ndarray,
    adj_close: np.ndarray,
    signal: np.ndarray,
    dates_iso: np.ndarray,
    *,
    horizon: int = MAX_HORIZON,
) -> dict[str, np.ndarray]:
    """OHLC from D+1 through D+horizon versus D+1 open. Signal day is D."""
    rows, cols = np.where(signal)
    n_days = adj_close.shape[0]
    n = int(rows.size)
    entry = np.full(n, np.nan, dtype=np.float64)
    high = np.full((n, horizon), np.nan, dtype=np.float64)
    low = np.full((n, horizon), np.nan, dtype=np.float64)
    close = np.full((n, horizon), np.nan, dtype=np.float64)
    has_entry = (rows + 1) < n_days
    entry[has_entry] = adj_open[rows[has_entry] + 1, cols[has_entry]]
    bad_entry = ~np.isfinite(entry) | (entry <= 0)
    entry[bad_entry] = np.nan
    for k in range(horizon):
        t = rows + 1 + k
        ok = t < n_days
        high[ok, k] = adj_high[t[ok], cols[ok]]
        low[ok, k] = adj_low[t[ok], cols[ok]]
        close[ok, k] = adj_close[t[ok], cols[ok]]
    years = np.array([int(str(dates_iso[i])[:4]) for i in rows], dtype=np.int32)
    day_iso = dates_iso[rows]
    return {
        "rows": rows,
        "cols": cols,
        "entry": entry,
        "high": high,
        "low": low,
        "close": close,
        "years": years,
        "day_iso": day_iso,
    }


def running_mfe(high: np.ndarray, entry: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = high / entry[:, None] - 1.0
    ret[~np.isfinite(ret)] = np.nan
    out = np.full(ret.shape, np.nan, dtype=np.float64)
    peak = np.full(ret.shape[0], -np.inf, dtype=np.float64)
    for k in range(ret.shape[1]):
        ok = np.isfinite(ret[:, k])
        peak = np.where(ok, np.maximum(peak, ret[:, k]), peak)
        out[:, k] = np.where(np.isfinite(peak) & (peak > -np.inf), peak, np.nan)
    return out


def running_mae(low: np.ndarray, entry: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = low / entry[:, None] - 1.0
    ret[~np.isfinite(ret)] = np.nan
    out = np.full(ret.shape, np.nan, dtype=np.float64)
    trough = np.full(ret.shape[0], np.inf, dtype=np.float64)
    for k in range(ret.shape[1]):
        ok = np.isfinite(ret[:, k])
        trough = np.where(ok, np.minimum(trough, ret[:, k]), trough)
        out[:, k] = np.where(np.isfinite(trough) & (trough < np.inf), trough, np.nan)
    return out


def close_return(close: np.ndarray, entry: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = close / entry[:, None] - 1.0
    bad = ~np.isfinite(close) | ~np.isfinite(entry)[:, None] | (entry[:, None] <= 0)
    ret[bad] = np.nan
    return ret


def high_return(high: np.ndarray, entry: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = high / entry[:, None] - 1.0
    bad = ~np.isfinite(high) | ~np.isfinite(entry)[:, None] | (entry[:, None] <= 0)
    ret[bad] = np.nan
    return ret


def _take_at(arr: np.ndarray, hold_k: np.ndarray) -> np.ndarray:
    n = arr.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    ok = (hold_k >= 0) & (hold_k < arr.shape[1])
    out[ok] = arr[np.flatnonzero(ok), hold_k[ok]]
    return out


def exit_fixed_close(close_ret: np.ndarray, h: int) -> np.ndarray:
    hold_k = np.full(close_ret.shape[0], h - 1, dtype=np.int16)
    hold_k[~np.isfinite(close_ret[:, h - 1])] = -1
    return hold_k


def exit_giveback(
    mfe: np.ndarray,
    close_ret: np.ndarray,
    *,
    arm: float,
    frac: float,
) -> np.ndarray:
    n, horizon = close_ret.shape
    hold_k = np.full(n, horizon - 1, dtype=np.int16)
    chosen = np.zeros(n, dtype=bool)
    armed = np.zeros(n, dtype=bool)
    for k in range(horizon):
        armed = armed | (np.isfinite(mfe[:, k]) & (mfe[:, k] >= arm))
        peak = mfe[:, k]
        crest = close_ret[:, k]
        with np.errstate(divide="ignore", invalid="ignore"):
            give = (peak - crest) / peak
        hit = (
            ~chosen
            & armed
            & np.isfinite(peak)
            & (peak > 0)
            & np.isfinite(crest)
            & np.isfinite(give)
            & (give >= frac)
        )
        hold_k = np.where(hit, k, hold_k)
        chosen = chosen | hit
    hold_k[~np.isfinite(_take_at(close_ret, hold_k))] = -1
    return hold_k


def exit_struct_break_arm_low(
    high_ret: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    *,
    arm: float,
) -> np.ndarray:
    n, horizon = high_ret.shape
    hold_k = np.full(n, horizon - 1, dtype=np.int16)
    arm_k = np.full(n, -1, dtype=np.int16)
    for k in range(horizon):
        hit = (arm_k < 0) & np.isfinite(high_ret[:, k]) & (high_ret[:, k] >= arm)
        arm_k = np.where(hit, k, arm_k)
    arm_low = np.full(n, np.nan, dtype=np.float64)
    has_arm = arm_k >= 0
    arm_low[has_arm] = low[np.flatnonzero(has_arm), arm_k[has_arm]]
    chosen = np.zeros(n, dtype=bool)
    for k in range(horizon):
        after = has_arm & (k > arm_k)
        hit = (
            ~chosen
            & after
            & np.isfinite(close[:, k])
            & np.isfinite(arm_low)
            & (close[:, k] < arm_low)
        )
        hold_k = np.where(hit, k, hold_k)
        chosen = chosen | hit
    hold_k[~np.isfinite(_take_at(close, hold_k))] = -1
    return hold_k


def exit_fail_keep_half(high_ret: np.ndarray, close_ret: np.ndarray, *, arm: float, keep: float) -> np.ndarray:
    n, horizon = close_ret.shape
    hold_k = np.full(n, horizon - 1, dtype=np.int16)
    chosen = np.zeros(n, dtype=bool)
    for k in range(horizon):
        hit = (
            ~chosen
            & np.isfinite(high_ret[:, k])
            & np.isfinite(close_ret[:, k])
            & (high_ret[:, k] >= arm)
            & (close_ret[:, k] <= keep * high_ret[:, k])
        )
        hold_k = np.where(hit, k, hold_k)
        chosen = chosen | hit
    hold_k[~np.isfinite(_take_at(close_ret, hold_k))] = -1
    return hold_k


def exit_time_state(mfe: np.ndarray, close_ret: np.ndarray, *, check_h: int, arm: float, early_h: int, late_h: int) -> np.ndarray:
    check = mfe[:, check_h - 1]
    weak = np.isfinite(check) & (check < arm)
    hold = np.where(weak, early_h - 1, late_h - 1).astype(np.int16)
    hold[~np.isfinite(_take_at(close_ret, hold))] = -1
    return hold


def apply_rule(
    rule_id: str,
    *,
    mfe: np.ndarray,
    high_ret: np.ndarray,
    close_ret: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
) -> np.ndarray:
    if rule_id == "BASE_D2_CLOSE":
        return exit_fixed_close(close_ret, 2)
    if rule_id == "BASE_D3_CLOSE":
        return exit_fixed_close(close_ret, 3)
    if rule_id == "BASE_D5_CLOSE":
        return exit_fixed_close(close_ret, 5)
    if rule_id == "BASE_D10_CLOSE":
        return exit_fixed_close(close_ret, 10)
    if rule_id == "BASE_D20_CLOSE":
        return exit_fixed_close(close_ret, 20)
    if rule_id == "GB_ARM5_HALF":
        return exit_giveback(mfe, close_ret, arm=ARM, frac=GB_HALF)
    if rule_id == "GB_ARM5_TWOTHIRDS":
        return exit_giveback(mfe, close_ret, arm=ARM, frac=GB_TWOTHIRDS)
    if rule_id == "STRUCT_ARM5_BREAK_LOW":
        return exit_struct_break_arm_low(high_ret, low, close, arm=ARM)
    if rule_id == "FAIL_KEEP_HALF":
        return exit_fail_keep_half(high_ret, close_ret, arm=ARM, keep=KEEP_HALF)
    if rule_id == "STATE_D2_ARM5_ELSE_D5":
        return exit_time_state(mfe, close_ret, check_h=2, arm=ARM, early_h=2, late_h=5)
    if rule_id == "STATE_D3_ARM5_ELSE_D10":
        return exit_time_state(mfe, close_ret, check_h=3, arm=ARM, early_h=3, late_h=10)
    raise KeyError(rule_id)


def score_exits(
    hold_k: np.ndarray,
    close_ret: np.ndarray,
    mfe: np.ndarray,
    mae: np.ndarray,
    d20_ret: np.ndarray,
    ew_by_h: np.ndarray,
    top10: np.ndarray,
    top5: np.ndarray,
) -> dict[str, Any]:
    realized = _take_at(close_ret, hold_k)
    mfe_ex = _take_at(mfe, hold_k)
    mae_ex = _take_at(mae, hold_k)
    hold_days = np.where(hold_k >= 0, hold_k + 1, np.nan)
    pcr = np.full(realized.shape, np.nan, dtype=np.float64)
    pos = np.isfinite(mfe_ex) & (mfe_ex > 0) & np.isfinite(realized)
    pcr[pos] = realized[pos] / mfe_ex[pos]
    give = np.where(np.isfinite(mfe_ex) & np.isfinite(realized), mfe_ex - realized, np.nan)
    meaningful = np.isfinite(mfe_ex) & (mfe_ex >= ARM)
    to_loser = meaningful & np.isfinite(realized) & (realized <= 0)
    ew = np.full(realized.shape, np.nan, dtype=np.float64)
    ok_h = (hold_k >= 0) & (hold_k < ew_by_h.shape[1])
    # ew_by_h is (n_signals, 20) aligned to signal rows
    ew[ok_h] = ew_by_h[np.flatnonzero(ok_h), hold_k[ok_h]]
    excess = realized - ew
    out = {
        "n": int(np.isfinite(realized).sum()),
        "mean": _mean(realized),
        "median": _median(realized),
        "trimmed_5pct_mean": two_tail_trim_mean(realized),
        "win_rate": _rate(realized, lambda x: x > 0),
        "p_le_m5": _rate(realized, lambda x: x <= -0.05),
        "p_le_m10": _rate(realized, lambda x: x <= -0.10),
        "hold_mean": _mean(hold_days),
        "hold_median": _median(hold_days),
        "mfe_mean": _mean(mfe_ex),
        "mfe_median": _median(mfe_ex),
        "mae_mean": _mean(mae_ex),
        "mae_median": _median(mae_ex),
        "pcr_mean": _mean(pcr),
        "pcr_median": _median(pcr),
        "pcr_n": int(np.isfinite(pcr).sum()),
        "mfe_nonpositive_n": int((np.isfinite(mfe_ex) & (mfe_ex <= 0)).sum()),
        "giveback_mean": _mean(give),
        "giveback_median": _median(give),
        "meaningful_n": int(meaningful.sum()),
        "profitable_to_loser_n": int(to_loser.sum()),
        "profitable_to_loser_rate": None if int(meaningful.sum()) == 0 else float(to_loser.sum() / meaningful.sum()),
        "excess_mean": _mean(excess),
        "d20_mean": _mean(d20_ret),
        "exit_minus_d20_mean": _mean(realized - d20_ret),
        "top10_n": int(top10.sum()),
        "top10_exit_mean": _mean(realized[top10]),
        "top10_d20_mean": _mean(d20_ret[top10]),
        "top5_n": int(top5.sum()),
        "top5_exit_mean": _mean(realized[top5]),
        "top5_d20_mean": _mean(d20_ret[top5]),
    }
    t10_d = _mean(d20_ret[top10])
    t10_e = _mean(realized[top10])
    out["top10_keep"] = None if t10_d is None or t10_d == 0 or t10_e is None else float(t10_e / t10_d)
    t5_d = _mean(d20_ret[top5])
    t5_e = _mean(realized[top5])
    out["top5_keep"] = None if t5_d is None or t5_d == 0 or t5_e is None else float(t5_e / t5_d)
    return out


def _path_baseline(mfe: np.ndarray, mae: np.ndarray, close_ret: np.ndarray, high_ret: np.ndarray) -> dict[str, Any]:
    d20_mfe = mfe[:, -1]
    d20_mae = mae[:, -1]
    d20_ret = close_ret[:, -1]
    give = d20_mfe - d20_ret
    meaningful = np.isfinite(d20_mfe) & (d20_mfe >= ARM)
    to_loser = meaningful & np.isfinite(d20_ret) & (d20_ret <= 0)
    peak_k = np.zeros(high_ret.shape[0], dtype=np.int16)
    seen = np.full(high_ret.shape[0], -np.inf)
    for k in range(high_ret.shape[1]):
        hit = np.isfinite(high_ret[:, k]) & (high_ret[:, k] > seen)
        peak_k = np.where(hit, k, peak_k)
        seen = np.where(hit, high_ret[:, k], seen)
    peak_day = peak_k + 1
    by_mark = {}
    for h in MFE_MARKS:
        by_mark[str(h)] = {
            "mfe_mean": _mean(mfe[:, h - 1]),
            "mfe_median": _median(mfe[:, h - 1]),
            "mae_mean": _mean(mae[:, h - 1]),
            "mae_median": _median(mae[:, h - 1]),
            "close_mean": _mean(close_ret[:, h - 1]),
            "close_median": _median(close_ret[:, h - 1]),
            "giveback_if_exit_close_mean": _mean(mfe[:, h - 1] - close_ret[:, h - 1]),
        }
    peak_hist = {}
    for h in MFE_MARKS:
        peak_hist[str(h)] = int(np.sum(meaningful & (peak_day == h)))
    peak_hist["other"] = int(np.sum(meaningful & ~np.isin(peak_day, MFE_MARKS)))
    give_by_peak = {}
    for h in MFE_MARKS:
        sel = meaningful & (peak_day == h)
        give_by_peak[str(h)] = {
            "n": int(sel.sum()),
            "giveback_mean": _mean(give[sel]),
            "d20_mean": _mean(d20_ret[sel]),
        }
    pcr = np.full(d20_ret.shape, np.nan)
    pos = np.isfinite(d20_mfe) & (d20_mfe > 0) & np.isfinite(d20_ret)
    pcr[pos] = d20_ret[pos] / d20_mfe[pos]
    return {
        "n": int(np.isfinite(d20_ret).sum()),
        "d20_mean": _mean(d20_ret),
        "d20_median": _median(d20_ret),
        "mfe20_mean": _mean(d20_mfe),
        "mfe20_median": _median(d20_mfe),
        "mae20_mean": _mean(d20_mae),
        "mae20_median": _median(d20_mae),
        "giveback20_mean": _mean(give),
        "giveback20_median": _median(give),
        "pcr20_mean": _mean(pcr),
        "pcr20_median": _median(pcr),
        "meaningful_n": int(meaningful.sum()),
        "meaningful_share": None if d20_mfe.size == 0 else float(np.mean(meaningful)),
        "profitable_to_loser_n": int(to_loser.sum()),
        "profitable_to_loser_rate": None if int(meaningful.sum()) == 0 else float(to_loser.sum() / meaningful.sum()),
        "peak_day_hist_among_meaningful": peak_hist,
        "giveback_by_peak_day": give_by_peak,
        "marks": by_mark,
        "share_peak_by_d5_among_meaningful": (
            None if int(meaningful.sum()) == 0
            else float(np.mean(peak_day[meaningful] <= 5))
        ),
        "share_peak_by_d10_among_meaningful": (
            None if int(meaningful.sum()) == 0
            else float(np.mean(peak_day[meaningful] <= 10))
        ),
    }


def run_study(*, max_symbols: int | None = None) -> dict[str, Any]:
    spec = require_valid_spec()
    head = _head()
    sel_sha = selection_spec_sha256()
    if max_symbols is None and head != REQUIRED_HEAD:
        raise RuntimeError(f"HEAD {head} != required {REQUIRED_HEAD}")
    if sel_sha != SELECTION_SHA_FROZEN:
        raise RuntimeError("selection arena spec SHA drifted")
    engine_src = getsource(build_engine_masks)
    if "feat.ret5 <= -0.12" not in engine_src:
        raise RuntimeError("Original S9 mutated")
    if "later_delisted" not in FORBIDDEN_PREDICTORS:
        raise RuntimeError("later_delisted must remain forbidden")
    payload: dict[str, Any] = {
        "phase": "S9_PROFIT_RETENTION_EXIT_V1",
        "head": head,
        "trading_arena_v3": False,
        "portfolio_simulation": False,
        "s9_mutation": False,
        "status": "running",
    }
    _write(payload)
    if max_symbols is not None:
        payload["status"] = "spec_only"
        return payload
    print("load market; Practical V1 3-clause overlay only", flush=True)
    market = load_selection_market()
    peak = _stop_if_hot(market.peak_rss_mb)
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
    print("extract D+1..D+20 paths", flush=True)
    paths = extract_paths(adj_open, adj_high, adj_low, adj, practical, dates_iso)
    entry = paths["entry"]
    high = paths["high"]
    low = paths["low"]
    close = paths["close"]
    mfe = running_mfe(high, entry)
    mae = running_mae(low, entry)
    close_ret = close_return(close, entry)
    hi_ret = high_return(high, entry)
    d20_ret = close_ret[:, -1]
    finite_d20 = np.isfinite(d20_ret)
    n_fin = int(finite_d20.sum())
    top10 = np.zeros(d20_ret.shape, dtype=bool)
    top5 = np.zeros(d20_ret.shape, dtype=bool)
    if n_fin >= 20:
        order = np.argsort(d20_ret[finite_d20])
        idx = np.flatnonzero(finite_d20)
        k10 = max(1, int(np.ceil(n_fin * 0.10)))
        k5 = max(1, int(np.ceil(n_fin * 0.05)))
        top10[idx[order[-k10:]]] = True
        top5[idx[order[-k5:]]] = True
    print("eligible EW by horizon for excess context", flush=True)
    ew_by_h = np.full((entry.size, MAX_HORIZON), np.nan, dtype=np.float64)
    rows = paths["rows"]
    for h in range(1, MAX_HORIZON + 1):
        fwd = forward_from_next_open(adj, adj_open, h)
        ew = _ew_forward(fwd, market.eligible)
        ew_by_h[:, h - 1] = ew[rows]
        del fwd, ew
    del adj, adj_open, adj_high, adj_low, volume, amount
    gc.collect()
    baseline = _path_baseline(mfe, mae, close_ret, hi_ret)
    period_masks = {
        name: (paths["day_iso"] >= start) & (paths["day_iso"] <= end)
        for name, (start, end) in WINDOWS.items()
    }
    year_masks = {year: paths["years"] == year for year in YEARS}
    rules_out: dict[str, Any] = {}
    for rule_id in RULE_IDS:
        print(f"rule {rule_id}", flush=True)
        hold = apply_rule(
            rule_id, mfe=mfe, high_ret=hi_ret, close_ret=close_ret,
            high=high, low=low, close=close,
        )
        full_score = score_exits(hold, close_ret, mfe, mae, d20_ret, ew_by_h, top10, top5)
        slices: dict[str, Any] = {}
        for name, pmask in {**period_masks, **{f"Y{y}": year_masks[y] for y in YEARS}}.items():
            if not pmask.any():
                continue
            hold_s = hold.copy()
            hold_s[~pmask] = -1
            t10 = top10 & pmask
            t5 = top5 & pmask
            slices[name] = score_exits(hold_s, close_ret, mfe, mae, d20_ret, ew_by_h, t10, t5)
        rules_out[rule_id] = {"FULL": full_score, "slices": slices}
        peak = _stop_if_hot(peak)
    d20 = rules_out["BASE_D20_CLOSE"]["FULL"]
    oos: dict[str, Any] = {}
    for rule_id in RULE_IDS:
        if rule_id.startswith("BASE_"):
            continue
        row = rules_out[rule_id]["FULL"]
        gb_cut = (
            row["giveback_mean"] is not None
            and d20["giveback_mean"] is not None
            and row["giveback_mean"] < d20["giveback_mean"]
        )
        pcr_up = (
            row["pcr_mean"] is not None
            and d20["pcr_mean"] is not None
            and row["pcr_mean"] > d20["pcr_mean"]
        )
        top_ok = row["top10_keep"] is not None and row["top10_keep"] >= TOP10_KEEP_MIN
        block_cuts = []
        for block in BLOCKS:
            b = rules_out[rule_id]["slices"].get(block) or {}
            d = rules_out["BASE_D20_CLOSE"]["slices"].get(block) or {}
            cut = (
                b.get("giveback_mean") is not None
                and d.get("giveback_mean") is not None
                and b["giveback_mean"] < d["giveback_mean"]
            )
            block_cuts.append(bool(cut))
        one_block_only = sum(block_cuts) == 1
        freeze = bool(gb_cut and pcr_up and top_ok and not one_block_only and sum(block_cuts) >= 2)
        oos[rule_id] = {
            "cuts_d20_giveback": gb_cut,
            "raises_pcr": pcr_up,
            "top10_keep_ok": top_ok,
            "block_giveback_cuts": dict(zip(BLOCKS, block_cuts, strict=True)),
            "one_block_only": one_block_only,
            "freeze_for_oos": freeze,
        }
    freeze_ids = [rid for rid, row in oos.items() if row["freeze_for_oos"]]
    pit = {
        "s9_untouched": "feat.ret5 <= -0.12" in engine_src,
        "practical_three_clause_only": True,
        "later_delisted_retained": True,
        "no_parameter_search": True,
        "no_portfolio": True,
        "amount_unit_ok": TUSHARE_AMOUNT_THRESHOLD * 1000 == TDX_AMOUNT_YUAN,
        "selection_sha_matches": sel_sha == SELECTION_SHA_FROZEN,
        "s9_count_frozen": True,
    }
    payload.update({
        "objective": spec["objective"],
        "population": {
            "practical_n": int(practical.sum()),
            "path_n": int(entry.size),
            "finite_entry_n": int(np.isfinite(entry).sum()),
            "finite_d20_n": int(finite_d20.sum()),
        },
        "baseline_path": baseline,
        "rules": rules_out,
        "oos_gates": oos,
        "freeze_for_oos_ids": freeze_ids,
        "pit": {**pit, "pit_violations": int(sum(1 for ok in pit.values() if ok is not True))},
        "s9_signals": S9_SIGNALS_FROZEN,
        "peak_rss_mb": peak,
        "status": "complete",
    })
    payload = _clean(payload)
    path = _write(payload)
    payload["artifact_path"] = str(path)
    _write(payload)
    return payload


def main() -> None:
    payload = run_study()
    print(json.dumps({
        "practical_n": (payload.get("population") or {}).get("practical_n"),
        "giveback20_mean": (payload.get("baseline_path") or {}).get("giveback20_mean"),
        "freeze_for_oos_ids": payload.get("freeze_for_oos_ids"),
        "artifact": payload.get("artifact_path"),
    }, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()

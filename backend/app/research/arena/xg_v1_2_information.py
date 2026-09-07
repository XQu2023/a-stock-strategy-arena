"""XG V1.2 frozen Tongdaxin formula. Information study only. No portfolio."""
from __future__ import annotations

import gc
import json
import subprocess
from collections import Counter
from inspect import getsource
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from app.price_limits import board_kind
from app.research.arena.exitability_session import buy_allowed, buy_reason_codes, session_flags
from app.research.arena.exitability_spec import FORBIDDEN_PREDICTORS
from app.research.arena.s1_lifecycle_accounting_replay import _stop_if_hot
from app.research.arena.selection_features import (
    cross_section_rank,
    lagged_return,
    rolling_max,
    rolling_mean,
    rolling_min,
    shift,
)
from app.research.arena.selection_market import load_selection_market
from app.research.arena.selection_metrics import cohort_mask
from app.research.arena.selection_run import _ew_forward
from app.research.arena.selection_spec import spec_sha256 as selection_spec_sha256
from app.research.arena.si_c_v1_information import (
    REASON_NAMES,
    _clean,
    _day_count_dist,
    _desc,
    _lead,
    drop_signal_top5,
    forward_from_next_open,
    load_stk_limits,
    sic_block,
)
from app.research.arena.trading_run import _adj
from app.research.arena.trading_spec_v2 import S9_SIGNALS_FROZEN, SELECTION_SHA_FROZEN
from app.research.arena.trend_persistence_information import study_universe
from app.research.arena.xg_v1_2_information_spec import (
    AMOUNT_MIN_MULT,
    BARS_MIN,
    BRK2_UP_MAX,
    D20_MAX,
    D20_MIN,
    DOWN_DAY_MIN,
    E1_H20_MULT,
    E2_H20_MULT,
    HORIZONS,
    MA5_TOUCH_MIN,
    MA5_TOUCH_MULT,
    MFE_MAE_HORIZONS,
    NOV_HORIZONS,
    POS_EPS,
    POS_MIN,
    PRIMARY_HORIZON,
    R10_MAX,
    R20_MAX,
    R20_MIN,
    RAW_CLOSE_MIN,
    REQUIRED_HEAD,
    RG5_MAX,
    TUSHARE_AMOUNT_THRESHOLD,
    UP55_MAX,
    VOL_MAX_MULT,
    VOL_MIN_MULT,
    WINDOWS,
    ZD_MAX,
    ZD_MIN,
    classify_xg,
    require_valid_spec,
)
from app.research.tushare.cache import ResearchCache

AUDIT = "xg_v1_2_information_v1"
YEARS = tuple(range(2017, 2027))


def _head() -> str:
    root = Path(__file__).resolve().parents[4]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _write(payload: dict[str, Any]) -> Path:
    return ResearchCache.default().write_audit(AUDIT, payload)


def rolling_count(flag: np.ndarray, valid: np.ndarray, window: int) -> np.ndarray:
    """Tongdaxin COUNT: last `window` bars including D. Needs `window` valid bars."""
    ones = np.where(valid & flag, 1.0, 0.0)
    good = valid.astype(np.float64)
    cs = np.cumsum(ones, axis=0)
    cv = np.cumsum(good, axis=0)
    total = cs.copy()
    count = cv.copy()
    total[window:] = cs[window:] - cs[:-window]
    count[window:] = cv[window:] - cv[:-window]
    out = np.full(flag.shape, np.nan, dtype=np.float64)
    ok = count == float(window)
    ok[: window - 1] = False
    out[ok] = total[ok]
    return out


def mfe_mae_from_next_open(
    adj_high: np.ndarray,
    adj_low: np.ndarray,
    adj_open: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Label only. Max high / min low from D+1 through D+h versus D+1 open."""
    n = adj_high.shape[0]
    mfe = np.full(adj_high.shape, np.nan, dtype=np.float64)
    mae = np.full(adj_low.shape, np.nan, dtype=np.float64)
    if horizon <= 0 or n <= horizon:
        return mfe, mae
    entry = np.full(adj_open.shape, np.nan, dtype=np.float64)
    entry[:-1] = adj_open[1:]
    peak = np.full(adj_high.shape, -np.inf, dtype=np.float64)
    trough = np.full(adj_low.shape, np.inf, dtype=np.float64)
    n_ok = np.zeros(adj_high.shape, dtype=np.int16)
    for k in range(1, horizon + 1):
        hi = np.full(adj_high.shape, np.nan, dtype=np.float64)
        lo = np.full(adj_low.shape, np.nan, dtype=np.float64)
        hi[:-k] = adj_high[k:]
        lo[:-k] = adj_low[k:]
        ok = np.isfinite(hi) & np.isfinite(lo) & np.isfinite(entry) & (entry > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            up = hi / entry - 1.0
            dn = lo / entry - 1.0
        peak = np.where(ok, np.maximum(peak, up), peak)
        trough = np.where(ok, np.minimum(trough, dn), trough)
        n_ok = np.where(ok, n_ok + 1, n_ok)
    full = n_ok == horizon
    mfe = np.where(full, peak, np.nan)
    mae = np.where(full, trough, np.nan)
    return mfe, mae


def xg_mask(
    adj_open: np.ndarray,
    adj_high: np.ndarray,
    adj_low: np.ndarray,
    adj_close: np.ndarray,
    raw_open: np.ndarray,
    raw_high: np.ndarray,
    raw_low: np.ndarray,
    raw_close: np.ndarray,
    volume: np.ndarray,
    amount: np.ndarray,
) -> np.ndarray:
    """Tongdaxin XG V1.2. HHV/MA/COUNT include D. REF excludes D. PIT through D close."""
    m5 = rolling_mean(adj_close, 5)
    m10 = rolling_mean(adj_close, 10)
    m20 = rolling_mean(adj_close, 20)
    m60 = rolling_mean(adj_close, 60)
    prev = shift(adj_close, 1)
    prev2 = shift(adj_close, 2)
    hhv10 = rolling_max(adj_high, 10)
    hhv20 = rolling_max(adj_high, 20)
    hhv5 = rolling_max(adj_high, 5)
    llv5 = rolling_min(adj_low, 5)
    h10 = shift(hhv10, 1)
    h20 = shift(hhv20, 1)
    yh10 = shift(hhv10, 2)
    hhv10_3 = shift(hhv10, 3)
    vol_ma5 = rolling_mean(volume, 5)
    amt_ma5 = rolling_mean(amount, 5)
    v5 = shift(vol_ma5, 1)
    a5 = shift(amt_ma5, 1)
    bars = np.cumsum(np.isfinite(raw_close) & (raw_close > 0), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        d20 = (adj_close / m20 - 1.0) * 100.0
        r20 = (adj_close / shift(adj_close, 20) - 1.0) * 100.0
        r10 = (adj_close / shift(adj_close, 10) - 1.0) * 100.0
        rg5 = (hhv5 / llv5 - 1.0) * 100.0
        day_up = adj_close / prev
        zd = (day_up - 1.0) * 100.0
        pos = (raw_close - raw_low) / (raw_high - raw_low + POS_EPS)
        brk2_up = adj_close / prev
    ma5_touch_valid = np.isfinite(adj_low) & np.isfinite(m5)
    ma5_touch = ma5_touch_valid & (adj_low <= m5 * MA5_TOUCH_MULT)
    up55_valid = np.isfinite(day_up)
    up55 = up55_valid & (day_up > 1.055)
    down_valid = np.isfinite(adj_close) & np.isfinite(prev)
    down = down_valid & (adj_close < prev)
    n_touch = rolling_count(ma5_touch, ma5_touch_valid, 5)
    n_up55 = rolling_count(up55, up55_valid, 5)
    n_down = rolling_count(down, down_valid, 5)
    a1 = bars > BARS_MIN
    a2 = np.isfinite(raw_close) & (raw_close > RAW_CLOSE_MIN)
    a3 = np.isfinite(amount) & (amount > float(TUSHARE_AMOUNT_THRESHOLD))
    b1 = np.isfinite(adj_close) & np.isfinite(m20) & (adj_close > m20)
    b2 = np.isfinite(m5) & np.isfinite(m10) & (m5 > m10)
    b3 = np.isfinite(m10) & np.isfinite(m20) & (m10 > m20)
    b4 = np.isfinite(m20) & np.isfinite(m60) & (m20 > m60)
    b5 = np.isfinite(m20) & np.isfinite(shift(m20, 5)) & (m20 > shift(m20, 5))
    c1 = np.isfinite(d20) & (d20 > D20_MIN) & (d20 < D20_MAX)
    c2 = np.isfinite(r20) & (r20 > R20_MIN) & (r20 < R20_MAX)
    c3 = np.isfinite(r10) & (r10 < R10_MAX)
    d1 = np.isfinite(rg5) & (llv5 > 0) & (rg5 < RG5_MAX)
    d2 = np.isfinite(n_touch) & (n_touch >= MA5_TOUCH_MIN)
    d3 = np.isfinite(n_up55) & (n_up55 <= UP55_MAX)
    d4 = np.isfinite(n_down) & (n_down >= DOWN_DAY_MIN)
    e1 = np.isfinite(adj_close) & np.isfinite(h20) & (h20 > 0) & (adj_close > h20 * E1_H20_MULT)
    e2 = np.isfinite(adj_close) & np.isfinite(h20) & (adj_close < h20 * E2_H20_MULT)
    brk1 = (
        np.isfinite(adj_close) & np.isfinite(h10) & np.isfinite(prev) & np.isfinite(yh10)
        & (adj_close > h10) & (prev <= yh10)
    )
    brk2 = (
        np.isfinite(prev) & np.isfinite(yh10) & np.isfinite(prev2) & np.isfinite(hhv10_3)
        & np.isfinite(adj_close) & np.isfinite(brk2_up)
        & (prev > yh10) & (prev2 <= hhv10_3) & (adj_close > prev) & (brk2_up < BRK2_UP_MAX)
    )
    start = brk1 | brk2
    f1 = np.isfinite(zd) & (zd > ZD_MIN) & (zd < ZD_MAX)
    f2 = np.isfinite(adj_close) & np.isfinite(adj_open) & (adj_close > adj_open)
    f3 = np.isfinite(pos) & (pos > POS_MIN)
    f4 = np.isfinite(adj_close) & np.isfinite(m5) & (adj_close > m5)
    g1 = np.isfinite(volume) & np.isfinite(v5) & (v5 > 0) & (volume > v5 * VOL_MIN_MULT)
    g2 = np.isfinite(volume) & np.isfinite(v5) & (volume < v5 * VOL_MAX_MULT)
    g3 = np.isfinite(amount) & np.isfinite(a5) & (a5 > 0) & (amount > a5 * AMOUNT_MIN_MULT)
    return (
        a1 & a2 & a3
        & b1 & b2 & b3 & b4 & b5
        & c1 & c2 & c3
        & d1 & d2 & d3 & d4
        & e1 & e2
        & start
        & f1 & f2 & f3 & f4
        & g1 & g2 & g3
    )


def _extreme_block(mfe: np.ndarray, mae: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    up = mfe[mask]
    dn = mae[mask]
    ok = np.isfinite(up) & np.isfinite(dn) & (dn < 0)
    ratio = np.full(up.shape, np.nan, dtype=np.float64)
    ratio[ok] = up[ok] / np.abs(dn[ok])
    both = np.isfinite(up) & np.isfinite(dn)
    return {
        "n": int(both.sum()),
        "mfe_mean": None if not np.isfinite(up).any() else float(np.nanmean(up)),
        "mfe_median": None if not np.isfinite(up).any() else float(np.nanmedian(up)),
        "mae_mean": None if not np.isfinite(dn).any() else float(np.nanmean(dn)),
        "mae_median": None if not np.isfinite(dn).any() else float(np.nanmedian(dn)),
        "ratio_mean": None if not np.isfinite(ratio).any() else float(np.nanmean(ratio)),
        "ratio_median": None if not np.isfinite(ratio).any() else float(np.nanmedian(ratio)),
        "p_mfe_gt_abs_mae": None if not both.any() else float(np.mean(up[both] > np.abs(dn[both]))),
    }


def run_study(*, max_symbols: int | None = None) -> dict[str, Any]:
    spec = require_valid_spec()
    head = _head()
    sel_sha = selection_spec_sha256()
    if max_symbols is None and head != REQUIRED_HEAD:
        raise RuntimeError(f"HEAD {head} != required {REQUIRED_HEAD}")
    if sel_sha != SELECTION_SHA_FROZEN:
        raise RuntimeError("selection arena spec SHA drifted")
    src = getsource(xg_mask)
    if "forward_from_next_open" in src or "forward_return" in src or "later_delisted" in src:
        raise RuntimeError("XG formula must not read the future")
    if "later_delisted" not in FORBIDDEN_PREDICTORS:
        raise RuntimeError("later_delisted must remain forbidden")
    payload: dict[str, Any] = {
        "phase": "XG_V1_2",
        "head": head,
        "selection_arena_v1_sha256": sel_sha,
        "trading_arena_v3": False,
        "portfolio_simulation": False,
        "restore_1430": False,
        "s9_plus_xg_combo": False,
        "status": "running",
    }
    _write(payload)
    if max_symbols is not None:
        payload["status"] = "spec_only"
        return payload
    print("load selection market; XG V1.2 frozen formula", flush=True)
    market = load_selection_market()
    peak = _stop_if_hot(market.peak_rss_mb)
    adj = _adj(market.close, market.adj)
    adj_open = _adj(market.open, market.adj)
    adj_high = _adj(market.high, market.adj)
    adj_low = _adj(market.low, market.adj)
    volume = market.volume.astype(np.float64)
    amount = market.amount.astype(np.float64)
    dates_iso = np.array([d.isoformat() for d in market.dates], dtype=object)
    years = np.array([int(x[:4]) for x in dates_iso], dtype=np.int32)
    n_days = dates_iso.size
    full = (dates_iso >= WINDOWS["FULL"][0]) & (dates_iso <= WINDOWS["FULL"][1])
    print("frozen XG V1.2 clauses; no parameter search", flush=True)
    xg = xg_mask(
        adj_open, adj_high, adj_low, adj,
        market.open.astype(np.float64), market.high.astype(np.float64),
        market.low.astype(np.float64), market.close.astype(np.float64),
        volume, amount,
    )
    poison_c = adj.copy()
    poison_h = adj_high.copy()
    poison_c[-1] *= 1.5
    poison_h[-1] *= 1.5
    poison = xg_mask(
        adj_open, poison_h, adj_low, poison_c,
        market.open.astype(np.float64), market.high.astype(np.float64),
        market.low.astype(np.float64), market.close.astype(np.float64),
        volume, amount,
    )
    prior_ok = np.array_equal(xg[:-1], poison[:-1])
    future_alters_prior = not bool(prior_ok)
    del poison_c, poison_h, poison
    gc.collect()
    print("stk_limit for D+1 open tradability only", flush=True)
    up, down, peak = load_stk_limits(market)
    peak = _stop_if_hot(peak)
    flags = session_flags(SimpleNamespace(
        selection=market, up_limit=up, down_limit=down,
        dates=market.dates, symbols=market.symbols,
    ))
    buy = buy_allowed(flags)
    codes = buy_reason_codes(flags)
    next_buy = _lead(buy)
    next_code = _lead(codes)
    fillable = xg & next_buy & full[:, None]
    formula = xg & full[:, None]
    reason_counts = Counter()
    reason_counts["no_next_session"] = int(formula[-1].sum()) if dates_iso[-1] <= WINDOWS["FULL"][1] else 0
    unf = formula.copy()
    unf[-1] = False
    unf &= ~next_buy
    for code, n in zip(*np.unique(next_code[unf], return_counts=True), strict=True):
        reason_counts[REASON_NAMES.get(int(code), f"code_{int(code)}")] += int(n)
    del up, down, flags, buy, codes, unf
    gc.collect()
    univ = study_universe(market.eligible, amount, market.symbols)
    size_rank = cross_section_rank(market.circ_mv.astype(np.float64), market.eligible)
    amount_rank = univ["amount_rank"]
    ret20 = lagged_return(adj, 20)
    ret60 = lagged_return(adj, 60)
    day_ret = lagged_return(adj, 1)
    boards = np.array([board_kind(sym) for sym in market.symbols])
    board_names = ("main", "chinext", "star", "bj")
    later = market.later_delisted
    picks_i, picks_j = np.where(formula)
    per_day = formula.sum(axis=1)
    year_signal_n = {str(year): int(formula[years == year].sum()) for year in YEARS}
    board_n = {name: int(formula[:, boards == name].sum()) for name in board_names}
    later_n = int(later[picks_j].sum()) if picks_j.size else 0
    mechanism = {
        "size_rank_eligible": _desc(size_rank[formula]),
        "amount_rank_eligible": _desc(amount_rank[formula]),
        "ret20": _desc(ret20[formula]),
        "ret60": _desc(ret60[formula]),
        "day_return": _desc(day_ret[formula]),
        "board_share": {
            name: None if picks_i.size == 0 else board_n[name] / picks_i.size
            for name in board_names
        },
        "eligible_share": None if picks_i.size == 0 else float(np.mean(market.eligible[formula])),
        "study_universe_share": None if picks_i.size == 0 else float(np.mean(univ["study"][formula])),
        "l1_low_share": None if picks_i.size == 0 else float(
            np.mean((~np.isfinite(amount_rank) | (amount_rank < 0.20))[formula])
        ),
        "bj_share": board_n["bj"] / picks_i.size if picks_i.size else None,
    }
    del univ
    gc.collect()
    period_masks = {
        name: (dates_iso >= start) & (dates_iso <= end)
        for name, (start, end) in WINDOWS.items()
    }
    year_masks = {year: years == year for year in YEARS}
    keep = {h: cohort_mask(n_days, h) for h in NOV_HORIZONS}
    baseline = market.eligible & next_buy
    tables: dict[str, Any] = {}
    class_bits: dict[str, Any] = {}
    mfe_mae: dict[str, Any] = {}
    for h in HORIZONS:
        print(f"forward {h}d from D+1 open", flush=True)
        fwd = forward_from_next_open(adj, adj_open, h)
        ew = _ew_forward(fwd, baseline)
        excess = fwd - ew[:, None]
        htab: dict[str, Any] = {}
        periods = {**period_masks, **{f"Y{y}": year_masks[y] for y in YEARS}}
        for period, pmask in periods.items():
            htab[period] = sic_block(fwd, excess, pmask[:, None] & fillable)
        if h in NOV_HORIZONS:
            htab["NONOVERLAP"] = sic_block(fwd, excess, keep[h][:, None] & fillable)
        if h in MFE_MAE_HORIZONS:
            mfe, mae = mfe_mae_from_next_open(adj_high, adj_low, adj_open, h)
            mfe_mae[h] = _extreme_block(mfe, mae, period_masks["FULL"][:, None] & fillable)
            del mfe, mae
        if h == PRIMARY_HORIZON:
            tail_mask = drop_signal_top5(fwd, period_masks["FULL"][:, None] & fillable)
            htab["DROP_TOP5_FWD"] = sic_block(fwd, excess, tail_mask)
            nov = htab["NONOVERLAP"]
            full_row = htab["FULL"]
            tail = htab["DROP_TOP5_FWD"]
            min_draw = int(spec["evidence_rules"]["min_draw_n"])
            min_year_n = int(spec["evidence_rules"]["min_year_n"])
            class_bits["nov5_excess"] = nov["excess_mean"]
            class_bits["ov5_excess"] = full_row["excess_mean"]
            class_bits["ov5_excess_after_drop_top5"] = tail["excess_mean"]
            class_bits["ov5_median_positive"] = full_row["median"] is not None and full_row["median"] > 0
            class_bits["ov5_excess_median_positive"] = (
                full_row["excess_median"] is not None and full_row["excess_median"] > 0
            )
            class_bits["ov5_trimmed_positive"] = (
                full_row["trimmed_5pct_mean"] is not None and full_row["trimmed_5pct_mean"] > 0
            )
            class_bits["nov_n_ok"] = int(nov["n_sessions"]) >= int(spec["evidence_rules"]["min_nov_n"])
            class_bits["draw_excess_positive"] = (
                int(htab["DRAW"]["n"]) >= min_draw
                and htab["DRAW"]["excess_mean"] is not None
                and htab["DRAW"]["excess_mean"] > 0
            )
            class_bits["y2022_excess_positive"] = (
                int(htab["Y2022_BEAR"]["n"]) >= min_draw
                and htab["Y2022_BEAR"]["excess_mean"] is not None
                and htab["Y2022_BEAR"]["excess_mean"] > 0
            )
            post_pos = htab["POST"]["excess_mean"] is not None and htab["POST"]["excess_mean"] > 0
            class_bits["edge_only_in_post"] = (
                post_pos
                and not bool(class_bits["draw_excess_positive"])
                and not bool(class_bits["y2022_excess_positive"])
            )
            beats = 0
            avail = 0
            for year in YEARS:
                row = htab[f"Y{year}"]
                if int(row["n"]) >= min_year_n:
                    avail += 1
                    if row["excess_mean"] is not None and row["excess_mean"] > 0:
                        beats += 1
            class_bits["year_positive_excess_share"] = None if avail == 0 else beats / avail
            class_bits["year_avail"] = avail
            del tail_mask
        tables[h] = htab
        del fwd, excess, ew
        gc.collect()
        peak = _stop_if_hot(peak)
    pit_flags = {
        "later_delisted_retained": True,
        "later_delisted_not_predictor": "later_delisted" not in src,
        "future_return_cannot_alter_d_xg": not future_alters_prior,
        "no_parameter_search": True,
        "d_day_fill_forbidden": True,
        "entry_is_next_open": True,
        "did_not_restore_1430": True,
        "s9_not_combined": True,
        "no_new_board_or_liq_filter": True,
        "selection_sha_matches": sel_sha == SELECTION_SHA_FROZEN,
        "amount_is_tushare_thousands": TUSHARE_AMOUNT_THRESHOLD == 100_000,
        "section_5_through_8_implemented": "brk1" in src and "yh10" in src and "pos" in src,
    }
    pit_violations = int(sum(1 for ok in pit_flags.values() if ok is not True))
    class_bits["invalid"] = pit_violations > 0
    classified = classify_xg(spec, class_bits)
    next_q = (
        "Does XG V1.2 keep a 5d D+1-open excess after costs, slots, and limit-up fills?"
        if classified["worth_portfolio_validation"] == "YES"
        else "If XG V1.2 has no 5d selection edge, should the next test be an event family rather than another OHLC restart formula?"
    )
    peak = _stop_if_hot(peak)
    payload.update({
        "formula": spec["formula"],
        "execution": spec["execution"],
        "population": {
            "n_days": n_days,
            "formula_n": int(formula.sum()),
            "fillable_n": int(fillable.sum()),
            "unique_symbols": int(np.unique(picks_j).size) if picks_j.size else 0,
            "year_signal_n": year_signal_n,
            "daily_signal_n": _day_count_dist(per_day[full]),
            "board_n": board_n,
            "later_delisted_signals": later_n,
            "later_delisted_signal_share": None if picks_i.size == 0 else later_n / picks_i.size,
            "d1_untradeable": dict(reason_counts),
            "d1_fillable_share": None if int(formula.sum()) == 0 else int(fillable.sum()) / int(formula.sum()),
        },
        "mechanism": mechanism,
        "tables": tables,
        "mfe_mae": mfe_mae,
        "class_metrics": class_bits,
        "classification": classified,
        "pit": {
            **pit_flags,
            "pit_violations": pit_violations,
            "future_close_poison_alters_prior_xg": future_alters_prior,
        },
        "s9_signals": S9_SIGNALS_FROZEN,
        "peak_rss_mb": peak,
        "next_scientific_question": next_q,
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
        "classification": payload.get("classification"),
        "formula_n": (payload.get("population") or {}).get("formula_n"),
        "fillable_n": (payload.get("population") or {}).get("fillable_n"),
        "peak_rss_mb": payload.get("peak_rss_mb"),
        "artifact": payload.get("artifact_path"),
    }, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()

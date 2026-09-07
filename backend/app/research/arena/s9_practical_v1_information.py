"""S9-PRACTICAL-V1 A/B. Three tradability clauses only. Original S9 frozen."""
from __future__ import annotations

import gc
import json
import subprocess
from inspect import getsource
from pathlib import Path
from typing import Any

import numpy as np

from app.price_limits import board_kind
from app.research.arena.exitability_spec import FORBIDDEN_PREDICTORS
from app.research.arena.s1_lifecycle_accounting_replay import _stop_if_hot
from app.research.arena.s9_practical_v1_information_spec import (
    BARS_MIN,
    CROWD_HORIZONS,
    HORIZONS,
    IDENTITY_CASES,
    IDENTITY_DAY,
    MFE_MAE_HORIZONS,
    NOV_HORIZONS,
    PRIMARY_HORIZON,
    RAW_CLOSE_MIN,
    REQUIRED_HEAD,
    SECONDARY_HORIZON,
    TDX_AMOUNT_YUAN,
    TUSHARE_AMOUNT_THRESHOLD,
    WATERFALL_ORDER,
    WINDOWS,
    require_valid_spec,
)
from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.selection_market import load_selection_market
from app.research.arena.selection_metrics import cohort_mask
from app.research.arena.selection_run import _ew_forward
from app.research.arena.selection_spec import spec_sha256 as selection_spec_sha256
from app.research.arena.si_c_v1_information import (
    _clean,
    _day_count_dist,
    _desc,
    drop_signal_top5,
    forward_from_next_open,
    sic_block,
)
from app.research.arena.trading_run import _adj
from app.research.arena.trading_spec_v2 import S9_SIGNALS_FROZEN, SELECTION_SHA_FROZEN
from app.research.arena.trend_persistence_information import study_universe
from app.research.arena.xg_v1_2_information import mfe_mae_from_next_open
from app.research.tushare.cache import ResearchCache

AUDIT = "s9_practical_v1_information_v1"
YEARS = tuple(range(2017, 2027))
BOARD_NAMES = ("main", "chinext", "star", "bj")
COMPARE_KEYS = (
    "mean", "median", "win_rate", "excess_mean", "excess_median",
    "trimmed_5pct_mean", "mean_ex_top5", "p10", "p90",
    "p_ge_10", "p_ge_20", "p_le_m10", "p_le_m20", "p_le_m5",
)
BANNED_PRACTICAL_TOKENS = (
    "later_delisted", "NOTLD", "DTPRICE", "NAMELIKE", "st_or_star",
    "delist_name", "bar_is_halted", "board_kind",
)


def _head() -> str:
    root = Path(__file__).resolve().parents[4]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _write(payload: dict[str, Any]) -> Path:
    return ResearchCache.default().write_audit(AUDIT, payload)


def listed_bar_count(raw_close: np.ndarray) -> np.ndarray:
    """Tongdaxin BARSCOUNT(C): cumulative sessions with a finite raw close."""
    return np.cumsum(np.isfinite(raw_close) & (raw_close > 0), axis=0)


def practical_clause_masks(*, raw_close: np.ndarray, amount: np.ndarray) -> dict[str, np.ndarray]:
    """Practical V1: bars>120, raw C>3, amount>50m Tushare thousands. Overlay only."""
    bars = listed_bar_count(raw_close)
    fail = {
        "bars120": ~(bars > BARS_MIN),
        "raw_close_gt3": ~(np.isfinite(raw_close) & (raw_close > RAW_CLOSE_MIN)),
        "amount50m": ~(np.isfinite(amount) & (amount > float(TUSHARE_AMOUNT_THRESHOLD))),
    }
    keep = ~fail["bars120"] & ~fail["raw_close_gt3"] & ~fail["amount50m"]
    return {**fail, "keep": keep, "bars": bars}


def apply_practical(s9: np.ndarray, clauses: dict[str, np.ndarray]) -> np.ndarray:
    return s9 & clauses["keep"]


def _share(mask: np.ndarray, pred: np.ndarray) -> float | None:
    n = int(mask.sum())
    if n == 0:
        return None
    return float(np.mean(pred[mask]))


def _corr(x: np.ndarray, y: np.ndarray) -> float | None:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < 5:
        return None
    val = float(np.corrcoef(a[ok], b[ok])[0, 1])
    return None if val != val else val


def _delta(keep: dict[str, Any], base: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in keys:
        a = keep.get(key)
        b = base.get(key)
        if a is None or b is None:
            out[key] = None
        else:
            out[key] = float(a) - float(b)
    return out


def _pct(values: np.ndarray, q: float) -> float | None:
    arr = values[np.isfinite(values)]
    if arr.size == 0:
        return None
    return float(np.percentile(arr, q))


def average_rank_quintiles(values: np.ndarray) -> np.ndarray:
    """Tied daily counts share a quintile. Frozen before looking at returns."""
    n = int(values.size)
    out = np.zeros(n, dtype=np.int8)
    if n == 0:
        return out
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        avg = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg
        i = j
    q = np.ceil(ranks / n * 5.0).astype(np.int8)
    q = np.clip(q, 1, 5)
    return q


def path_block(mfe: np.ndarray, mae: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    up = mfe[mask]
    dn = mae[mask]
    adv = np.where(np.isfinite(dn), -dn, np.nan)
    both = np.isfinite(up) & np.isfinite(adv)
    return {
        "n": int(both.sum()),
        "mfe_median": _pct(up, 50),
        "mfe_p75": _pct(up, 75),
        "mfe_p90": _pct(up, 90),
        "mae_median": _pct(dn, 50),
        "adverse_median": _pct(adv, 50),
        "adverse_p75": _pct(adv, 75),
        "adverse_p90": _pct(adv, 90),
        "p_mfe_gt_adverse": None if not both.any() else float(np.mean(up[both] > adv[both])),
        "median_mfe_minus_adverse": (
            None if _pct(up, 50) is None or _pct(adv, 50) is None
            else float(_pct(up, 50) - _pct(adv, 50))
        ),
    }


def _group_population(
    mask: np.ndarray,
    *,
    dates_iso: np.ndarray,
    years: np.ndarray,
    full: np.ndarray,
    boards: np.ndarray,
    later: np.ndarray,
    size_rank: np.ndarray,
    amount_rank: np.ndarray,
) -> dict[str, Any]:
    formula = mask & full[:, None]
    picks_i, picks_j = np.where(formula)
    board_n = {name: int(formula[:, boards == name].sum()) for name in BOARD_NAMES}
    later_n = int(later[picks_j].sum()) if picks_j.size else 0
    n_formula = int(formula.sum())
    return {
        "n": n_formula,
        "unique_symbols": int(np.unique(picks_j).size) if picks_j.size else 0,
        "year_signal_n": {str(year): int(formula[years == year].sum()) for year in YEARS},
        "daily_signal_n": _day_count_dist(formula.sum(axis=1)[full]),
        "board_n": board_n,
        "board_share": {
            name: None if picks_i.size == 0 else board_n[name] / picks_i.size
            for name in BOARD_NAMES
        },
        "later_delisted_signals": later_n,
        "later_delisted_signal_share": None if picks_i.size == 0 else later_n / picks_i.size,
        "size_rank_eligible": _desc(size_rank[formula]),
        "amount_rank_eligible": _desc(amount_rank[formula]),
        "size_bottom20_share": _share(formula, np.isfinite(size_rank) & (size_rank <= 0.20)),
        "size_top20_share": _share(formula, np.isfinite(size_rank) & (size_rank >= 0.80)),
        "liq_bottom20_share": _share(formula, ~np.isfinite(amount_rank) | (amount_rank < 0.20)),
    }


def _horizon_pack(
    fwd: np.ndarray,
    excess: np.ndarray,
    mask: np.ndarray,
    periods: dict[str, np.ndarray],
    year_masks: dict[int, np.ndarray],
    keep_h: np.ndarray,
) -> dict[str, Any]:
    htab: dict[str, Any] = {}
    for period, pmask in {**periods, **{f"Y{y}": year_masks[y] for y in YEARS}}.items():
        htab[period] = sic_block(fwd, excess, pmask[:, None] & mask)
    htab["NONOVERLAP"] = sic_block(fwd, excess, keep_h[:, None] & mask)
    htab["DROP_TOP5_FWD"] = sic_block(
        fwd, excess, drop_signal_top5(fwd, periods["FULL"][:, None] & mask),
    )
    return htab


def _day_group_stats(
    mask_2d: np.ndarray,
    fwd: np.ndarray,
    excess: np.ndarray,
    mfe: np.ndarray | None,
    mae: np.ndarray | None,
    day_sel: np.ndarray,
) -> dict[str, Any]:
    if not day_sel.any():
        return {"n_days": 0, "n_signals": 0}
    sub = np.zeros(mask_2d.shape, dtype=bool)
    sub[day_sel] = mask_2d[day_sel]
    ret = fwd[sub]
    ex = excess[sub]
    finite = ret[np.isfinite(ret)]
    row: dict[str, Any] = {
        "n_days": int(day_sel.sum()),
        "n_signals": int(sub.sum()),
        "mean": None if finite.size == 0 else float(finite.mean()),
        "median": None if finite.size == 0 else float(np.median(finite)),
        "excess_mean": None if not np.isfinite(ex).any() else float(np.nanmean(ex)),
        "p_le_m10": None if finite.size == 0 else float(np.mean(finite <= -0.10)),
        "p_le_m5": None if finite.size == 0 else float(np.mean(finite <= -0.05)),
    }
    if mfe is not None and mae is not None:
        path = path_block(mfe, mae, sub)
        row["mfe_median"] = path["mfe_median"]
        row["mae_median"] = path["mae_median"]
        row["adverse_p75"] = path["adverse_p75"]
        row["adverse_p90"] = path["adverse_p90"]
    return row


def identity_check(
    *,
    symbols: tuple[str, ...],
    dates_iso: np.ndarray,
    s9: np.ndarray,
    practical: np.ndarray,
    clauses: dict[str, np.ndarray],
    raw_close: np.ndarray,
    amount: np.ndarray,
    adj_close: np.ndarray,
    adj_open: np.ndarray,
) -> dict[str, Any]:
    last = str(dates_iso[-1])
    days = []
    for day in (IDENTITY_DAY, last):
        if day in dates_iso and day not in days:
            days.append(day)
    rows = []
    for symbol, name in IDENTITY_CASES:
        if symbol not in symbols:
            rows.append({
                "symbol": symbol, "name": name, "in_universe": False,
                "note": "not in frozen research universe",
            })
            continue
        j = symbols.index(symbol)
        per_day = []
        for day in days:
            i = int(np.flatnonzero(dates_iso == day)[0])
            prev = float(adj_close[i - 1, j]) if i > 0 else float("nan")
            close = float(adj_close[i, j])
            open_ = float(adj_open[i, j])
            per_day.append({
                "date": day,
                "original_s9": bool(s9[i, j]),
                "practical": bool(practical[i, j]),
                "bars": None if not np.isfinite(clauses["bars"][i, j]) else float(clauses["bars"][i, j]),
                "raw_close": None if not np.isfinite(raw_close[i, j]) else float(raw_close[i, j]),
                "amount_tushare_thousands": None if not np.isfinite(amount[i, j]) else float(amount[i, j]),
                "amount_yuan": None if not np.isfinite(amount[i, j]) else float(amount[i, j]) * 1000.0,
                "fail_bars120": bool(clauses["bars120"][i, j]),
                "fail_c_gt3": bool(clauses["raw_close_gt3"][i, j]),
                "fail_amount50m": bool(clauses["amount50m"][i, j]),
                "adj_close_gt_open": bool(np.isfinite(close) and np.isfinite(open_) and close > open_),
                "adj_close_ge_prev": bool(np.isfinite(close) and np.isfinite(prev) and close >= prev),
            })
        rows.append({
            "symbol": symbol, "name": name, "in_universe": True, "days": per_day,
        })
    return {
        "calendar_day": IDENTITY_DAY,
        "calendar_day_in_research_cache": IDENTITY_DAY in set(dates_iso.tolist()),
        "research_window_last_date": last,
        "must_not_change_parameters": True,
        "names": rows,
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
    practical_src = getsource(practical_clause_masks)
    if "feat.ret5 <= -0.12" not in engine_src or "feat.ret20 <= -0.15" not in engine_src:
        raise RuntimeError("Original S9 clauses mutated")
    if any(token in practical_src for token in BANNED_PRACTICAL_TOKENS):
        raise RuntimeError("Practical mask must not add ST/NAMELIKE/NOTLD/board/halt filters")
    if "later_delisted" not in FORBIDDEN_PREDICTORS:
        raise RuntimeError("later_delisted must remain forbidden")
    payload: dict[str, Any] = {
        "phase": "S9_PRACTICAL_V1",
        "head": head,
        "selection_arena_v1_sha256": sel_sha,
        "trading_arena_v3": False,
        "portfolio_simulation": False,
        "restore_1430": False,
        "s9_mutation": False,
        "notld_in_ab": False,
        "namelike_in_ab": False,
        "status": "running",
    }
    _write(payload)
    if max_symbols is not None:
        payload["status"] = "spec_only"
        return payload
    print("load selection market; Original S9 frozen; 3-clause Practical only", flush=True)
    market = load_selection_market()
    peak = _stop_if_hot(market.peak_rss_mb)
    adj = _adj(market.close, market.adj)
    adj_open = _adj(market.open, market.adj)
    adj_high = _adj(market.high, market.adj)
    adj_low = _adj(market.low, market.adj)
    volume = market.volume.astype(np.float64)
    amount = market.amount.astype(np.float64)
    raw_close = market.close.astype(np.float64)
    dates_iso = np.array([d.isoformat() for d in market.dates], dtype=object)
    years = np.array([int(x[:4]) for x in dates_iso], dtype=np.int32)
    n_days = dates_iso.size
    full = (dates_iso >= WINDOWS["FULL"][0]) & (dates_iso <= WINDOWS["FULL"][1])
    feat = prepare_features(
        adj_open=adj_open, adj_high=adj_high, adj_low=adj_low, adj_close=adj,
        volume=volume, amount=amount, circ_mv=market.circ_mv.astype(np.float64),
        eligible=market.eligible,
    )
    s9 = build_engine_masks(feat)["S9"]
    s9_n = int(s9.sum())
    if s9_n != S9_SIGNALS_FROZEN:
        raise RuntimeError(f"S9 count {s9_n} != {S9_SIGNALS_FROZEN}")
    poison_c = adj.copy()
    poison_o = adj_open.copy()
    poison_raw = raw_close.copy()
    poison_c[-1] *= 1.5
    poison_o[-1] *= 1.5
    poison_raw[-1] *= 1.5
    poison_feat = prepare_features(
        adj_open=poison_o, adj_high=adj_high, adj_low=adj_low, adj_close=poison_c,
        volume=volume, amount=amount, circ_mv=market.circ_mv.astype(np.float64),
        eligible=market.eligible,
    )
    poison_s9 = build_engine_masks(poison_feat)["S9"]
    s9_prior_ok = np.array_equal(s9[:-1], poison_s9[:-1])
    del poison_feat, poison_s9, poison_c, poison_o
    gc.collect()
    clauses = practical_clause_masks(raw_close=raw_close, amount=amount)
    practical = apply_practical(s9, clauses)
    poison_clauses = practical_clause_masks(raw_close=poison_raw, amount=amount)
    poison_practical = apply_practical(s9, poison_clauses)
    practical_prior_ok = np.array_equal(practical[:-1], poison_practical[:-1])
    del poison_raw, poison_clauses, poison_practical
    gc.collect()
    if bool(np.any(practical & ~s9)):
        raise RuntimeError("Practical escaped Original S9")
    orig_full = s9 & full[:, None]
    pract_full = practical & full[:, None]
    dropped_full = orig_full & ~pract_full
    fb = orig_full & clauses["bars120"]
    fc = orig_full & clauses["raw_close_gt3"]
    fa = orig_full & clauses["amount50m"]
    overlap = {
        "bars120": int(fb.sum()),
        "raw_close_gt3": int(fc.sum()),
        "amount50m": int(fa.sum()),
        "bars_only": int((fb & ~fc & ~fa).sum()),
        "c_only": int((~fb & fc & ~fa).sum()),
        "amount_only": int((~fb & ~fc & fa).sum()),
        "bars_and_c": int((fb & fc & ~fa).sum()),
        "bars_and_amount": int((fb & ~fc & fa).sum()),
        "c_and_amount": int((~fb & fc & fa).sum()),
        "all_three": int((fb & fc & fa).sum()),
        "any": int((fb | fc | fa).sum()),
    }
    independent = {name: int((orig_full & clauses[name]).sum()) for name in WATERFALL_ORDER}
    remain = orig_full.copy()
    exclusive_n: dict[str, int] = {}
    exclusive_masks: dict[str, np.ndarray] = {}
    for name in WATERFALL_ORDER:
        dropped = remain & clauses[name]
        exclusive_masks[name] = dropped
        exclusive_n[name] = int(dropped.sum())
        remain = remain & ~clauses[name]
    if int(remain.sum()) != int(pract_full.sum()):
        raise RuntimeError("waterfall remainder drifted from Practical")
    univ = study_universe(market.eligible, amount, market.symbols)
    size_rank = feat.rank_circ
    amount_rank = univ["amount_rank"]
    boards = np.array([board_kind(sym) for sym in market.symbols])
    later = market.later_delisted
    populations = {
        "original": _group_population(
            s9, dates_iso=dates_iso, years=years, full=full, boards=boards,
            later=later, size_rank=size_rank, amount_rank=amount_rank,
        ),
        "practical": _group_population(
            practical, dates_iso=dates_iso, years=years, full=full, boards=boards,
            later=later, size_rank=size_rank, amount_rank=amount_rank,
        ),
        "removed": _group_population(
            dropped_full, dates_iso=dates_iso, years=years, full=full, boards=boards,
            later=later, size_rank=size_rank, amount_rank=amount_rank,
        ),
    }
    orig_n = int(populations["original"]["n"])
    populations["practical"]["retention_rate"] = (
        None if orig_n == 0 else populations["practical"]["n"] / orig_n
    )
    populations["removed"]["drop_rate"] = (
        None if orig_n == 0 else populations["removed"]["n"] / orig_n
    )
    ident = identity_check(
        symbols=market.symbols, dates_iso=dates_iso, s9=s9, practical=practical,
        clauses=clauses, raw_close=raw_close, amount=amount,
        adj_close=adj, adj_open=adj_open,
    )
    del univ, feat
    gc.collect()
    period_masks = {
        name: (dates_iso >= start) & (dates_iso <= end)
        for name, (start, end) in WINDOWS.items()
    }
    year_masks = {year: years == year for year in YEARS}
    keep = {h: cohort_mask(n_days, h) for h in NOV_HORIZONS}
    baseline = market.eligible
    groups = ("original", "practical", "removed")
    masks = {"original": orig_full, "practical": pract_full, "removed": dropped_full}
    tables: dict[str, dict[int, Any]] = {name: {} for name in groups}
    mfe_mae: dict[str, dict[int, Any]] = {name: {} for name in groups}
    exclusive_tables: dict[str, dict[int, Any]] = {name: {} for name in WATERFALL_ORDER}
    daily_n = orig_full.sum(axis=1).astype(np.float64)
    day_ok = full & (daily_n >= 1)
    q_ids = np.zeros(n_days, dtype=np.int8)
    q_ids[day_ok] = average_rank_quintiles(daily_n[day_ok])
    p95 = None if not day_ok.any() else float(np.quantile(daily_n[day_ok], 0.95))
    extreme = day_ok & (daily_n >= p95) if p95 is not None else np.zeros(n_days, dtype=bool)
    top_idx = np.argsort(daily_n)[::-1]
    extreme_days = []
    for i in top_idx:
        if not day_ok[i]:
            continue
        extreme_days.append({"date": str(dates_iso[i]), "n": int(daily_n[i])})
        if len(extreme_days) >= 5:
            break
    crowding: dict[str, Any] = {
        "method": "average_rank_quintiles",
        "population": "original_s9_days_with_ge_1",
        "days_with_signal": int(day_ok.sum()),
        "p95_daily_n": p95,
        "extreme_n_days": int(extreme.sum()),
        "extreme_top_dates_by_n": extreme_days,
        "quintile_n_range": {},
        "horizons": {},
        "not_a_market_filter": True,
    }
    for q in range(1, 6):
        sel = day_ok & (q_ids == q)
        crowding["quintile_n_range"][f"Q{q}"] = {
            "n_days": int(sel.sum()),
            "n_min": None if not sel.any() else int(daily_n[sel].min()),
            "n_max": None if not sel.any() else int(daily_n[sel].max()),
            "n_signals": int(daily_n[sel].sum()) if sel.any() else 0,
        }
    for h in HORIZONS:
        print(f"forward {h}d from D+1 open", flush=True)
        fwd = forward_from_next_open(adj, adj_open, h)
        ew = _ew_forward(fwd, baseline)
        excess = fwd - ew[:, None]
        for name in groups:
            tables[name][h] = _horizon_pack(fwd, excess, masks[name], period_masks, year_masks, keep[h])
        for name in WATERFALL_ORDER:
            exclusive_tables[name][h] = sic_block(fwd, excess, exclusive_masks[name])
        mfe = mae = None
        if h in MFE_MAE_HORIZONS:
            mfe, mae = mfe_mae_from_next_open(adj_high, adj_low, adj_open, h)
            for name in groups:
                mfe_mae[name][h] = path_block(mfe, mae, period_masks["FULL"][:, None] & masks[name])
        if h in CROWD_HORIZONS:
            day_mean = np.full(n_days, np.nan, dtype=np.float64)
            day_ex = np.full(n_days, np.nan, dtype=np.float64)
            day_mae = np.full(n_days, np.nan, dtype=np.float64)
            for i in np.flatnonzero(day_ok):
                row = orig_full[i]
                r = fwd[i, row]
                e = excess[i, row]
                finite = r[np.isfinite(r)]
                if finite.size:
                    day_mean[i] = float(finite.mean())
                efin = e[np.isfinite(e)]
                if efin.size:
                    day_ex[i] = float(efin.mean())
                if mae is not None:
                    mfin = mae[i, row]
                    mfin = mfin[np.isfinite(mfin)]
                    if mfin.size:
                        day_mae[i] = float(mfin.mean())
            htab = {
                "pearson_n_vs_mean_fwd": _corr(daily_n[day_ok], day_mean[day_ok]),
                "pearson_n_vs_excess": _corr(daily_n[day_ok], day_ex[day_ok]),
                "pearson_n_vs_mae": _corr(daily_n[day_ok], day_mae[day_ok]),
                "pearson_n_vs_eligible_ew": _corr(daily_n[day_ok], ew[day_ok]),
                "quintiles": {},
                "extreme_p95": _day_group_stats(orig_full, fwd, excess, mfe, mae, extreme),
            }
            for q in range(1, 6):
                htab["quintiles"][f"Q{q}"] = _day_group_stats(
                    orig_full, fwd, excess, mfe, mae, day_ok & (q_ids == q),
                )
            crowding["horizons"][str(h)] = htab
        if mfe is not None:
            del mfe, mae
        del fwd, excess, ew
        gc.collect()
        peak = _stop_if_hot(peak)
    difference = {}
    for h in HORIZONS:
        orig_row = tables["original"][h]["FULL"]
        pract_row = tables["practical"][h]["FULL"]
        drop_row = tables["removed"][h]["FULL"]
        mfe_delta = None
        if h in MFE_MAE_HORIZONS:
            mfe_delta = _delta(
                mfe_mae["practical"][h], mfe_mae["original"][h],
                ("mfe_median", "mfe_p75", "mae_median", "adverse_p75", "adverse_p90"),
            )
        difference[h] = {
            "practical_minus_original": _delta(pract_row, orig_row, COMPARE_KEYS),
            "removed_minus_original": _delta(drop_row, orig_row, COMPARE_KEYS),
            "practical_minus_removed": _delta(pract_row, drop_row, COMPARE_KEYS),
            "mfe_mae_practical_minus_original": mfe_delta,
            "windows": {
                name: {
                    "practical_minus_original": _delta(
                        tables["practical"][h][name], tables["original"][h][name], COMPARE_KEYS,
                    ),
                    "removed": {
                        key: tables["removed"][h][name].get(key)
                        for key in ("n", "mean", "median", "excess_mean", "p_le_m10", "p_ge_10")
                    },
                }
                for name in ("Y2022_BEAR", "DRAW", "POST")
            },
        }
    pit_flags = {
        "later_delisted_retained": True,
        "later_delisted_not_predictor": "later_delisted" not in practical_src,
        "future_return_cannot_alter_prior_s9": bool(s9_prior_ok),
        "future_return_cannot_alter_prior_practical": bool(practical_prior_ok),
        "practical_is_subset": not bool(np.any(practical & ~s9)),
        "s9_count_frozen": s9_n == S9_SIGNALS_FROZEN,
        "notld_not_in_practical": True,
        "namelike_not_in_practical": "NAMELIKE" not in practical_src,
        "st_not_in_practical": "st_or_star" not in practical_src,
        "no_parameter_search": True,
        "identity_did_not_change_parameters": True,
        "d_day_fill_forbidden": True,
        "entry_is_next_open": True,
        "did_not_restore_1430": True,
        "s9_not_combined": True,
        "s9_clauses_unmutated": "feat.ret5 <= -0.12" in engine_src,
        "selection_sha_matches": sel_sha == SELECTION_SHA_FROZEN,
        "amount_is_tushare_thousands": TUSHARE_AMOUNT_THRESHOLD * 1000 == TDX_AMOUNT_YUAN,
        "crowding_not_a_filter": True,
    }
    pit_violations = int(sum(1 for ok in pit_flags.values() if ok is not True))
    peak = _stop_if_hot(peak)
    payload.update({
        "original_s9": spec["original_s9"],
        "practical_v1": spec["practical_v1"],
        "execution": spec["execution"],
        "population": populations,
        "filters": {
            "waterfall_order": list(WATERFALL_ORDER),
            "independent_dropped_n": independent,
            "exclusive_waterfall_n": exclusive_n,
            "overlap": overlap,
            "exclusive_horizon": {
                name: {str(h): exclusive_tables[name][h] for h in (SECONDARY_HORIZON, PRIMARY_HORIZON)}
                for name in WATERFALL_ORDER
            },
        },
        "tables": {
            name: {str(h): tables[name][h] for h in HORIZONS}
            for name in groups
        },
        "mfe_mae": {
            name: {str(h): mfe_mae[name][h] for h in MFE_MAE_HORIZONS}
            for name in groups
        },
        "difference": {str(h): difference[h] for h in HORIZONS},
        "crowding": crowding,
        "identity_check": ident,
        "notld": spec["notld"],
        "pit": {
            **pit_flags,
            "pit_violations": pit_violations,
            "future_close_poison_alters_prior_s9": not bool(s9_prior_ok),
            "future_close_poison_alters_prior_practical": not bool(practical_prior_ok),
        },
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
    pop = payload.get("population") or {}
    print(json.dumps({
        "s9": (pop.get("original") or {}).get("n"),
        "practical": (pop.get("practical") or {}).get("n"),
        "retention": (pop.get("practical") or {}).get("retention_rate"),
        "removed": (pop.get("removed") or {}).get("n"),
        "pit_violations": (payload.get("pit") or {}).get("pit_violations"),
        "identity": payload.get("identity_check"),
        "artifact": payload.get("artifact_path"),
    }, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()

"""SI-C V1 frozen Tongdaxin formula. Information study only. No portfolio."""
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
from app.research.arena.breakout_distinctness_information import breakout_masks
from app.research.arena.exitability_session import buy_allowed, buy_reason_codes, session_flags
from app.research.arena.exitability_spec import (
    FORBIDDEN_PREDICTORS,
    REASON_DATA_UNKNOWN,
    REASON_DELISTING,
    REASON_LIFECYCLE,
    REASON_ST,
    REASON_SUSPENSION,
    REASON_TRADABLE,
)
from app.research.arena.s1_lifecycle_accounting_replay import _stop_if_hot
from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.selection_features import (
    cross_section_rank,
    lagged_return,
    rolling_max,
    rolling_mean,
    rolling_min,
    shift,
)
from app.research.arena.selection_market import (
    SelectionMarket,
    _dummy_client,
    _fill_frame,
    load_selection_market,
)
from app.research.arena.selection_metrics import cohort_mask
from app.research.arena.selection_run import _ew_forward
from app.research.arena.selection_spec import spec_sha256 as selection_spec_sha256
from app.research.arena.si_c_v1_information_spec import (
    BASE_MAX,
    BASE_WINDOW,
    CLOSESTRONG_EPS,
    CLOSESTRONG_MIN,
    HORIZONS,
    LOWPOS_MAX,
    N_WINDOW,
    NOTCHASE_MAX,
    NOV_HORIZONS,
    REQUIRED_HEAD,
    STRONG_MIN,
    TUSHARE_AMOUNT_THRESHOLD,
    VOL_MA,
    VOL_MULT,
    WINDOWS,
    classify_si_c,
    require_valid_spec,
)
from app.research.arena.trading_market import align_members_to_symbols
from app.research.arena.trading_run import _adj
from app.research.arena.trading_spec_v2 import S9_SIGNALS_FROZEN, SELECTION_SHA_FROZEN
from app.research.arena.trend_persistence_information import (
    bucket_block,
    overlap_report,
    study_universe,
)
from app.research.arena.trend_persistence_information_spec import assign_trend_bucket
from app.research.tushare.cache import ResearchCache
from app.research.tushare.dynamic_universe import members_from_stock_basic
from app.research.tushare.fetch import TushareFetcher
from app.research.tushare.full_market_fill import FullMarketCacheFillPlan

AUDIT = "si_c_v1_information_v1"
YEARS = tuple(range(2017, 2027))
BUY_LIMIT_UP = 11
REASON_NAMES = {
    REASON_TRADABLE: "tradable",
    REASON_SUSPENSION: "suspended_or_halt",
    REASON_ST: "st_unknown",
    REASON_DELISTING: "delisted",
    REASON_LIFECYCLE: "not_listed",
    REASON_DATA_UNKNOWN: "ineligible_or_unknown_limit",
    BUY_LIMIT_UP: "limit_up",
}


def _head() -> str:
    root = Path(__file__).resolve().parents[4]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _write(payload: dict[str, Any]) -> Path:
    return ResearchCache.default().write_audit(AUDIT, payload)


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and (obj != obj or obj in {float("inf"), float("-inf")}):
        return None
    return obj


def mean_ex_top5(values: np.ndarray) -> float | None:
    arr = values[np.isfinite(values)]
    if arr.size < 20:
        return None
    k = max(1, int(np.ceil(arr.size * 0.05)))
    return float(np.sort(arr)[:-k].mean())


def two_tail_trim_mean(values: np.ndarray, frac: float = 0.05) -> float | None:
    arr = values[np.isfinite(values)]
    if arr.size < 20:
        return None
    k = max(1, int(np.ceil(arr.size * frac)))
    if 2 * k >= arr.size:
        return None
    return float(np.sort(arr)[k:-k].mean())


def drop_signal_top5(fwd: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Drop the highest 5% future returns among signals. Label only."""
    keep = mask.copy()
    rows, cols = np.where(mask & np.isfinite(fwd))
    n = int(rows.size)
    if n < 20:
        return keep
    k = max(1, int(np.ceil(n * 0.05)))
    order = np.argsort(fwd[rows, cols])
    drop = order[-k:]
    keep[rows[drop], cols[drop]] = False
    return keep


def forward_from_next_open(adj_close: np.ndarray, adj_open: np.ndarray, horizon: int) -> np.ndarray:
    """Label only. close[D+h] / open[D+1] - 1. Never used for the D-day formula."""
    out = np.full(adj_close.shape, np.nan, dtype=np.float64)
    n = adj_close.shape[0]
    if horizon <= 0 or n <= horizon:
        return out
    end = n - horizon
    with np.errstate(divide="ignore", invalid="ignore"):
        out[:end] = adj_close[horizon:] / adj_open[1 : end + 1] - 1.0
    bad_entry = ~np.isfinite(adj_open) | (adj_open <= 0)
    bad_exit = ~np.isfinite(adj_close)
    entry_bad = np.zeros_like(bad_entry)
    entry_bad[:end] = bad_entry[1 : end + 1]
    exit_bad = np.zeros_like(bad_exit)
    exit_bad[:end] = bad_exit[horizon:]
    out[entry_bad | exit_bad] = np.nan
    return out


def si_c_mask(
    adj_close: np.ndarray,
    adj_high: np.ndarray,
    adj_low: np.ndarray,
    raw_high: np.ndarray,
    raw_low: np.ndarray,
    raw_close: np.ndarray,
    volume: np.ndarray,
    amount: np.ndarray,
) -> np.ndarray:
    """Tongdaxin SI-C V1. HHV/MA include D. REF windows exclude D. PIT through D close."""
    hhv60 = rolling_max(adj_high, N_WINDOW)
    hhv20 = rolling_max(adj_high, BASE_WINDOW)
    llv20 = rolling_min(adj_low, BASE_WINDOW)
    prior_hhv20 = shift(hhv20, 1)
    vol_ma5 = rolling_mean(volume, VOL_MA)
    prev_close = shift(adj_close, 1)
    close_6 = shift(adj_close, 6)
    with np.errstate(divide="ignore", invalid="ignore"):
        lowpos = adj_close / hhv60
        base = hhv20 / llv20
        strong = adj_close / prev_close
        notchase = prev_close / close_6
        closestrong = (raw_close - raw_low) / (raw_high - raw_low + CLOSESTRONG_EPS)
        volup = volume / vol_ma5
    finite = (
        np.isfinite(lowpos)
        & np.isfinite(base)
        & np.isfinite(prior_hhv20)
        & np.isfinite(strong)
        & np.isfinite(notchase)
        & np.isfinite(closestrong)
        & np.isfinite(volup)
        & np.isfinite(amount)
        & (llv20 > 0)
        & (vol_ma5 > 0)
        & (prev_close > 0)
        & (close_6 > 0)
        & (hhv60 > 0)
    )
    return (
        finite
        & (lowpos < LOWPOS_MAX)
        & (base < BASE_MAX)
        & (adj_close > prior_hhv20)
        & (volup > VOL_MULT)
        & (strong > STRONG_MIN)
        & (closestrong > CLOSESTRONG_MIN)
        & (notchase < NOTCHASE_MAX)
        & (amount > float(TUSHARE_AMOUNT_THRESHOLD))
    )


def load_stk_limits(market: SelectionMarket) -> tuple[np.ndarray, np.ndarray, float]:
    cache = ResearchCache.default()
    fetcher = TushareFetcher(_dummy_client(), cache)
    members = align_members_to_symbols(
        members_from_stock_basic(fetcher.stock_basic()),
        market.symbols,
    )
    n_days, n_sym = market.close.shape
    days = list(market.dates)
    day_index = {day: i for i, day in enumerate(days)}
    up = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    down = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    plan = FullMarketCacheFillPlan.build(members, days, cache)
    limit_tasks: dict[str, list] = {}
    for task in plan.tasks:
        if task.api == "stk_limit":
            limit_tasks.setdefault(task.symbol, []).append(task)
    peak = float(market.peak_rss_mb)
    for j, member in enumerate(members):
        for task in limit_tasks.get(member.symbol, ()):
            frame = cache.load_raw(task.cache_id)
            _fill_frame(frame, col="up_limit", day_index=day_index, dest=up, j=j)
            _fill_frame(frame, col="down_limit", day_index=day_index, dest=down, j=j)
        if j % 400 == 0:
            gc.collect()
            peak = _stop_if_hot(peak)
            print(f"limits {j}/{n_sym} rss={peak:.1f}", flush=True)
    return up, down, peak


def _lead(values: np.ndarray) -> np.ndarray:
    out = np.zeros(values.shape, dtype=values.dtype)
    out[:-1] = values[1:]
    return out


def sic_block(fwd: np.ndarray, excess: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    out = bucket_block(fwd, excess, mask)
    ret = fwd[mask]
    out["mean_ex_top5"] = mean_ex_top5(ret)
    out["trimmed_5pct_mean"] = two_tail_trim_mean(ret)
    return out


def _desc(values: np.ndarray) -> dict[str, Any]:
    arr = values[np.isfinite(values)]
    if arr.size == 0:
        return {"n": 0, "mean": None, "median": None, "p10": None, "p90": None}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p90": float(np.percentile(arr, 90)),
    }


def _day_count_dist(per_day: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(per_day, dtype=np.int32)
    return {
        "days": int(arr.size),
        "mean": None if arr.size == 0 else float(arr.mean()),
        "median": None if arr.size == 0 else float(np.median(arr)),
        "p90": None if arr.size == 0 else float(np.percentile(arr, 90)),
        "p99": None if arr.size == 0 else float(np.percentile(arr, 99)),
        "max": None if arr.size == 0 else int(arr.max()),
        "share_zero": None if arr.size == 0 else float(np.mean(arr == 0)),
        "share_1_to_5": None if arr.size == 0 else float(np.mean((arr >= 1) & (arr <= 5))),
        "share_gt_5": None if arr.size == 0 else float(np.mean(arr > 5)),
    }


def run_study(*, max_symbols: int | None = None) -> dict[str, Any]:
    spec = require_valid_spec()
    head = _head()
    sel_sha = selection_spec_sha256()
    if max_symbols is None and head != REQUIRED_HEAD:
        raise RuntimeError(f"HEAD {head} != required {REQUIRED_HEAD}")
    if sel_sha != SELECTION_SHA_FROZEN:
        raise RuntimeError("selection arena spec SHA drifted")
    src = getsource(si_c_mask)
    if "forward_from_next_open" in src or "forward_return" in src or "later_delisted" in src:
        raise RuntimeError("SI-C formula must not read the future")
    if "later_delisted" not in FORBIDDEN_PREDICTORS:
        raise RuntimeError("later_delisted must remain forbidden")
    payload: dict[str, Any] = {
        "phase": "SI-C_V1",
        "head": head,
        "selection_arena_v1_sha256": sel_sha,
        "trading_arena_v3": False,
        "portfolio_simulation": False,
        "s9_plus_sic_combo": False,
        "cash_engine_phase_41": "NO",
        "trend_persistence_phase_42": "NO_TREND_PERSISTENCE",
        "breakout_phase_43": "NO_BREAKOUT_EDGE",
        "classification_d_s1_frozen": True,
        "status": "running",
    }
    _write(payload)
    if max_symbols is not None:
        payload["status"] = "spec_only"
        return payload
    print("load selection market; SI-C V1 frozen formula", flush=True)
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
    print("frozen SI-C V1 clauses; no parameter search", flush=True)
    sic = si_c_mask(
        adj, adj_high, adj_low,
        market.high.astype(np.float64), market.low.astype(np.float64),
        market.close.astype(np.float64), volume, amount,
    )
    poison_c = adj.copy()
    poison_h = adj_high.copy()
    poison_c[-1] *= 1.5
    poison_h[-1] *= 1.5
    poison = si_c_mask(
        poison_c, poison_h, adj_low,
        market.high.astype(np.float64), market.low.astype(np.float64),
        market.close.astype(np.float64), volume, amount,
    )
    prior_ok = np.array_equal(sic[:-1], poison[:-1])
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
    fillable = sic & next_buy & full[:, None]
    formula = sic & full[:, None]
    reason_counts = Counter()
    reason_counts["no_next_session"] = int(formula[-1].sum()) if dates_iso[-1] <= WINDOWS["FULL"][1] else 0
    unf = formula.copy()
    unf[-1] = False
    unf &= ~next_buy
    for code, n in zip(*np.unique(next_code[unf], return_counts=True), strict=True):
        reason_counts[REASON_NAMES.get(int(code), f"code_{int(code)}")] += int(n)
    del up, down, flags, buy, codes, unf
    gc.collect()
    print("S9 / C1 / B-T5 overlap descriptive only", flush=True)
    univ = study_universe(market.eligible, amount, market.symbols)
    study = univ["study"]
    c1 = breakout_masks(adj, adj_high, adj_low, study)["c1"]
    feat = prepare_features(
        adj_open=adj_open, adj_high=adj_high, adj_low=adj_low, adj_close=adj,
        volume=volume, amount=amount, circ_mv=market.circ_mv.astype(np.float64),
        eligible=market.eligible,
    )
    engine = build_engine_masks(feat)
    s9 = engine["S9"]
    if int(s9.sum()) != S9_SIGNALS_FROZEN:
        raise RuntimeError(f"S9 count {int(s9.sum())} != {S9_SIGNALS_FROZEN}")
    r60 = cross_section_rank(lagged_return(adj, 60), study)
    t5 = study & (assign_trend_bucket(r60) == 4)
    size_rank = feat.rank_circ
    amount_rank = univ["amount_rank"]
    ret20 = feat.ret20
    ret60 = feat.ret60
    day_ret = lagged_return(adj, 1)
    vol_ma5 = rolling_mean(volume, VOL_MA)
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_ratio = volume / vol_ma5
    del feat, engine, r60, univ
    gc.collect()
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
        "volume_over_ma5": _desc(vol_ratio[formula]),
        "board_share": {
            name: None if picks_i.size == 0 else board_n[name] / picks_i.size
            for name in board_names
        },
        "eligible_share": None if picks_i.size == 0 else float(np.mean(market.eligible[formula])),
        "study_universe_share": None if picks_i.size == 0 else float(np.mean(study[formula])),
        "l1_low_share": None if picks_i.size == 0 else float(
            np.mean((~np.isfinite(amount_rank) | (amount_rank < 0.20))[formula])
        ),
        "bj_share": board_n["bj"] / picks_i.size if picks_i.size else None,
    }
    period_masks = {
        name: (dates_iso >= start) & (dates_iso <= end)
        for name, (start, end) in WINDOWS.items()
    }
    year_masks = {year: years == year for year in YEARS}
    keep = {h: cohort_mask(n_days, h) for h in NOV_HORIZONS}
    baseline = market.eligible & next_buy
    tables: dict[str, Any] = {}
    class_bits: dict[str, Any] = {}
    overlaps: dict[str, Any] = {}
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
        if h == 20:
            tail_mask = drop_signal_top5(fwd, period_masks["FULL"][:, None] & fillable)
            htab["DROP_TOP5_FWD"] = sic_block(fwd, excess, tail_mask)
            nov = htab["NONOVERLAP"]
            full_row = htab["FULL"]
            tail = htab["DROP_TOP5_FWD"]
            min_draw = int(spec["evidence_rules"]["min_draw_n"])
            min_year_n = int(spec["evidence_rules"]["min_year_n"])
            class_bits["nov20_excess"] = nov["excess_mean"]
            class_bits["ov20_excess"] = full_row["excess_mean"]
            class_bits["ov20_excess_after_drop_top5"] = tail["excess_mean"]
            class_bits["ov20_median_positive"] = full_row["median"] is not None and full_row["median"] > 0
            class_bits["ov20_excess_median_positive"] = (
                full_row["excess_median"] is not None and full_row["excess_median"] > 0
            )
            class_bits["ov20_trimmed_positive"] = (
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
            overlaps = {
                "s9_name_day": overlap_report(formula, s9),
                "s9_session": overlap_report(formula.any(axis=1), s9.any(axis=1)),
                "s9_draw_name_day": overlap_report(
                    formula & period_masks["DRAW"][:, None],
                    s9 & period_masks["DRAW"][:, None],
                ),
                "b_t5_name_day": overlap_report(formula, t5),
                "c1_name_day": overlap_report(formula, c1),
                "s9_fillable_name_day": overlap_report(fillable, s9),
                "b_t5_fillable_name_day": overlap_report(fillable, t5),
                "c1_fillable_name_day": overlap_report(fillable, c1),
            }
            del tail_mask
        tables[h] = htab
        del fwd, excess, ew
        gc.collect()
        peak = _stop_if_hot(peak)
    pit_flags = {
        "later_delisted_retained": True,
        "later_delisted_not_predictor": "later_delisted" not in src,
        "future_return_cannot_alter_d_sic": not future_alters_prior,
        "no_parameter_search": True,
        "d_day_fill_forbidden": True,
        "entry_is_next_open": True,
        "s9_not_combined": True,
        "no_new_board_or_liq_filter": True,
        "selection_sha_matches": sel_sha == SELECTION_SHA_FROZEN,
        "amount_is_tushare_thousands": TUSHARE_AMOUNT_THRESHOLD == 50_000,
    }
    pit_violations = int(sum(1 for ok in pit_flags.values() if ok is not True))
    class_bits["invalid"] = pit_violations > 0
    classified = classify_si_c(spec, class_bits)
    next_q = (
        "Does SI-C V1 keep a 20d D+1-open excess after costs, slots, and limit-up fills?"
        if classified["worth_portfolio_validation"] == "YES"
        else "If SI-C V1 has no selection edge, should the next test be an event family rather than another OHLC breakout formula?"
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
        "overlaps": overlaps,
        "class_metrics": class_bits,
        "classification": classified,
        "pit": {
            **pit_flags,
            "pit_violations": pit_violations,
            "future_close_poison_alters_prior_sic": future_alters_prior,
        },
        "s9_signals": int(s9.sum()),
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

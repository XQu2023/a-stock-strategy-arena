"""Phase 4.3 compression-breakout distinctness test. Labels only. No C strategy."""
from __future__ import annotations

import gc
import json
import subprocess
from inspect import getsource
from pathlib import Path
from typing import Any

import numpy as np

from app.research.arena.breakout_distinctness_information_spec import (
    BASE_WINDOW,
    COIL_WINDOW,
    COMPRESS_RANK_MAX,
    HORIZONS,
    NOV_HORIZONS,
    REQUIRED_HEAD,
    WINDOWS,
    classify_breakout_distinctness,
    require_valid_spec,
)
from app.research.arena.exitability_spec import FORBIDDEN_PREDICTORS
from app.research.arena.s1_lifecycle_accounting_replay import _stop_if_hot
from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.selection_features import (
    cross_section_rank,
    forward_return,
    lagged_return,
    prior_high_excluding_d,
    rolling_min,
    shift,
)
from app.research.arena.selection_market import load_selection_market
from app.research.arena.selection_metrics import cohort_mask
from app.research.arena.selection_run import _ew_forward
from app.research.arena.selection_spec import spec_sha256 as selection_spec_sha256
from app.research.arena.trading_run import _adj
from app.research.arena.trading_spec_v2 import S9_SIGNALS_FROZEN, SELECTION_SHA_FROZEN
from app.research.arena.trend_persistence_information import (
    bucket_block,
    drop_daily_top5,
    overlap_report,
    study_universe,
)
from app.research.tushare.cache import ResearchCache

AUDIT = "breakout_distinctness_information_v1"
YEARS = tuple(range(2017, 2027))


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


def _minus(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return float(a - b)


def prior_low_excluding_d(adj_low: np.ndarray, window: int) -> np.ndarray:
    return shift(rolling_min(adj_low, window), 1)


def breakout_masks(
    adj_close: np.ndarray,
    adj_high: np.ndarray,
    adj_low: np.ndarray,
    study: np.ndarray,
) -> dict[str, np.ndarray]:
    """C1 = compressed coil and 20d high break. BOC = 20d break without coil."""
    base = shift(adj_close, 1)
    high20 = prior_high_excluding_d(adj_high, COIL_WINDOW)
    low20 = prior_low_excluding_d(adj_low, COIL_WINDOW)
    high60 = prior_high_excluding_d(adj_high, BASE_WINDOW)
    low60 = prior_low_excluding_d(adj_low, BASE_WINDOW)
    with np.errstate(divide="ignore", invalid="ignore"):
        range20 = (high20 - low20) / base
        range60 = (high60 - low60) / base
        coil = range20 / range60
    coil[~np.isfinite(coil) | (range60 <= 0) | (range20 < 0)] = np.nan
    coil_rank = cross_section_rank(coil, study)
    compressed = study & np.isfinite(coil_rank) & (coil_rank <= COMPRESS_RANK_MAX)
    brk20 = study & np.isfinite(high20) & np.isfinite(adj_close) & (adj_close > high20)
    brk60 = study & np.isfinite(high60) & np.isfinite(adj_close) & (adj_close > high60)
    c1 = compressed & brk20
    boc = brk20 & ~compressed
    c1b = compressed & brk60
    return {"c1": c1, "boc": boc, "c1b": c1b, "break20": brk20, "compressed": compressed}


def match_trend_names(
    treat: np.ndarray,
    pool: np.ndarray,
    ranks: tuple[np.ndarray, ...],
) -> np.ndarray:
    """Same-D 1-NN on frozen ranks, without replacement when possible."""
    out = np.zeros(treat.shape, dtype=bool)
    n_days = treat.shape[0]
    for i in range(n_days):
        t_idx = np.flatnonzero(treat[i])
        p_idx = np.flatnonzero(pool[i])
        if t_idx.size == 0 or p_idx.size == 0:
            continue
        ft = np.column_stack([rank[i, t_idx] for rank in ranks])
        fp = np.column_stack([rank[i, p_idx] for rank in ranks])
        ok_t = np.isfinite(ft).all(axis=1)
        ok_p = np.isfinite(fp).all(axis=1)
        t_idx = t_idx[ok_t]
        p_idx = p_idx[ok_p]
        ft = ft[ok_t]
        fp = fp[ok_p]
        if t_idx.size == 0 or p_idx.size == 0:
            continue
        delta = ft[:, None, :] - fp[None, :, :]
        dist = np.einsum("ijk,ijk->ij", delta, delta)
        used = np.zeros(p_idx.size, dtype=bool)
        for k in range(t_idx.size):
            row = np.where(used, np.inf, dist[k])
            j = int(np.argmin(row))
            if not np.isfinite(row[j]):
                j = int(np.argmin(dist[k]))
            out[i, p_idx[j]] = True
            used[j] = True
    return out


def run_study(*, max_symbols: int | None = None) -> dict[str, Any]:
    spec = require_valid_spec()
    head = _head()
    sel_sha = selection_spec_sha256()
    if max_symbols is None and head != REQUIRED_HEAD:
        raise RuntimeError(f"HEAD {head} != required {REQUIRED_HEAD}")
    if sel_sha != SELECTION_SHA_FROZEN:
        raise RuntimeError("selection arena spec SHA drifted")
    src = getsource(breakout_masks)
    if "forward_return" in src or "later_delisted" in src:
        raise RuntimeError("breakout masks must not read the future")
    if "later_delisted" not in FORBIDDEN_PREDICTORS:
        raise RuntimeError("later_delisted must remain forbidden")
    payload: dict[str, Any] = {
        "phase": "4.3",
        "head": head,
        "selection_arena_v1_sha256": sel_sha,
        "trading_arena_v3": False,
        "portfolio_simulation": False,
        "s9_plus_c_combo": False,
        "cash_engine_phase_41": "NO",
        "trend_persistence_phase_42": "NO_TREND_PERSISTENCE",
        "classification_d_s1_frozen": True,
        "status": "running",
    }
    _write(payload)
    if max_symbols is not None:
        payload["status"] = "spec_only"
        return payload
    print("load selection market; same Phase 4.2 liquid NON_BJ universe", flush=True)
    market = load_selection_market()
    peak = _stop_if_hot(market.peak_rss_mb)
    adj = _adj(market.close, market.adj)
    adj_high = _adj(market.high, market.adj)
    adj_low = _adj(market.low, market.adj)
    dates_iso = np.array([d.isoformat() for d in market.dates], dtype=object)
    years = np.array([int(x[:4]) for x in dates_iso], dtype=np.int32)
    n_days = dates_iso.size
    univ = study_universe(market.eligible, market.amount.astype(np.float64), market.symbols)
    study = univ["study"]
    print("frozen C1: coil20/range60 bottom 20% AND close > prior high20", flush=True)
    masks = breakout_masks(adj, adj_high, adj_low, study)
    poison_close = adj.copy()
    poison_high = adj_high.copy()
    poison_close[-1] *= 1.5
    poison_high[-1] *= 1.5
    poison = breakout_masks(poison_close, poison_high, adj_low, study)
    prior_ok = np.array_equal(masks["c1"][:-1], poison["c1"][:-1])
    future_alters_prior = not bool(prior_ok)
    del poison_close, poison_high, poison
    print("match on ret20/60/120, size, amount ranks; pool = study without 20d break", flush=True)
    r20 = cross_section_rank(lagged_return(adj, 20), study)
    r60 = cross_section_rank(lagged_return(adj, 60), study)
    r120 = cross_section_rank(lagged_return(adj, 120), study)
    rsize = cross_section_rank(market.circ_mv.astype(np.float64), market.eligible)
    matched = match_trend_names(
        masks["c1"],
        study & ~masks["break20"],
        (r20, r60, r120, rsize, univ["amount_rank"]),
    )
    del r20, r60, r120, rsize
    gc.collect()
    groups = {"C1": masks["c1"], "BOC": masks["boc"], "MATCHED": matched, "C1B": masks["c1b"]}
    print("S9 overlap descriptive only", flush=True)
    feat = prepare_features(
        adj_open=_adj(market.open, market.adj),
        adj_high=adj_high,
        adj_low=adj_low,
        adj_close=adj,
        volume=market.volume.astype(np.float64),
        amount=market.amount.astype(np.float64),
        circ_mv=market.circ_mv.astype(np.float64),
        eligible=market.eligible,
    )
    engine = build_engine_masks(feat)
    s9 = engine["S9"]
    if int(s9.sum()) != S9_SIGNALS_FROZEN:
        raise RuntimeError(f"S9 count {int(s9.sum())} != {S9_SIGNALS_FROZEN}")
    del feat, engine
    gc.collect()
    period_masks = {
        name: (dates_iso >= start) & (dates_iso <= end)
        for name, (start, end) in WINDOWS.items()
    }
    year_masks = {year: years == year for year in YEARS}
    keep = {h: cohort_mask(n_days, h) for h in NOV_HORIZONS}
    tables: dict[str, Any] = {}
    class_bits: dict[str, Any] = {}
    s9_overlap: dict[str, Any] = {}
    for h in HORIZONS:
        print(f"forward {h}d", flush=True)
        fwd = forward_return(adj, h)
        ew = _ew_forward(fwd, market.eligible)
        excess = fwd - ew[:, None]
        htab: dict[str, Any] = {}
        periods = {**period_masks, **{f"Y{y}": year_masks[y] for y in YEARS}}
        for period, pmask in periods.items():
            htab[period] = {}
            for name, gmask in groups.items():
                htab[period][name] = bucket_block(fwd, excess, pmask[:, None] & gmask)
            htab[period]["c1_minus_matched_excess"] = _minus(
                htab[period]["C1"]["excess_mean"], htab[period]["MATCHED"]["excess_mean"]
            )
            htab[period]["c1_minus_boc_excess"] = _minus(
                htab[period]["C1"]["excess_mean"], htab[period]["BOC"]["excess_mean"]
            )
        if h in NOV_HORIZONS:
            htab["NONOVERLAP"] = {}
            for name, gmask in groups.items():
                htab["NONOVERLAP"][name] = bucket_block(fwd, excess, keep[h][:, None] & gmask)
            htab["NONOVERLAP"]["c1_minus_matched_excess"] = _minus(
                htab["NONOVERLAP"]["C1"]["excess_mean"],
                htab["NONOVERLAP"]["MATCHED"]["excess_mean"],
            )
            htab["NONOVERLAP"]["c1_minus_boc_excess"] = _minus(
                htab["NONOVERLAP"]["C1"]["excess_mean"],
                htab["NONOVERLAP"]["BOC"]["excess_mean"],
            )
        if h == 20:
            keep_tail = drop_daily_top5(fwd, study)
            tail = {}
            for name, gmask in groups.items():
                tail[name] = bucket_block(fwd, excess, period_masks["FULL"][:, None] & gmask & keep_tail)
            tail["c1_minus_matched_excess"] = _minus(
                tail["C1"]["excess_mean"], tail["MATCHED"]["excess_mean"]
            )
            htab["DROP_TOP5_FWD"] = tail
            nov = htab["NONOVERLAP"]
            full = htab["FULL"]
            class_bits["nov20_c1_minus_matched_excess"] = nov["c1_minus_matched_excess"]
            class_bits["nov20_c1_minus_boc_excess"] = nov["c1_minus_boc_excess"]
            class_bits["nov20_c1_excess"] = nov["C1"]["excess_mean"]
            class_bits["ov20_c1_minus_matched_excess_after_drop_top5"] = tail["c1_minus_matched_excess"]
            class_bits["ov20_c1_median_beats_matched"] = (
                full["C1"]["median"] is not None
                and full["MATCHED"]["median"] is not None
                and full["C1"]["median"] > full["MATCHED"]["median"]
            )
            class_bits["ov20_c1_trimmed_beats_matched"] = (
                full["C1"]["trimmed_top5_mean"] is not None
                and full["MATCHED"]["trimmed_top5_mean"] is not None
                and full["C1"]["trimmed_top5_mean"] > full["MATCHED"]["trimmed_top5_mean"]
            )
            class_bits["nov_n_ok"] = (
                int(nov["C1"]["n_sessions"]) >= int(spec["evidence_rules"]["min_nov_n"])
                and int(nov["MATCHED"]["n_sessions"]) >= int(spec["evidence_rules"]["min_nov_n"])
            )
            min_draw = int(spec["evidence_rules"]["min_draw_n"])
            class_bits["draw_c1_beats_matched"] = (
                int(htab["DRAW"]["C1"]["n"]) >= min_draw
                and int(htab["DRAW"]["MATCHED"]["n"]) >= min_draw
                and htab["DRAW"]["c1_minus_matched_excess"] is not None
                and htab["DRAW"]["c1_minus_matched_excess"] > 0
            )
            class_bits["y2022_c1_beats_matched"] = (
                int(htab["Y2022_BEAR"]["C1"]["n"]) >= min_draw
                and int(htab["Y2022_BEAR"]["MATCHED"]["n"]) >= min_draw
                and htab["Y2022_BEAR"]["c1_minus_matched_excess"] is not None
                and htab["Y2022_BEAR"]["c1_minus_matched_excess"] > 0
            )
            min_year_n = int(spec["evidence_rules"]["min_year_n"])
            beats = 0
            avail = 0
            for year in YEARS:
                row = htab[f"Y{year}"]
                if int(row["C1"]["n"]) >= min_year_n and int(row["MATCHED"]["n"]) >= min_year_n:
                    avail += 1
                    gap = row["c1_minus_matched_excess"]
                    if gap is not None and gap > 0:
                        beats += 1
            class_bits["year_c1_beats_matched_share"] = None if avail == 0 else beats / avail
            class_bits["year_avail"] = avail
            c1 = masks["c1"]
            s9_overlap = {
                "name_day": overlap_report(c1, s9),
                "session": overlap_report(c1.any(axis=1), s9.any(axis=1)),
                "draw_name_day": overlap_report(
                    c1 & period_masks["DRAW"][:, None], s9 & period_masks["DRAW"][:, None]
                ),
            }
            del keep_tail
        tables[h] = htab
        del fwd, excess, ew
        gc.collect()
        peak = _stop_if_hot(peak)
    pit_flags = {
        "same_universe_as_phase_42": True,
        "bj_excluded": True,
        "later_delisted_retained": True,
        "later_delisted_not_predictor": "later_delisted" not in src,
        "liquidity_cut_frozen_l1_low": True,
        "future_return_cannot_alter_d_c1": not future_alters_prior,
        "no_window_search": COIL_WINDOW == 20 and BASE_WINDOW == 60,
        "s9_not_combined": True,
        "selection_sha_matches": sel_sha == SELECTION_SHA_FROZEN,
    }
    pit_violations = int(sum(1 for ok in pit_flags.values() if ok is not True))
    class_bits["invalid"] = pit_violations > 0
    classified = classify_breakout_distinctness(spec, class_bits)
    next_q = (
        "Does the frozen compression-break still beat matched trend after residualizing "
        "the 20d label on same-day eligible EW?"
        if classified["worth_independent_validation"] == "YES"
        else "If C collapses into failed B, should the next independent test be an event family rather than another OHLC break window?"
    )
    peak = _stop_if_hot(peak)
    later = market.later_delisted
    later_share = float(np.mean(later[np.flatnonzero(market.eligible.any(axis=0))])) if later.size else None
    payload.update({
        "primary_definition": spec["primary"],
        "corroboration_definition": spec["corroboration"],
        "population": {
            "n_days": n_days,
            "study_name_days": int(study.sum()),
            "c1_n": int(masks["c1"].sum()),
            "boc_n": int(masks["boc"].sum()),
            "matched_n": int(matched.sum()),
            "c1b_n": int(masks["c1b"].sum()),
            "later_delisted_symbol_share_among_ever_eligible": later_share,
        },
        "tables": tables,
        "s9_overlap": s9_overlap,
        "class_metrics": class_bits,
        "classification": classified,
        "pit": {
            **pit_flags,
            "pit_violations": pit_violations,
            "future_close_poison_alters_prior_c1": future_alters_prior,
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
        "worth_independent_validation": (payload.get("classification") or {}).get(
            "worth_independent_validation"
        ),
        "c1_n": (payload.get("population") or {}).get("c1_n"),
        "peak_rss_mb": payload.get("peak_rss_mb"),
        "artifact": payload.get("artifact_path"),
    }, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()

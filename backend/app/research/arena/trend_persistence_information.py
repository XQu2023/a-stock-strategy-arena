"""Phase 4.2 liquid NON_BJ trend-persistence information test. Labels only."""
from __future__ import annotations

import gc
import json
import subprocess
from inspect import getsource
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from app.price_limits import board_kind
from app.research.arena.exitability_spec import FORBIDDEN_PREDICTORS
from app.research.arena.market_regime_information import ew_close_series
from app.research.arena.s1_lifecycle_accounting_replay import _stop_if_hot
from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.selection_features import (
    _average_ranks,
    cross_section_rank,
    forward_return,
    lagged_return,
    regime_of_ew,
)
from app.research.arena.selection_market import load_selection_market
from app.research.arena.selection_metrics import cohort_mask, horizon_stats
from app.research.arena.selection_run import _ew_forward
from app.research.arena.selection_spec import spec_sha256 as selection_spec_sha256
from app.research.arena.trading_run import _adj
from app.research.arena.trading_spec_v2 import S9_SIGNALS_FROZEN, SELECTION_SHA_FROZEN
from app.research.arena.trend_persistence_information_spec import (
    BUCKET_CODES,
    BUCKET_IDS,
    HORIZONS,
    LIQ_KEEP_MIN,
    LOOKBACKS,
    NOV_HORIZONS,
    PRIMARY_LOOKBACK,
    REQUIRED_HEAD,
    WINDOWS,
    assign_trend_bucket,
    classify_trend_persistence,
    require_valid_spec,
)
from app.research.tushare.cache import ResearchCache

AUDIT = "trend_persistence_information_v1"
YEARS = tuple(range(2017, 2027))
REGIME_NAMES = ("BEAR", "NEUTRAL", "BULL")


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


def trimmed_top5_mean(values: np.ndarray) -> float | None:
    arr = values[np.isfinite(values)]
    if arr.size < 20:
        return None
    k = max(1, int(np.ceil(arr.size * 0.05)))
    return float(np.sort(arr)[:-k].mean())


def tail_mass(values: np.ndarray) -> tuple[float | None, float | None]:
    arr = values[np.isfinite(values)]
    if arr.size < 20:
        return None, None
    k = max(1, int(np.ceil(arr.size * 0.05)))
    ordered = np.sort(arr)
    total = float(arr.sum())
    if total == 0.0:
        return None, None
    return float(ordered[-k:].sum() / total), float(ordered[:k].sum() / total)


def study_universe(eligible: np.ndarray, amount: np.ndarray, symbols: tuple[str, ...]) -> dict[str, np.ndarray]:
    """PIT eligible, drop BJ, drop frozen L1_low amount rank. No threshold search."""
    bj = np.array([board_kind(sym) == "bj" for sym in symbols], dtype=bool)
    amount_rank = cross_section_rank(amount, eligible)
    low_liq = np.isfinite(amount_rank) & (amount_rank < LIQ_KEEP_MIN)
    study = eligible & (~bj[None, :]) & np.isfinite(amount_rank) & (~low_liq)
    return {
        "bj": bj,
        "amount_rank": amount_rank,
        "low_liq": low_liq,
        "study": study,
    }


def bucket_block(
    fwd: np.ndarray,
    excess: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    ret = fwd[mask]
    ex = excess[mask]
    out = horizon_stats(ret, ex)
    out["trimmed_top5_mean"] = trimmed_top5_mean(ret)
    top_m, bot_m = tail_mass(ret)
    out["top5_return_mass"] = top_m
    out["bottom5_return_mass"] = bot_m
    out["n_sessions"] = int(mask.any(axis=1).sum())
    if mask.any():
        out["unique_symbols"] = int(np.unique(np.flatnonzero(mask.any(axis=0))).size)
    else:
        out["unique_symbols"] = 0
    return out


def order_pairs(means: dict[str, float | None]) -> int:
    seq = [means.get(name) for name in BUCKET_IDS]
    n = 0
    for a, b in pairwise(seq):
        if a is None or b is None:
            continue
        if float(a) >= float(b):
            n += 1
    return n


def drop_daily_top5(fwd: np.ndarray, study: np.ndarray) -> np.ndarray:
    """Per-day drop top 5% future returns inside the study universe. Label only."""
    keep = np.zeros(fwd.shape, dtype=bool)
    n_days = fwd.shape[0]
    for i in range(n_days):
        ok = study[i] & np.isfinite(fwd[i])
        n_ok = int(ok.sum())
        if n_ok < 20:
            keep[i] = ok
            continue
        ranks = np.full(fwd.shape[1], np.nan, dtype=np.float64)
        ranks[ok] = _average_ranks(fwd[i, ok]) / n_ok
        keep[i] = ok & (ranks < 0.95)
    return keep


def overlap_report(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    both = a & b
    a_n = int(a.sum())
    b_n = int(b.sum())
    both_n = int(both.sum())
    return {
        "a_n": a_n,
        "b_n": b_n,
        "both_n": both_n,
        "a_in_b": None if a_n == 0 else both_n / a_n,
        "b_in_a": None if b_n == 0 else both_n / b_n,
        "jaccard": None if (a_n + b_n - both_n) == 0 else both_n / (a_n + b_n - both_n),
    }


def run_study(*, max_symbols: int | None = None) -> dict[str, Any]:
    spec = require_valid_spec()
    head = _head()
    sel_sha = selection_spec_sha256()
    if max_symbols is None and head != REQUIRED_HEAD:
        raise RuntimeError(f"HEAD {head} != required {REQUIRED_HEAD}")
    if sel_sha != SELECTION_SHA_FROZEN:
        raise RuntimeError("selection arena spec SHA drifted")
    src_rank = getsource(assign_trend_bucket)
    src_univ = getsource(study_universe)
    if "forward_return" in src_rank or "later_delisted" in src_univ:
        raise RuntimeError("trend buckets must not read the future or later-delist")
    if "later_delisted" not in FORBIDDEN_PREDICTORS:
        raise RuntimeError("later_delisted must remain a forbidden predictor")
    payload: dict[str, Any] = {
        "phase": "4.2",
        "head": head,
        "selection_arena_v1_sha256": sel_sha,
        "trading_arena_v3": False,
        "portfolio_simulation": False,
        "s9_plus_b_combo": False,
        "cash_engine_phase_41": "NO",
        "classification_d_s1_frozen": True,
        "status": "running",
    }
    _write(payload)
    if max_symbols is not None:
        payload["status"] = "spec_only"
        return payload
    print("load selection market; liquid NON_BJ trend labels only", flush=True)
    market = load_selection_market()
    peak = _stop_if_hot(market.peak_rss_mb)
    adj = _adj(market.close, market.adj)
    dates_iso = np.array([d.isoformat() for d in market.dates], dtype=object)
    years = np.array([int(x[:4]) for x in dates_iso], dtype=np.int32)
    n_days = dates_iso.size
    print("frozen study universe: PIT eligible, drop BJ, drop L1_low amount rank", flush=True)
    univ = study_universe(market.eligible, market.amount.astype(np.float64), market.symbols)
    study = univ["study"]
    bj_share = float(univ["bj"].mean())
    later = market.later_delisted
    later_share = float(np.mean(later[np.flatnonzero(market.eligible.any(axis=0))])) if later.size else None
    poison_adj = adj.copy()
    poison_adj[-1] *= 1.5
    poison_rank = cross_section_rank(lagged_return(poison_adj, 20), study)
    base_rank = cross_section_rank(lagged_return(adj, 20), study)
    prior_ok = np.all(
        (~np.isfinite(base_rank[:-1]) & ~np.isfinite(poison_rank[:-1]))
        | (base_rank[:-1] == poison_rank[:-1])
    )
    future_alters_prior = not bool(prior_ok)
    del poison_adj, poison_rank, base_rank
    gc.collect()
    print("S9 mask for descriptive overlap only; S9 not gated", flush=True)
    feat = prepare_features(
        adj_open=_adj(market.open, market.adj),
        adj_high=_adj(market.high, market.adj),
        adj_low=_adj(market.low, market.adj),
        adj_close=adj,
        volume=market.volume.astype(np.float64),
        amount=market.amount.astype(np.float64),
        circ_mv=market.circ_mv.astype(np.float64),
        eligible=market.eligible,
    )
    masks = build_engine_masks(feat)
    s9 = masks["S9"]
    if int(s9.sum()) != S9_SIGNALS_FROZEN:
        raise RuntimeError(f"S9 count {int(s9.sum())} != {S9_SIGNALS_FROZEN}")
    del feat, masks
    gc.collect()
    print("frozen EW regime for descriptive market-state overlap", flush=True)
    regimes = regime_of_ew(ew_close_series(adj, market.eligible), 120)
    period_masks = {
        name: (dates_iso >= start) & (dates_iso <= end)
        for name, (start, end) in WINDOWS.items()
    }
    year_masks = {year: years == year for year in YEARS}
    keep = {h: cohort_mask(n_days, h) for h in NOV_HORIZONS}
    tables: dict[str, Any] = {}
    class_bits: dict[str, Any] = {}
    s9_overlap: dict[str, Any] = {}
    for lookback in LOOKBACKS:
        print(f"lookback ret{lookback}", flush=True)
        lag = lagged_return(adj, lookback)
        rank = cross_section_rank(lag, study)
        buckets = assign_trend_bucket(rank)
        del lag, rank
        gc.collect()
        tables[lookback] = {}
        for h in HORIZONS:
            print(f"  forward {h}d", flush=True)
            fwd = forward_return(adj, h)
            ew = _ew_forward(fwd, market.eligible)
            excess = fwd - ew[:, None]
            htab: dict[str, Any] = {}
            for period, pmask in {**period_masks, **{f"Y{y}": year_masks[y] for y in YEARS}}.items():
                htab[period] = {}
                for name in BUCKET_IDS:
                    code = BUCKET_CODES[name]
                    mask = pmask[:, None] & (buckets == code)
                    htab[period][name] = bucket_block(fwd, excess, mask)
                means = {name: htab[period][name]["mean"] for name in BUCKET_IDS}
                htab[period]["order_pairs"] = order_pairs(means)
                htab[period]["t5_minus_b20"] = _minus(means.get("T5"), means.get("B20"))
            if h in NOV_HORIZONS:
                nov_keep = keep[h]
                htab["NONOVERLAP"] = {}
                for name in BUCKET_IDS:
                    mask = nov_keep[:, None] & (buckets == BUCKET_CODES[name])
                    htab["NONOVERLAP"][name] = bucket_block(fwd, excess, mask)
                nov_means = {name: htab["NONOVERLAP"][name]["mean"] for name in BUCKET_IDS}
                htab["NONOVERLAP"]["order_pairs"] = order_pairs(nov_means)
                htab["NONOVERLAP"]["t5_minus_b20"] = _minus(nov_means.get("T5"), nov_means.get("B20"))
            if lookback == PRIMARY_LOOKBACK and h == 20:
                keep_tail = drop_daily_top5(fwd, study)
                tail_tab = {}
                for name in BUCKET_IDS:
                    mask = period_masks["FULL"][:, None] & (buckets == BUCKET_CODES[name]) & keep_tail
                    tail_tab[name] = bucket_block(fwd, excess, mask)
                tail_tab["t5_minus_b20"] = _minus(tail_tab["T5"]["mean"], tail_tab["B20"]["mean"])
                htab["DROP_TOP5_FWD"] = tail_tab
                class_bits["nov20_t5_minus_b20"] = htab["NONOVERLAP"]["t5_minus_b20"]
                class_bits["nov20_t5_excess"] = htab["NONOVERLAP"]["T5"]["excess_mean"]
                class_bits["ov20_order_pairs"] = htab["FULL"]["order_pairs"]
                class_bits["ov20_t5_median_beats_b20"] = (
                    htab["FULL"]["T5"]["median"] is not None
                    and htab["FULL"]["B20"]["median"] is not None
                    and htab["FULL"]["T5"]["median"] > htab["FULL"]["B20"]["median"]
                )
                class_bits["ov20_t5_minus_b20_after_drop_top5"] = tail_tab["t5_minus_b20"]
                class_bits["nov_n_ok"] = (
                    int(htab["NONOVERLAP"]["T5"]["n_sessions"]) >= int(spec["evidence_rules"]["min_nov_n"])
                    and int(htab["NONOVERLAP"]["B20"]["n_sessions"]) >= int(spec["evidence_rules"]["min_nov_n"])
                )
                min_draw = int(spec["evidence_rules"]["min_draw_n"])
                class_bits["draw_t5_beats_b20"] = (
                    int(htab["DRAW"]["T5"]["n"]) >= min_draw
                    and int(htab["DRAW"]["B20"]["n"]) >= min_draw
                    and htab["DRAW"]["T5"]["mean"] is not None
                    and htab["DRAW"]["B20"]["mean"] is not None
                    and htab["DRAW"]["T5"]["mean"] > htab["DRAW"]["B20"]["mean"]
                )
                class_bits["y2022_t5_beats_b20"] = (
                    int(htab["Y2022_BEAR"]["T5"]["n"]) >= min_draw
                    and int(htab["Y2022_BEAR"]["B20"]["n"]) >= min_draw
                    and htab["Y2022_BEAR"]["T5"]["mean"] is not None
                    and htab["Y2022_BEAR"]["B20"]["mean"] is not None
                    and htab["Y2022_BEAR"]["T5"]["mean"] > htab["Y2022_BEAR"]["B20"]["mean"]
                )
                min_year_n = int(spec["evidence_rules"]["min_year_n"])
                beats = 0
                avail = 0
                for year in YEARS:
                    row = htab[f"Y{year}"]
                    if int(row["T5"]["n"]) >= min_year_n and int(row["B20"]["n"]) >= min_year_n:
                        avail += 1
                        t5m, b20m = row["T5"]["mean"], row["B20"]["mean"]
                        if t5m is not None and b20m is not None and t5m > b20m:
                            beats += 1
                class_bits["year_t5_beats_b20_share"] = None if avail == 0 else beats / avail
                class_bits["year_avail"] = avail
                t5 = buckets == 4
                s9_overlap = {
                    "name_day": overlap_report(t5, s9),
                    "session": overlap_report(t5.any(axis=1), s9.any(axis=1)),
                    "t5_by_regime": {},
                    "s9_by_regime": {},
                    "t5_20d_le_m10": None,
                    "s9_20d_le_m10": None,
                    "loss_session_jaccard": None,
                }
                t5_loss = t5.any(axis=1) & np.isfinite(ew) & (ew <= -0.10)
                s9_loss = s9.any(axis=1) & np.isfinite(ew) & (ew <= -0.10)
                s9_overlap["loss_session_jaccard"] = overlap_report(t5_loss, s9_loss)["jaccard"]
                t5_ret = fwd[t5]
                s9_ret = fwd[s9]
                s9_overlap["t5_20d_le_m10"] = (
                    None if not np.isfinite(t5_ret).any() else float(np.mean(t5_ret[np.isfinite(t5_ret)] <= -0.10))
                )
                s9_overlap["s9_20d_le_m10"] = (
                    None if not np.isfinite(s9_ret).any() else float(np.mean(s9_ret[np.isfinite(s9_ret)] <= -0.10))
                )
                for code, name in enumerate(REGIME_NAMES):
                    rm = regimes == code
                    s9_overlap["t5_by_regime"][name] = int((t5 & rm[:, None]).sum())
                    s9_overlap["s9_by_regime"][name] = int((s9 & rm[:, None]).sum())
                del keep_tail, t5, t5_ret, s9_ret, t5_loss, s9_loss
            if lookback == 20 and h == 20:
                class_bits["ret20_ov20_t5_beats_b20"] = (
                    htab["FULL"]["T5"]["mean"] is not None
                    and htab["FULL"]["B20"]["mean"] is not None
                    and htab["FULL"]["T5"]["mean"] > htab["FULL"]["B20"]["mean"]
                )
            if lookback == 120 and h == 20:
                class_bits["ret120_ov20_t5_beats_b20"] = (
                    htab["FULL"]["T5"]["mean"] is not None
                    and htab["FULL"]["B20"]["mean"] is not None
                    and htab["FULL"]["T5"]["mean"] > htab["FULL"]["B20"]["mean"]
                )
            tables[lookback][h] = htab
            del fwd, excess, ew
            gc.collect()
            peak = _stop_if_hot(peak)
        del buckets
        gc.collect()
    pit_flags = {
        "regime_not_used_as_filter": True,
        "bj_excluded": True,
        "later_delisted_retained": True,
        "later_delisted_not_predictor": "later_delisted" not in src_univ,
        "liquidity_cut_frozen_l1_low": LIQ_KEEP_MIN == 0.20,
        "future_return_cannot_alter_d_rank": not future_alters_prior,
        "no_lookback_search": tuple(LOOKBACKS) == (20, 60, 120),
        "s9_not_gated": True,
        "selection_sha_matches": sel_sha == SELECTION_SHA_FROZEN,
    }
    pit_violations = int(sum(1 for ok in pit_flags.values() if ok is not True))
    class_bits["invalid"] = pit_violations > 0
    classified = classify_trend_persistence(spec, class_bits)
    next_q = (
        "Does liquid NON_BJ trend persistence survive a 20d non-overlap test "
        "after residualizing the 20d label on the same-day eligible EW return?"
        if classified["worth_independent_validation"] == "YES"
        else "If trend persistence is weak on liquid NON_BJ, should the next independent test "
        "be a breakout/event family rather than another lookback on the same ranking?"
    )
    peak = _stop_if_hot(peak)
    payload.update({
        "universe": spec["universe"],
        "lookbacks": list(LOOKBACKS),
        "primary_lookback": PRIMARY_LOOKBACK,
        "population": {
            "n_days": n_days,
            "n_symbols": len(market.symbols),
            "bj_symbol_share": bj_share,
            "study_name_days": int(study.sum()),
            "eligible_name_days": int(market.eligible.sum()),
            "low_liq_name_days": int(univ["low_liq"].sum()),
            "later_delisted_symbol_share_among_ever_eligible": later_share,
        },
        "tables": tables,
        "s9_overlap": s9_overlap,
        "class_metrics": class_bits,
        "classification": classified,
        "pit": {**pit_flags, "pit_violations": pit_violations, "future_close_poison_alters_prior_rank": future_alters_prior},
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
        "s9": payload.get("s9_signals"),
        "peak_rss_mb": payload.get("peak_rss_mb"),
        "artifact": payload.get("artifact_path"),
    }, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()

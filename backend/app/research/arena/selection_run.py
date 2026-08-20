"""Selection Arena V1 discovery run. Cache-only. Does not simulate a portfolio."""
from __future__ import annotations

import gc
import json
from datetime import date
from typing import Any

import numpy as np

from app.research.arena.selection_engines import attach_s0, build_engine_masks, prepare_features
from app.research.arena.selection_features import (
    excursion,
    forward_return,
    regime_of_ew,
)
from app.research.arena.selection_market import SelectionMarket, load_selection_market
from app.research.arena.selection_metrics import (
    overlap_matrix,
    right_tail_scores,
    robustness_row,
    summarize_engine,
)
from app.research.arena.selection_spec import (
    ALL_IDS,
    ENGINE_IDS,
    HORIZONS,
    SPEC_PATH,
    require_valid_spec,
    spec_sha256,
)
from app.research.tushare.cache import ResearchCache
from app.research.tushare.full_market_fill import process_rss_mb

AUDIT_MAIN = "selection_arena_v1"
AUDIT_YEARS = "selection_arena_v1_years"
AUDIT_REGIMES = "selection_arena_v1_regimes"
AUDIT_OVERLAP = "selection_arena_v1_overlap"
AUDIT_RED = "selection_arena_v1_red_team"
NAMES = {
    "S0": "RANDOM_CONTROL",
    "S1": "SMALL_CAP",
    "S2": "EXTREME_RELATIVE_STRENGTH",
    "S3": "SMALL_CAP_X_STRENGTH",
    "S4": "SECOND_IMPULSE",
    "S5": "SMALL_CAP_X_SECOND_IMPULSE",
    "S6": "EXTREME_RS_X_SECOND_IMPULSE",
    "S7": "BREAKOUT",
    "S8": "VOLUME_PRICE_BREAKOUT",
    "S9": "PANIC_REVERSAL",
}
FAMILIES = {
    "S1": "small_cap", "S3": "small_cap",
    "S2": "momentum",
    "S4": "second_impulse", "S5": "second_impulse", "S6": "second_impulse",
    "S7": "breakout", "S8": "breakout",
    "S9": "contrarian",
}
SIZE_ENGINES = {"S2", "S4", "S6", "S7", "S8", "S9"}
CUTOFFS = (date(2018, 6, 29), date(2020, 6, 30), date(2022, 6, 30))


def _ew_forward(ret: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    out = np.full(ret.shape[0], np.nan, dtype=np.float64)
    for i in range(ret.shape[0]):
        row = ret[i, eligible[i]]
        finite = row[np.isfinite(row)]
        if finite.size:
            out[i] = float(np.mean(finite))
    return out


def _circ_quintiles(circ: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    from app.research.arena.selection_features import cross_section_rank
    rank = cross_section_rank(circ, eligible)
    q = np.zeros(circ.shape, dtype=np.int8)
    q[np.isfinite(rank)] = np.clip(np.ceil(rank[np.isfinite(rank)] * 5).astype(np.int8), 1, 5)
    q[~eligible] = 0
    return q


def _adj_px(raw: np.ndarray, adj: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(raw) & np.isfinite(adj), raw.astype(np.float64) * adj.astype(np.float64), np.nan)


def look_ahead_red_team(market: SelectionMarket, masks: dict[str, np.ndarray]) -> dict[str, Any]:
    """Poison future daily/adj/daily_basic. Pre-cutoff selections must not move."""
    dates = market.dates
    tested = 0
    mismatches = 0
    poison_visible = False
    details = []
    for cutoff in CUTOFFS:
        if cutoff not in dates:
            continue
        print(f"red-team cutoff {cutoff.isoformat()} rss={process_rss_mb():.1f}", flush=True)
        cidx = dates.index(cutoff)
        circ_p = market.circ_mv.copy()
        close_p = market.close.copy()
        adj_p = market.adj.copy()
        circ_p[cidx + 1 :] *= 2.0
        close_p[cidx + 1 :] *= 1.10
        adj_p[cidx + 1 :] *= 1.50
        adj_close = _adj_px(close_p, adj_p)
        adj_open = _adj_px(market.open, adj_p)
        adj_high = _adj_px(market.high, adj_p)
        adj_low = _adj_px(market.low, adj_p)
        feat = prepare_features(
            adj_open=adj_open, adj_high=adj_high, adj_low=adj_low, adj_close=adj_close,
            volume=market.volume.astype(np.float64), amount=market.amount.astype(np.float64),
            circ_mv=circ_p.astype(np.float64), eligible=market.eligible,
        )
        poisoned = attach_s0(build_engine_masks(feat), feat, market.symbols, dates)
        tested += 1
        pre_mismatch = 0
        post_changed = False
        for sid in ENGINE_IDS:
            before = masks[sid]
            after = poisoned[sid]
            pre_mismatch += int(np.not_equal(before[: cidx + 1], after[: cidx + 1]).sum())
            if cidx + 1 < before.shape[0] and np.not_equal(before[cidx + 1 :], after[cidx + 1 :]).any():
                post_changed = True
        mismatches += pre_mismatch
        poison_visible = poison_visible or post_changed
        details.append({
            "cutoff": cutoff.isoformat(),
            "pre_cutoff_mismatches": pre_mismatch,
            "post_cutoff_changed": post_changed,
        })
        del feat, poisoned, circ_p, close_p, adj_p
        gc.collect()
    return {
        "tested": tested,
        "selection_mismatches": mismatches,
        "poison_visible": poison_visible,
        "details": details,
    }


def run_selection_arena(*, max_symbols: int | None = None) -> dict[str, Any]:
    spec = require_valid_spec()
    sha = spec_sha256()
    market = load_selection_market(max_symbols=max_symbols)
    peak = market.peak_rss_mb
    adj_close = _adj_px(market.close, market.adj)
    adj_open = _adj_px(market.open, market.adj)
    adj_high = _adj_px(market.high, market.adj)
    adj_low = _adj_px(market.low, market.adj)
    print("features", flush=True)
    feat = prepare_features(
        adj_open=adj_open, adj_high=adj_high, adj_low=adj_low, adj_close=adj_close,
        volume=market.volume.astype(np.float64), amount=market.amount.astype(np.float64),
        circ_mv=market.circ_mv.astype(np.float64), eligible=market.eligible,
    )
    peak = max(peak, process_rss_mb())
    print(f"masks rss={peak:.1f}", flush=True)
    masks = attach_s0(build_engine_masks(feat), feat, market.symbols, market.dates)
    rets = {h: forward_return(adj_close, h) for h in HORIZONS}
    ew = {h: _ew_forward(rets[h], market.eligible) for h in HORIZONS}
    excess = {h: rets[h] - ew[h][:, None] for h in HORIZONS}
    mfe = excursion(adj_high, adj_close, 20, np.nanmax)
    mae = excursion(adj_low, adj_close, 20, np.nanmin)
    ew_close = np.array([
        float(np.nanmean(adj_close[i, market.eligible[i]])) if market.eligible[i].any() else np.nan
        for i in range(len(market.dates))
    ], dtype=np.float64)
    regimes = regime_of_ew(ew_close, 120)
    quint = _circ_quintiles(feat.circ_mv, market.eligible)
    peak = max(peak, process_rss_mb())

    summaries = {}
    for sid in ALL_IDS:
        summaries[sid] = summarize_engine(
            sid=sid,
            mask=masks[sid],
            dates=market.dates,
            symbols=market.symbols,
            later_delisted=market.later_delisted,
            regimes=regimes,
            circ_mv=feat.circ_mv,
            eligible=market.eligible,
            rets=rets,
            excess=excess,
            mfe=mfe,
            mae=mae,
            quintile=quint if sid in SIZE_ENGINES else None,
        )
        summaries[sid]["name"] = NAMES[sid]
        summaries[sid]["family"] = FAMILIES.get(sid, "control")
        summaries[sid]["competes"] = sid != "S0"

    rts = right_tail_scores(summaries)
    for sid in ALL_IDS:
        summaries[sid]["right_tail_score"] = rts[sid]
        summaries[sid]["robustness"] = robustness_row(
            summaries[sid]["h20"],
            summaries[sid]["years"],
            summaries[sid]["regimes"],
            summaries[sid]["signals"],
            summaries[sid]["cohort"]["h20"],
        )
    overlap = overlap_matrix(masks)
    del feat, rets, excess, mfe, mae, quint, adj_close, adj_open, adj_high, adj_low
    gc.collect()
    peak = max(peak, process_rss_mb())
    red = look_ahead_red_team(market, masks)
    peak = max(peak, process_rss_mb())

    later_enter = {
        sid: summaries[sid]["later_delisted_signals"] > 0 for sid in ENGINE_IDS
    }
    survivorship_filter = not any(later_enter.values())

    rt_board = sorted(ENGINE_IDS, key=lambda sid: summaries[sid]["right_tail_score"], reverse=True)
    rob_board = sorted(ENGINE_IDS, key=lambda sid: summaries[sid]["robustness"]["rank_key"], reverse=True)
    ex_board = sorted(
        ENGINE_IDS,
        key=lambda sid: summaries[sid]["h20"]["excess_mean"] if summaries[sid]["h20"]["excess_mean"] is not None else -999,
        reverse=True,
    )

    def best_family(name: str) -> str:
        members = [sid for sid, fam in FAMILIES.items() if fam == name]
        return max(members, key=lambda sid: summaries[sid]["right_tail_score"])

    payload = {
        "kind": AUDIT_MAIN,
        "spec_path": str(SPEC_PATH),
        "spec_sha256": sha,
        "universe_sha": market.universe_sha,
        "universe_symbols": len(market.symbols),
        "research_window": spec["research_window"],
        "token_used": False,
        "cache_only": True,
        "portfolio_simulated": False,
        "parameters_changed_after_results": False,
        "peak_rss_mb": round(peak, 1),
        "memory_leak": market.leak,
        "pit_violations": red["selection_mismatches"],
        "survivorship_filtering_detected": survivorship_filter,
        "later_delisted_enter_any_engine": later_enter,
        "red_team": red,
        "engines": summaries,
        "overlap": overlap,
        "leaderboards": {
            "right_tail": rt_board,
            "robustness": rob_board,
            "excess_20d": ex_board,
        },
        "best_family": {
            "small_cap": best_family("small_cap"),
            "momentum": best_family("momentum"),
            "second_impulse": best_family("second_impulse"),
            "breakout": best_family("breakout"),
            "contrarian": best_family("contrarian"),
        },
        "gate_changed": False,
        "execution_changed": False,
        "research_boundary_changed": False,
    }
    cache = ResearchCache.default()
    cache.write_audit(AUDIT_MAIN, payload)
    cache.write_audit(AUDIT_YEARS, {sid: summaries[sid]["years"] for sid in ALL_IDS})
    cache.write_audit(AUDIT_REGIMES, {sid: summaries[sid]["regimes"] for sid in ALL_IDS})
    cache.write_audit(AUDIT_OVERLAP, overlap)
    cache.write_audit(AUDIT_RED, red)
    return payload


def main() -> int:
    payload = run_selection_arena()
    red = payload["red_team"]
    print(json.dumps({
        "spec_sha256": payload["spec_sha256"],
        "universe_symbols": payload["universe_symbols"],
        "peak_rss_mb": payload["peak_rss_mb"],
        "pit_violations": payload["pit_violations"],
        "selection_mismatches": red["selection_mismatches"],
        "poison_visible": red["poison_visible"],
        "leaderboards": payload["leaderboards"],
    }, indent=2))
    if red["selection_mismatches"] != 0:
        return 1
    if not red["poison_visible"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

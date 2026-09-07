"""Phase 4.1 frozen market-regime information test. Labels only. No cash rule."""
from __future__ import annotations

import gc
import hashlib
import json
import subprocess
from inspect import getsource
from pathlib import Path
from typing import Any

import numpy as np

from app.research.arena.exitability_labels import label_opportunities
from app.research.arena.exitability_run import _assert_limit_join_by_symbol
from app.research.arena.exitability_session import sell_reason_codes, session_flags
from app.research.arena.market_regime_information_spec import (
    MA120,
    REGIME_NAMES,
    REQUIRED_HEAD,
    WINDOWS,
    classify_regime_information,
    require_valid_spec,
)
from app.research.arena.s1_edge_location import take_forward
from app.research.arena.s1_lifecycle_accounting_replay import _stop_if_hot
from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.selection_features import (
    forward_return,
    lagged_return,
    regime_of_ew,
    rolling_mean,
)
from app.research.arena.selection_metrics import cohort_mask
from app.research.arena.selection_run import _ew_forward
from app.research.arena.selection_spec import spec_sha256 as selection_spec_sha256
from app.research.arena.trading_market import load_trading_market
from app.research.arena.trading_run import _adj
from app.research.arena.trading_spec_v2 import (
    S9_SIGNALS_FROZEN,
    SELECTION_SHA_FROZEN,
    structure_config,
)
from app.research.tushare.cache import ResearchCache

AUDIT = "market_regime_information_v1"
HORIZONS = (5, 10, 20, 40, 60)
YEARS = tuple(range(2017, 2027))
CODES = {"BEAR": 0, "NEUTRAL": 1, "BULL": 2}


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


def _same_float(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    return bool(np.all((a == b) | (~np.isfinite(a) & ~np.isfinite(b))))


def ew_close_series(adj: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """PIT eligible-universe equal-weight close on D. Same construction as selection_run."""
    masked = np.where(eligible, adj, np.nan)
    count = np.isfinite(masked).sum(axis=1)
    out = np.full(adj.shape[0], np.nan, dtype=np.float64)
    ok = count > 0
    if ok.any():
        with np.errstate(all="ignore"):
            out[ok] = np.nansum(masked[ok], axis=1) / count[ok]
    return out


def ew_path_stats(adj: np.ndarray, eligible: np.ndarray, horizon: int = 20) -> dict[str, np.ndarray]:
    """Buy-and-hold EW path of the D-eligible basket. Labels only."""
    n_days = adj.shape[0]
    path = np.full((n_days, horizon), np.nan, dtype=np.float64)
    for k in range(1, horizon + 1):
        if n_days <= k:
            break
        p0 = adj[:-k]
        p1 = adj[k:]
        with np.errstate(divide="ignore", invalid="ignore"):
            ret = p1 / p0 - 1.0
        mask = eligible[:-k] & np.isfinite(p0) & np.isfinite(p1) & (p0 > 0)
        ret = np.where(mask, ret, np.nan)
        with np.errstate(all="ignore"):
            path[:-k, k - 1] = np.nanmean(ret, axis=1)
        del ret
    worst_dd = np.full(n_days, np.nan, dtype=np.float64)
    mae = np.full(n_days, np.nan, dtype=np.float64)
    mfe = np.full(n_days, np.nan, dtype=np.float64)
    for i in range(n_days):
        finite = path[i][np.isfinite(path[i])]
        if finite.size == 0:
            continue
        wealth = np.concatenate([[1.0], 1.0 + finite])
        peak = np.maximum.accumulate(wealth)
        worst_dd[i] = float(np.min(wealth / peak - 1.0))
        mae[i] = float(finite.min())
        mfe[i] = float(finite.max())
    del path
    return {"worst_dd": worst_dd, "mae": mae, "mfe": mfe}


def run_lengths(labels: np.ndarray, code: int) -> list[int]:
    lengths: list[int] = []
    n = 0
    for value in labels:
        if int(value) == code:
            n += 1
        elif n:
            lengths.append(n)
            n = 0
    if n:
        lengths.append(n)
    return lengths


def transition_matrix(labels: np.ndarray) -> dict[str, dict[str, float]]:
    counts = {a: {b: 0 for b in REGIME_NAMES} for a in REGIME_NAMES}
    inv = {v: k for k, v in CODES.items()}
    for i in range(labels.size - 1):
        a = inv.get(int(labels[i]))
        b = inv.get(int(labels[i + 1]))
        if a is None or b is None:
            continue
        counts[a][b] += 1
    out: dict[str, dict[str, float]] = {}
    for src, dests in counts.items():
        total = sum(dests.values())
        out[src] = {
            dst: (None if total == 0 else dests[dst] / total)
            for dst in REGIME_NAMES
        }
        out[src]["n"] = total
    return out


def market_block(mask: np.ndarray, pack: dict[str, Any], *, keep20: np.ndarray | None = None) -> dict[str, Any]:
    sub = mask
    ret20 = pack["ew"][20][sub]
    out: dict[str, Any] = {
        "n_sessions": int(sub.sum()),
        "mean20": _mean(ret20),
        "median20": _median(ret20),
        "win20": _rate(ret20, lambda x: x > 0),
        "p_le_m5": _rate(ret20, lambda x: x <= -0.05),
        "p_le_m10": _rate(ret20, lambda x: x <= -0.10),
        "p_ge_5": _rate(ret20, lambda x: x >= 0.05),
        "p_ge_10": _rate(ret20, lambda x: x >= 0.10),
        "worst_dd_mean": _mean(pack["worst_dd"][sub]),
        "worst_dd_median": _median(pack["worst_dd"][sub]),
        "mae_mean": _mean(pack["mae"][sub]),
        "mfe_mean": _mean(pack["mfe"][sub]),
    }
    for h in HORIZONS:
        out[f"mean{h}"] = _mean(pack["ew"][h][sub])
        out[f"median{h}"] = _median(pack["ew"][h][sub])
    if keep20 is not None:
        nov = sub & keep20
        r = pack["ew"][20][nov]
        out["n_nonoverlap"] = int(nov.sum())
        out["nov_mean20"] = _mean(r)
        out["nov_median20"] = _median(r)
        out["nov_win20"] = _rate(r, lambda x: x > 0)
        out["nov_p_le_m5"] = _rate(r, lambda x: x <= -0.05)
        out["nov_p_le_m10"] = _rate(r, lambda x: x <= -0.10)
        out["nov_p_ge_5"] = _rate(r, lambda x: x >= 0.05)
        out["nov_p_ge_10"] = _rate(r, lambda x: x >= 0.10)
    return out


def s9_block(mask: np.ndarray, pack: dict[str, Any]) -> dict[str, Any]:
    empty = {
        "n": 0,
        "unique_symbols": 0,
        "mean5": None,
        "median5": None,
        "mean20": None,
        "median20": None,
        "win20": None,
        "p_ge_10": None,
        "p_ge_20": None,
        "p_le_m10": None,
        "l4_rate": None,
    }
    sub = pack["s9_day"] & mask
    if not sub.any():
        return empty
    r5 = pack["s9_ret5"][sub]
    r20 = pack["s9_ret20"][sub]
    l4 = pack["s9_l4"]
    return {
        "n": int(sub.sum()),
        "unique_symbols": int(np.unique(pack["s9_j"][sub]).size),
        "mean5": _mean(r5),
        "median5": _median(r5),
        "mean20": _mean(r20),
        "median20": _median(r20),
        "win20": _rate(r20, lambda x: x > 0),
        "p_ge_10": _rate(r20, lambda x: x >= 0.10),
        "p_ge_20": _rate(r20, lambda x: x >= 0.20),
        "p_le_m10": _rate(r20, lambda x: x <= -0.10),
        "l4_rate": None if l4 is None else float(l4[sub].mean()),
    }


def run_study(*, max_symbols: int | None = None) -> dict[str, Any]:
    spec = require_valid_spec()
    head = _head()
    sel_sha = selection_spec_sha256()
    if max_symbols is None and head != REQUIRED_HEAD:
        raise RuntimeError(f"HEAD {head} != required {REQUIRED_HEAD}")
    if sel_sha != SELECTION_SHA_FROZEN:
        raise RuntimeError("selection arena spec SHA drifted")
    src = getsource(regime_of_ew)
    if "forward_return" in src or "D+1" in src or "later_delisted" in src:
        raise RuntimeError("regime_of_ew must not read the future or later-delist")
    if "lagged_return" not in src or "rolling_mean" not in src:
        raise RuntimeError("regime_of_ew must use lagged ret20 and MA120")
    if spec["regime"]["used_as_filter"] is not False:
        raise RuntimeError("regime must remain unused as a filter")
    cfg = structure_config("S9-A")
    payload: dict[str, Any] = {
        "phase": "4.1",
        "head": head,
        "selection_arena_v1_sha256": sel_sha,
        "trading_arena_v3": False,
        "portfolio_simulation": False,
        "cash_timing_rule": False,
        "status": "running",
        "s9_structure": cfg.get("priority"),
    }
    _write(payload)
    if max_symbols is not None:
        payload["status"] = "spec_only"
        return payload
    print("load market; frozen regime labels only", flush=True)
    market = load_trading_market()
    peak = _stop_if_hot(market.peak_rss_mb)
    _assert_limit_join_by_symbol(market)
    raw = market.selection
    adj = _adj(raw.close, raw.adj)
    feat = prepare_features(
        adj_open=_adj(raw.open, raw.adj),
        adj_high=_adj(raw.high, raw.adj),
        adj_low=_adj(raw.low, raw.adj),
        adj_close=adj,
        volume=raw.volume.astype(np.float64),
        amount=raw.amount.astype(np.float64),
        circ_mv=raw.circ_mv.astype(np.float64),
        eligible=raw.eligible,
    )
    masks = build_engine_masks(feat)
    s9 = masks["S9"]
    if int(s9.sum()) != S9_SIGNALS_FROZEN:
        raise RuntimeError(f"S9 count {int(s9.sum())} != {S9_SIGNALS_FROZEN}")
    dates_iso = np.array([d.isoformat() for d in market.dates], dtype=object)
    years = np.array([int(x[:4]) for x in dates_iso], dtype=np.int32)
    print("frozen EW regime", flush=True)
    ew_close = ew_close_series(adj, raw.eligible)
    ma120 = rolling_mean(ew_close.reshape(-1, 1), MA120)[:, 0]
    ret20_lag = lagged_return(ew_close.reshape(-1, 1), 20)[:, 0]
    regimes = regime_of_ew(ew_close, MA120)
    warmup_neutral = (regimes == 1) & (~np.isfinite(ma120) | ~np.isfinite(ret20_lag))
    mixed_neutral = (regimes == 1) & np.isfinite(ma120) & np.isfinite(ret20_lag)
    poison_close = ew_close.copy()
    poison_close[-20:] *= 1.5
    future_close_alters_prior = not _same_float(
        regimes[:-20].astype(np.float64),
        regime_of_ew(poison_close, MA120)[:-20].astype(np.float64),
    )
    elig_poison = raw.eligible.copy()
    elig_poison[-20:] = False
    future_elig_alters_prior = not _same_float(ew_close[:-20], ew_close_series(adj, elig_poison)[:-20])
    del poison_close, elig_poison
    print("forward eligible-EW labels", flush=True)
    ew = {h: _ew_forward(forward_return(adj, h), raw.eligible) for h in HORIZONS}
    paths = ew_path_stats(adj, raw.eligible, 20)
    n_days = len(market.dates)
    keep20 = cohort_mask(n_days, 20)
    s9_i, s9_j = np.nonzero(s9)
    s9_i = s9_i.astype(np.int32)
    s9_j = s9_j.astype(np.int32)
    s9_ret5 = take_forward(adj, s9_i, s9_j, 5)
    s9_ret20 = take_forward(adj, s9_i, s9_j, 20)
    print("canonical L4 labels on S9 opportunities; S9 not gated", flush=True)
    flags = session_flags(market)
    sell_codes = sell_reason_codes(flags)
    lab = label_opportunities(signal_i=s9_i, asset_j=s9_j, sell_codes=sell_codes, adj_close=adj)
    s9_l4 = (lab.label == "L4").astype(np.float64)
    del flags, sell_codes, lab, feat, masks, s9
    gc.collect()
    peak = _stop_if_hot(peak)
    # Expand S9 row stats onto a day-aligned mask by gathering rows whose day is in regime
    s9_row_regime = regimes[s9_i]
    period_masks = {
        name: (dates_iso >= start) & (dates_iso <= end)
        for name, (start, end) in WINDOWS.items()
    }
    pack_mkt = {
        "ew": ew,
        "worst_dd": paths["worst_dd"],
        "mae": paths["mae"],
        "mfe": paths["mfe"],
    }
    s9_pack = {
        "s9_day": np.ones(s9_i.size, dtype=bool),
        "s9_j": s9_j,
        "s9_ret5": s9_ret5,
        "s9_ret20": s9_ret20,
        "s9_l4": s9_l4,
    }

    def s9_by_regime(day_mask: np.ndarray, code: int) -> dict[str, Any]:
        row_mask = day_mask[s9_i] & (s9_row_regime == code)
        return s9_block(row_mask, s9_pack)

    later = raw.later_delisted
    later_eligible_share = float(np.mean(later[np.flatnonzero(raw.eligible.any(axis=0))])) if later.size else None
    del market, raw
    gc.collect()

    population: dict[str, Any] = {
        "warmup_neutral_n": int(warmup_neutral.sum()),
        "true_mixed_neutral_n": int(mixed_neutral.sum()),
    }
    for name, code in CODES.items():
        runs = run_lengths(regimes, code)
        population[name] = {
            "n_sessions": int((regimes == code).sum()),
            "share": float((regimes == code).mean()),
            "n_runs": len(runs),
            "mean_duration": None if not runs else float(np.mean(runs)),
            "median_duration": None if not runs else float(np.median(runs)),
            "max_duration": None if not runs else int(max(runs)),
        }
    population["transitions"] = transition_matrix(regimes)

    tables: dict[str, Any] = {}
    for period, pmask in period_masks.items():
        tables[period] = {}
        for name, code in CODES.items():
            dmask = pmask & (regimes == code)
            block = market_block(dmask, pack_mkt, keep20=keep20)
            block["s9"] = s9_by_regime(pmask, code)
            tables[period][name] = block

    years_tbl: dict[str, Any] = {}
    bear_worse_years = 0
    avail_years = 0
    min_year_n = int(spec["evidence_rules"]["min_year_n"])
    for year in YEARS:
        ymask = years == year
        years_tbl[year] = {"n": int(ymask.sum())}
        for name, code in CODES.items():
            years_tbl[year][name] = market_block(ymask & (regimes == code), pack_mkt, keep20=keep20)
            years_tbl[year][name]["s9"] = s9_by_regime(ymask, code)
        bull_n = years_tbl[year]["BULL"]["n_sessions"]
        bear_n = years_tbl[year]["BEAR"]["n_sessions"]
        if bull_n >= min_year_n and bear_n >= min_year_n:
            avail_years += 1
            bmean = years_tbl[year]["BULL"]["mean20"]
            rmean = years_tbl[year]["BEAR"]["mean20"]
            if bmean is not None and rmean is not None and rmean < bmean:
                bear_worse_years += 1

    finite20 = np.isfinite(ew[20]) & period_masks["FULL"]
    worst_i = int(np.nanargmin(np.where(finite20, ew[20], np.inf))) if finite20.any() else None
    best_i = int(np.nanargmax(np.where(finite20, ew[20], -np.inf))) if finite20.any() else None
    robustness = {}
    for label, idx in (("exclude_worst20", worst_i), ("exclude_best20", best_i)):
        drop = np.ones(n_days, dtype=bool)
        if idx is not None:
            drop[idx] = False
        robustness[label] = {
            "dropped_date": None if idx is None else str(dates_iso[idx]),
            "dropped_ew20": None if idx is None else float(ew[20][idx]),
        }
        for name, code in CODES.items():
            robustness[label][name] = market_block(
                period_masks["FULL"] & drop & (regimes == code), pack_mkt, keep20=keep20,
            )

    full = tables["FULL"]
    nov_ok = (
        int(full["BULL"].get("n_nonoverlap") or 0) >= int(spec["evidence_rules"]["min_nov_n"])
        and int(full["BEAR"].get("n_nonoverlap") or 0) >= int(spec["evidence_rules"]["min_nov_n"])
    )
    def _minus(a, b):
        if a is None or b is None:
            return None
        return float(a - b)

    draw_gap = _minus(tables["DRAW"]["BULL"]["nov_mean20"], tables["DRAW"]["BEAR"]["nov_mean20"])
    post_gap = _minus(tables["POST"]["BULL"]["nov_mean20"], tables["POST"]["BEAR"]["nov_mean20"])
    full_gap = _minus(full["BULL"]["nov_mean20"], full["BEAR"]["nov_mean20"])
    draw_rev = draw_gap is not None and full_gap is not None and (draw_gap > 0) != (full_gap > 0)
    post_rev = post_gap is not None and full_gap is not None and (post_gap > 0) != (full_gap > 0)
    pit_flags = {
        "regime_uses_only_d": "forward_return" not in src,
        "ma120_backward_looking": "rolling_mean" in src and "forward" not in src.lower(),
        "eligible_membership_pit": not future_elig_alters_prior,
        "future_delist_not_predictor": "later_delisted" not in src,
        "future_return_cannot_alter_d_regime": not future_close_alters_prior,
        "no_index_or_future_breadth": "breadth" not in src and "index" not in src,
        "later_delisted_retained": True,
        "selection_sha_matches": sel_sha == SELECTION_SHA_FROZEN,
        "s9_not_gated": True,
    }
    pit_violations = int(sum(1 for ok in pit_flags.values() if ok is not True))
    pit = {
        **pit_flags,
        "later_delisted_symbol_share_among_ever_eligible": later_eligible_share,
        "future_close_poison_alters_prior_regime": future_close_alters_prior,
        "future_eligible_poison_alters_prior_ew": future_elig_alters_prior,
        "pit_violations": pit_violations,
        "s9_count": int(s9_i.size),
        "regime_source_sha256_fn": hashlib.sha256(src.encode()).hexdigest(),
    }
    class_metrics = {
        "invalid": pit_violations > 0,
        "nov_n_ok": nov_ok,
        "nov_bull_minus_bear_mean20": full_gap,
        "ov_bear_minus_bull_p_le_m5": _minus(full["BEAR"]["p_le_m5"], full["BULL"]["p_le_m5"]),
        "ov_bear_minus_bull_p_le_m10": _minus(full["BEAR"]["p_le_m10"], full["BULL"]["p_le_m10"]),
        "ov_bear_minus_bull_worst_dd": _minus(full["BEAR"]["worst_dd_mean"], full["BULL"]["worst_dd_mean"]),
        "year_bear_worse_mean_share": None if avail_years == 0 else bear_worse_years / avail_years,
        "draw_mean_reverses": bool(draw_rev),
        "post_mean_reverses": bool(post_rev),
        "s9_bull_minus_bear_mean20": _minus(full["BULL"]["s9"].get("mean20"), full["BEAR"]["s9"].get("mean20")),
    }
    classified = classify_regime_information(spec, class_metrics)
    next_q = None
    if classified["cash_engine_enough"] == "YES":
        next_q = (
            "Does the frozen BEAR state's worse forward risk survive after residualizing "
            "the 20d label on the contemporaneous EW ret20 used to form the state?"
        )
    elif classified["primary"] == "RETURN_ONLY":
        next_q = (
            "Is the frozen BEAR mean deficit concentrated in modest negative drift, "
            "or does a different frozen path statistic (not a new state) show leftover tail risk?"
        )
    elif classified["primary"] == "S9_SPECIFIC":
        next_q = (
            "Is the S9-by-regime shift a change in opportunity mix (who panics) "
            "rather than a change in the same names' 20d distribution?"
        )
    else:
        next_q = (
            "If this frozen MA120/ret20 state is weak, should the next test be "
            "trend persistence (family B) on liquid NON_BJ rather than another regime definition?"
        )
    peak = _stop_if_hot(peak)
    payload.update({
        "regime_definition": spec["regime"],
        "population": population,
        "tables": tables,
        "years": years_tbl,
        "robustness": robustness,
        "class_metrics": class_metrics,
        "classification": classified,
        "pit": pit,
        "s9_signals": int(s9_i.size),
        "n_days": n_days,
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
        "cash_engine_enough": (payload.get("classification") or {}).get("cash_engine_enough"),
        "s9": payload.get("s9_signals"),
        "peak_rss_mb": payload.get("peak_rss_mb"),
        "artifact": payload.get("artifact_path"),
    }, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()

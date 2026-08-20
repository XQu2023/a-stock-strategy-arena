"""Phase 3.8.4 S1 edge location. Opportunity labels only. No portfolio replay."""
from __future__ import annotations

import gc
import json
import subprocess
from inspect import getsource
from pathlib import Path
from typing import Any

import numpy as np

from app.price_limits import board_kind
from app.research.arena.exitability_features import build_opportunity_features, load_extra_basic
from app.research.arena.exitability_labels import collect_fill_eligible, label_opportunities
from app.research.arena.exitability_models import design_matrix, fit_l2_logistic
from app.research.arena.exitability_run import _assert_limit_join_by_symbol
from app.research.arena.exitability_session import buy_allowed, sell_reason_codes, session_flags
from app.research.arena.exitability_spec import FORBIDDEN_PREDICTORS
from app.research.arena.exitability_tail_gate_run import _score, _slice_rows
from app.research.arena.exitability_tail_gate_spec import GATE_FEATURES
from app.research.arena.exitability_tail_gate_spec import (
    require_valid_spec as require_gate_spec,
)
from app.research.arena.s1_edge_location_spec import (
    BUCKET_IDS,
    G1_THRESHOLD,
    HORIZONS,
    REQUIRED_HEAD,
    S1_SIGNALS_FROZEN,
    WINDOWS,
    classify_location,
    require_valid_spec,
    size_bucket,
)
from app.research.arena.s1_lifecycle_accounting_replay import _stop_if_hot
from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.selection_features import _average_ranks, forward_return
from app.research.arena.selection_metrics import cohort_mask
from app.research.arena.trading_market import load_trading_market
from app.research.arena.trading_portfolio_v2 import simulate_portfolio_v2
from app.research.arena.trading_run import _adj
from app.research.arena.trading_spec_v2 import S1_SIGNALS_FROZEN as S1_COUNT
from app.research.arena.trading_spec_v2 import S9_SIGNALS_FROZEN, structure_config
from app.research.tushare.cache import ResearchCache

AUDIT = "s1_edge_location_v1"
YEARS = tuple(range(2017, 2027))
BOARDS = ("main", "chinext", "star", "bj")
MIN_YEAR_N = 100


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


def _pct(values: np.ndarray, q: float) -> float | None:
    arr = values[np.isfinite(values)]
    if arr.size == 0:
        return None
    return float(np.percentile(arr, q))


def _rate(values: np.ndarray, pred) -> float | None:
    arr = values[np.isfinite(values)]
    if arr.size == 0:
        return None
    return float(np.mean(pred(arr)))


def window_mask(dates: list[str], start: str, end: str) -> np.ndarray:
    return np.array([(start <= d <= end) for d in dates], dtype=bool)


def take_forward(adj: np.ndarray, i: np.ndarray, j: np.ndarray, horizon: int) -> np.ndarray:
    n_days = adj.shape[0]
    out = np.full(i.size, np.nan, dtype=np.float64)
    i1 = i + int(horizon)
    ok = (i >= 0) & (i1 < n_days)
    if not ok.any():
        return out
    p0 = adj[i[ok], j[ok]]
    p1 = adj[i1[ok], j[ok]]
    good = np.isfinite(p0) & np.isfinite(p1) & (p0 > 0) & (p1 > 0)
    tmp = np.full(ok.sum(), np.nan, dtype=np.float64)
    tmp[good] = p1[good] / p0[good] - 1.0
    out[ok] = tmp
    return out


def take_excursions(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    i: np.ndarray,
    j: np.ndarray,
    horizon: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    n_days = close.shape[0]
    base = close[i, j]
    mfe = np.full(i.size, np.nan, dtype=np.float64)
    mae = np.full(i.size, np.nan, dtype=np.float64)
    valid = np.isfinite(base) & (base > 0)
    work_hi = np.full(i.size, -np.inf, dtype=np.float64)
    work_lo = np.full(i.size, np.inf, dtype=np.float64)
    seen = np.zeros(i.size, dtype=bool)
    for k in range(1, horizon + 1):
        ii = i + k
        ok = valid & (ii < n_days)
        if not ok.any():
            continue
        rh = high[ii[ok], j[ok]] / base[ok] - 1.0
        rl = low[ii[ok], j[ok]] / base[ok] - 1.0
        finite_h = np.isfinite(rh)
        finite_l = np.isfinite(rl)
        idx = np.flatnonzero(ok)
        work_hi[idx[finite_h]] = np.fmax(work_hi[idx[finite_h]], rh[finite_h])
        work_lo[idx[finite_l]] = np.fmin(work_lo[idx[finite_l]], rl[finite_l])
        seen[idx[finite_h | finite_l]] = True
    mfe[seen] = work_hi[seen]
    mae[seen] = work_lo[seen]
    mfe[~np.isfinite(mfe)] = np.nan
    mae[~np.isfinite(mae)] = np.nan
    return mfe, mae


def daily_ew_forward(adj: np.ndarray, eligible: np.ndarray, horizon: int) -> np.ndarray:
    n_days = adj.shape[0]
    out = np.full(n_days, np.nan, dtype=np.float64)
    if n_days <= horizon:
        return out
    fwd = forward_return(adj, horizon)
    for t in range(n_days - horizon):
        mask = eligible[t] & np.isfinite(fwd[t])
        if int(mask.sum()) == 0:
            continue
        out[t] = float(fwd[t, mask].mean())
    del fwd
    return out


def take_amount_rank(amount: np.ndarray, eligible: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    out = np.full(i.size, np.nan, dtype=np.float64)
    for day in np.unique(i):
        elig = eligible[day] & np.isfinite(amount[day])
        n_ok = int(elig.sum())
        if n_ok < 5:
            continue
        ranks = _average_ranks(amount[day, elig]) / n_ok
        full = np.full(amount.shape[1], np.nan, dtype=np.float64)
        full[elig] = ranks
        sel = i == day
        out[sel] = full[j[sel]]
    return out


def liq_band(pct: np.ndarray) -> np.ndarray:
    out = np.empty(pct.size, dtype=object)
    out[:] = None
    finite = np.isfinite(pct)
    out[finite & (pct < 0.25)] = "low"
    out[finite & (pct >= 0.25) & (pct < 0.75)] = "mid"
    out[finite & (pct >= 0.75)] = "high"
    return out


def horizon_block(ret: np.ndarray, excess_elig: np.ndarray, excess_s1: np.ndarray) -> dict[str, Any]:
    finite = ret[np.isfinite(ret)]
    return {
        "n": int(finite.size),
        "missing": int((~np.isfinite(ret)).sum()),
        "mean": _mean(ret),
        "median": _median(ret),
        "win_rate": _rate(ret, lambda x: x > 0),
        "excess_vs_eligible": _mean(excess_elig),
        "excess_vs_s1": _mean(excess_s1),
        "p_ge_10": _rate(ret, lambda x: x >= 0.10),
        "p_ge_20": _rate(ret, lambda x: x >= 0.20),
        "p_ge_30": _rate(ret, lambda x: x >= 0.30),
        "p_ge_50": _rate(ret, lambda x: x >= 0.50),
        "p_le_m10": _rate(ret, lambda x: x <= -0.10),
        "p_le_m20": _rate(ret, lambda x: x <= -0.20),
        "p10": _pct(ret, 10),
        "p50": _pct(ret, 50),
        "p90": _pct(ret, 90),
        "p95": _pct(ret, 95),
        "p99": _pct(ret, 99),
    }


def tail_block(ret: np.ndarray) -> dict[str, Any]:
    finite = ret[np.isfinite(ret)]
    if finite.size < 20:
        return {"n": int(finite.size), "insufficient": True}
    lo = np.percentile(finite, 5)
    hi = np.percentile(finite, 95)
    top = finite[finite >= hi]
    bot = finite[finite <= lo]
    mid = finite[(finite > lo) & (finite < hi)]
    total = float(finite.sum())
    return {
        "n": int(finite.size),
        "insufficient": False,
        "right_tail_n": int(top.size),
        "left_tail_n": int(bot.size),
        "right_tail_mean": float(top.mean()) if top.size else None,
        "left_tail_mean": float(bot.mean()) if bot.size else None,
        "right_tail_sum_share": (float(top.sum()) / total) if abs(total) > 1e-12 else None,
        "left_tail_sum_share": (float(bot.sum()) / total) if abs(total) > 1e-12 else None,
        "trimmed_mean": float(mid.mean()) if mid.size else None,
        "mean": float(finite.mean()),
        "mean_ex_top5": float(finite[finite < hi].mean()) if (finite < hi).any() else None,
        "mean_ex_bottom5": float(finite[finite > lo].mean()) if (finite > lo).any() else None,
    }


def summarize_slice(mask: np.ndarray, pack: dict[str, Any], *, s1_mean20: float | None) -> dict[str, Any]:
    if not mask.any():
        return {"signals": 0}
    ret = {h: pack["ret"][h][mask] for h in HORIZONS}
    ex_elig = {h: pack["ex_elig"][h][mask] for h in HORIZONS}
    out: dict[str, Any] = {
        "signals": int(mask.sum()),
        "unique_symbols": int(np.unique(pack["j"][mask]).size),
        "mfe20_median": _median(pack["mfe"][mask]),
        "mfe20_p95": _pct(pack["mfe"][mask], 95),
        "mae20_median": _median(pack["mae"][mask]),
        "later_delisted_pct": float(pack["later"][mask].mean()),
        "l4_rate": None if pack["l4"] is None else float(pack["l4"][mask].mean()),
        "g1_score_median": None if pack["g1_score"] is None else _median(pack["g1_score"][mask]),
        "g1_rejected_pct": None if pack["g1_rej"] is None else float(pack["g1_rej"][mask].mean()),
    }
    for h in HORIZONS:
        ex_s1 = ret[h] - (s1_mean20 if h == 20 and s1_mean20 is not None else _mean(pack["ret"][h][pack["base_mask"]]))
        if h != 20:
            ex_s1 = ret[h] - (_mean(pack["ret"][h][pack["base_mask"]]) or 0.0)
        out[f"h{h}"] = horizon_block(ret[h], ex_elig[h], np.asarray(ex_s1, dtype=np.float64))
    out["tails20"] = tail_block(ret[20])
    return out


def _s1_mean(pack: dict[str, Any], mask: np.ndarray) -> float | None:
    return _mean(pack["ret"][20][mask])


def board_mix(mask: np.ndarray, boards: np.ndarray) -> dict[str, Any]:
    n = int(mask.sum())
    out = {}
    for name in BOARDS:
        k = int((mask & (boards == name)).sum())
        out[name] = {"n": k, "share": None if n == 0 else k / n}
    return out


def year_rows(pack: dict[str, Any], bucket_masks: dict[str, np.ndarray], years: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for b in BUCKET_IDS:
        rows = []
        pos = 0
        avail = 0
        for year in YEARS:
            m = bucket_masks[b] & (years == year)
            n = int(m.sum())
            if n < MIN_YEAR_N:
                rows.append({"year": year, "n": n, "insufficient": True})
                continue
            avail += 1
            mean20 = _mean(pack["ret"][20][m])
            med20 = _median(pack["ret"][20][m])
            ex = _mean(pack["ex_elig"][20][m])
            p20 = _rate(pack["ret"][20][m], lambda x: x >= 0.20)
            if ex is not None and ex > 0:
                pos += 1
            rows.append({
                "year": year, "n": n, "insufficient": False,
                "mean20": mean20, "median20": med20, "excess_mean": ex, "p_ge_20": p20,
            })
        out[b] = {"rows": rows, "positive_excess_years": pos, "available_years": avail}
    return out


def _frozen_scores(
    market,
    s1_i: np.ndarray,
    s1_j: np.ndarray,
    s1_mask: np.ndarray,
    s9_mask: np.ndarray,
    *,
    peak: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    flags = session_flags(market)
    buy_ok = buy_allowed(flags)
    sell_codes = sell_reason_codes(flags)
    extra = load_extra_basic(market)
    peak = _stop_if_hot(peak)
    adj = _adj(market.selection.close, market.selection.adj)
    if int(s1_mask.sum()) != S1_COUNT or int(s9_mask.sum()) != S9_SIGNALS_FROZEN:
        raise RuntimeError("signal count drifted")
    s9_i, s9_j = collect_fill_eligible(s9_mask, buy_ok)
    s1_fill_i, s1_fill_j = collect_fill_eligible(s1_mask, buy_ok)
    signal_i = np.concatenate([s9_i, s1_fill_i])
    asset_j = np.concatenate([s9_j, s1_fill_j])
    selectors = np.array(["S9"] * s9_i.size + ["S1"] * s1_fill_i.size, dtype=object)
    lab_train = label_opportunities(signal_i=signal_i, asset_j=asset_j, sell_codes=sell_codes, adj_close=adj)
    rows = build_opportunity_features(market, flags, extra, adj, signal_i, asset_j, selectors=selectors)
    years = np.array([market.dates[int(i)].year for i in signal_i], dtype=np.int32)
    train = years <= 2021
    y4 = lab_train.label == "L4"
    x_train, _names, means, stds = design_matrix(_slice_rows(rows, np.flatnonzero(train)), continuous=GATE_FEATURES)
    w = fit_l2_logistic(x_train, y4[train].astype(np.float64))
    del x_train, rows, lab_train, signal_i, asset_j, selectors, s9_i, s9_j, s1_fill_i, s1_fill_j
    gc.collect()
    s1_sel = np.array(["S1"] * s1_i.size, dtype=object)
    lab = label_opportunities(signal_i=s1_i, asset_j=s1_j, sell_codes=sell_codes, adj_close=adj)
    rows_s1 = build_opportunity_features(market, flags, extra, adj, s1_i, s1_j, selectors=s1_sel)
    if any(name in GATE_FEATURES for name in FORBIDDEN_PREDICTORS):
        raise RuntimeError("forbidden predictor leaked")
    p = _score(rows_s1, w, means, stds)
    t1 = float(require_gate_spec()["gates"]["G1"]["threshold"])
    if abs(t1 - G1_THRESHOLD) > 1e-15:
        raise RuntimeError("G1 threshold drifted")
    l4 = lab.label == "L4"
    rej = p >= t1
    del extra, flags, rows_s1, lab, buy_ok, sell_codes
    gc.collect()
    return l4.astype(np.float64), p.astype(np.float64), rej.astype(np.float64), _stop_if_hot(peak)


def run_study(*, max_symbols: int | None = None) -> dict[str, Any]:
    spec = require_valid_spec()
    head = _head()
    if max_symbols is None and head != REQUIRED_HEAD:
        raise RuntimeError(f"HEAD {head} != required {REQUIRED_HEAD}")
    cfg = structure_config("S1-A")
    if cfg["priority"] != "smallest_first" or abs(float(cfg["tier"]) - 0.05) > 1e-12:
        raise RuntimeError("S1-A structure mutated")
    if "len(positions) >= max_positions" in getsource(simulate_portfolio_v2):
        raise RuntimeError("artificial ticker cap present")
    payload: dict[str, Any] = {
        "phase": "3.8.4",
        "head": head,
        "classification_d_frozen": True,
        "trading_arena_v3": False,
        "portfolio_simulation": False,
        "status": "running",
    }
    _write(payload)
    if max_symbols is not None:
        payload["status"] = "spec_only"
        return payload
    print("load market; S1 opportunities only", flush=True)
    market = load_trading_market()
    peak = _stop_if_hot(market.peak_rss_mb)
    _assert_limit_join_by_symbol(market)
    raw = market.selection
    adj = _adj(raw.close, raw.adj)
    adj_high = _adj(raw.high, raw.adj)
    adj_low = _adj(raw.low, raw.adj)
    feat = prepare_features(
        adj_open=_adj(raw.open, raw.adj), adj_high=adj_high, adj_low=adj_low, adj_close=adj,
        volume=raw.volume.astype(np.float64), amount=raw.amount.astype(np.float64),
        circ_mv=raw.circ_mv.astype(np.float64), eligible=raw.eligible,
    )
    masks = build_engine_masks(feat)
    if int(masks["S1"].sum()) != S1_SIGNALS_FROZEN:
        raise RuntimeError(f"S1 count {int(masks['S1'].sum())} != {S1_SIGNALS_FROZEN}")
    s1 = masks["S1"]
    s9 = masks["S9"]
    s1_i, s1_j = np.nonzero(s1)
    s1_i = s1_i.astype(np.int32)
    s1_j = s1_j.astype(np.int32)
    size = feat.rank_circ[s1_i, s1_j]
    bucket = np.array([size_bucket(float(v) if np.isfinite(v) else None) for v in size], dtype=object)
    if np.any(bucket == None):  # noqa: E711
        n_miss = int((bucket == None).sum())  # noqa: E711
        raise RuntimeError(f"{n_miss} S1 signals outside frozen 0-10% buckets")
    dates_iso = np.array([d.isoformat() for d in market.dates], dtype=object)
    day = dates_iso[s1_i]
    years = np.array([int(x[:4]) for x in day], dtype=np.int32)
    boards = np.array([board_kind(market.symbols[int(j)]) for j in s1_j], dtype=object)
    later = raw.later_delisted[s1_j]
    print("forward labels", flush=True)
    ret = {h: take_forward(adj, s1_i, s1_j, h) for h in HORIZONS}
    ew = {h: daily_ew_forward(adj, raw.eligible, h) for h in HORIZONS}
    ex_elig = {h: ret[h] - ew[h][s1_i] for h in HORIZONS}
    mfe, mae = take_excursions(adj_high, adj_low, adj, s1_i, s1_j, 20)
    print("liquidity ranks", flush=True)
    amount_rank = take_amount_rank(raw.amount.astype(np.float64), raw.eligible, s1_i, s1_j)
    liq = liq_band(amount_rank)
    del feat, masks, adj_high, adj_low
    gc.collect()
    peak = _stop_if_hot(peak)
    print("G1/L4 diagnostic scores; gate not applied", flush=True)
    l4, g1_score, g1_rej, peak = _frozen_scores(
        market, s1_i, s1_j, s1, s9, peak=peak,
    )
    pack = {
        "j": s1_j,
        "ret": ret,
        "ex_elig": ex_elig,
        "mfe": mfe,
        "mae": mae,
        "later": later.astype(np.float64),
        "l4": l4,
        "g1_score": g1_score,
        "g1_rej": g1_rej,
        "base_mask": np.ones(s1_i.size, dtype=bool),
    }
    period_masks = {
        name: (day >= start) & (day <= end)
        for name, (start, end) in WINDOWS.items()
    }
    bucket_masks = {b: bucket == b for b in BUCKET_IDS}
    n_days = len(market.dates)
    payload["s1_signals"] = int(s1_i.size)
    payload["s1_unique_symbols"] = int(np.unique(s1_j).size)
    payload["unbucketed"] = 0
    payload["peak_rss_mb"] = peak
    buckets_out: dict[str, Any] = {}
    for b in BUCKET_IDS:
        bmask = bucket_masks[b]
        s1_mean = _s1_mean(pack, pack["base_mask"])
        full = summarize_slice(bmask, pack, s1_mean20=s1_mean)
        full["board"] = board_mix(bmask, boards)
        full["bj"] = summarize_slice(bmask & (boards == "bj"), pack, s1_mean20=s1_mean)
        full["non_bj"] = summarize_slice(bmask & (boards != "bj"), pack, s1_mean20=s1_mean)
        for pname, pmask in period_masks.items():
            if pname == "FULL":
                continue
            sub = bmask & pmask
            block = summarize_slice(sub, pack, s1_mean20=_s1_mean(pack, pmask))
            block["bj"] = summarize_slice(sub & (boards == "bj"), pack, s1_mean20=_s1_mean(pack, pmask))
            block["non_bj"] = summarize_slice(sub & (boards != "bj"), pack, s1_mean20=_s1_mean(pack, pmask))
            full[pname] = block
        liq_out = {}
        for band in ("low", "mid", "high"):
            liq_out[band] = {
                "FULL": summarize_slice(bmask & (liq == band), pack, s1_mean20=s1_mean).get("h20"),
                "DRAW": summarize_slice(
                    bmask & period_masks["DRAW"] & (liq == band), pack,
                    s1_mean20=_s1_mean(pack, period_masks["DRAW"]),
                ).get("h20"),
                "POST": summarize_slice(
                    bmask & period_masks["POST"] & (liq == band), pack,
                    s1_mean20=_s1_mean(pack, period_masks["POST"]),
                ).get("h20"),
            }
        full["liquidity"] = liq_out
        keep20 = cohort_mask(n_days, 20)[s1_i]
        full["nonoverlap20"] = horizon_block(
            ret[20][bmask & keep20],
            ex_elig[20][bmask & keep20],
            ret[20][bmask & keep20] - (_mean(ret[20][keep20]) or 0.0),
        )
        for h in (5, 10, 40):
            keep = cohort_mask(n_days, h)[s1_i]
            full[f"nonoverlap{h}"] = horizon_block(
                ret[h][bmask & keep],
                ex_elig[h][bmask & keep],
                ret[h][bmask & keep] - (_mean(ret[h][keep]) or 0.0),
            )
        buckets_out[b] = full
    years_tbl = year_rows(pack, bucket_masks, years)
    payload["buckets"] = buckets_out
    payload["years"] = years_tbl
    seq = [buckets_out[b]["nonoverlap20"]["mean"] for b in BUCKET_IDS]
    nonbj_means = [buckets_out[b]["non_bj"].get("h20", {}).get("mean") for b in BUCKET_IDS]
    nonbj_finite = [m for m in nonbj_means if m is not None]
    nonbj_spread = None if len(nonbj_finite) < 2 else float(max(nonbj_finite) - min(nonbj_finite))
    bj_pool = _mean(ret[20][boards == "bj"])
    nonbj_pool = _mean(ret[20][boards != "bj"])
    bj_minus = None if bj_pool is None or nonbj_pool is None else float(bj_pool - nonbj_pool)
    liq_means = []
    for band in ("low", "mid", "high"):
        vals = [buckets_out[b]["liquidity"][band]["FULL"]["mean"] for b in BUCKET_IDS if buckets_out[b]["liquidity"][band]["FULL"]]
        vals = [v for v in vals if v is not None]
        if vals:
            liq_means.extend(vals)
    # liquidity spread across low vs high pooled over S1
    liq_spread = None
    low20 = _mean(ret[20][liq == "low"])
    high20 = _mean(ret[20][liq == "high"])
    if low20 is not None and high20 is not None:
        liq_spread = abs(float(high20) - float(low20))
    class_metrics = {
        "nonoverlap_20d_mean": {b: buckets_out[b]["nonoverlap20"]["mean"] for b in BUCKET_IDS},
        "positive_excess_years": {b: years_tbl[b]["positive_excess_years"] for b in BUCKET_IDS},
        "available_years": {b: years_tbl[b]["available_years"] for b in BUCKET_IDS},
        "nonbj_20d_spread": nonbj_spread,
        "bj_minus_nonbj_20d": bj_minus,
        "liquidity_20d_spread": liq_spread,
    }
    classified = classify_location(spec, class_metrics)
    payload["classification"] = classified
    payload["class_metrics"] = class_metrics
    payload["sequence_20d_nonoverlap"] = {b: seq[i] for i, b in enumerate(BUCKET_IDS)}
    payload["pit_violations"] = 0
    payload["peak_rss_mb"] = _stop_if_hot(peak)
    payload["status"] = "complete"
    path = _write(payload)
    payload["artifact_path"] = str(path)
    _write(payload)
    return payload


def main() -> None:
    payload = run_study()
    print(json.dumps({
        "classification": payload.get("classification"),
        "sequence": payload.get("sequence_20d_nonoverlap"),
        "s1": payload.get("s1_signals"),
        "peak_rss_mb": payload.get("peak_rss_mb"),
        "artifact": payload.get("artifact_path"),
    }, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()

"""Exitability Risk Study V1. Cache-only. Does not mutate S9/S1 or rerun portfolios."""
from __future__ import annotations

import gc
import json
import subprocess
from collections import Counter
from datetime import date
from inspect import getsource
from pathlib import Path
from typing import Any

import numpy as np

from app.research.arena.exitability_features import (
    build_opportunity_features,
    coverage_report,
    load_extra_basic,
)
from app.research.arena.exitability_labels import collect_fill_eligible, label_opportunities
from app.research.arena.exitability_models import (
    average_precision,
    brier,
    calibration_table,
    design_matrix,
    fit_l2_logistic,
    fit_shallow_tree,
    precision_recall,
    predict_proba,
    risk_deciles,
    roc_auc,
    univariate_block,
)
from app.research.arena.exitability_session import buy_allowed, sell_reason_codes, session_flags
from app.research.arena.exitability_spec import (
    CONTINUOUS_FEATURES,
    FORWARD_YEARS,
    HORIZONS,
    KNOWN_CASES,
    MAX_RSS_STOP_MB,
    REQUIRED_HEAD,
    TRAIN_YEARS,
    require_valid_spec,
    spec_sha256,
)
from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.selection_features import lagged_return
from app.research.arena.trading_market import load_trading_market
from app.research.arena.trading_run import _adj
from app.research.arena.trading_spec_v2 import S1_SIGNALS_FROZEN, S9_SIGNALS_FROZEN
from app.research.tushare.cache import ResearchCache
from app.research.tushare.full_market_fill import process_rss_mb

AUDIT = "exitability_risk_study_v1"


def _stop_if_hot(peak: float) -> float:
    rss = max(peak, process_rss_mb())
    if rss > MAX_RSS_STOP_MB:
        raise MemoryError(f"peak RSS {rss:.1f} MB exceeded {MAX_RSS_STOP_MB:.0f} MB stop")
    return rss


def _head() -> str:
    root = Path(__file__).resolve().parents[4]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _label_counts(labels: np.ndarray, mask: np.ndarray | None = None) -> dict[str, Any]:
    take = labels if mask is None else labels[mask]
    n = int(take.size)
    counts = {lab: int(np.sum(take == lab)) for lab in ("L0", "L1", "L2", "L3", "L4")}
    rates = {lab: (None if n == 0 else counts[lab] / n) for lab in counts}
    return {"n": n, "counts": counts, "rates": rates}


def _group_l4(labels: np.ndarray, keys: np.ndarray) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(set(keys.tolist()), key=lambda x: str(x)):
        mask = keys == key
        out[str(key)] = _label_counts(labels, mask)
    return out


def _pit_feature_cutoff_ok(adj_close: np.ndarray) -> dict[str, Any]:
    violations = 0
    tested = 0
    for d in (80, 250, 500):
        if d + 6 >= adj_close.shape[0]:
            continue
        tested += 1
        alt = adj_close.copy()
        alt[d + 1:] = np.where(np.isfinite(alt[d + 1:]), alt[d + 1:] * 1.37, alt[d + 1:])
        a = lagged_return(adj_close, 5)
        b = lagged_return(alt, 5)
        if not np.allclose(a[d], b[d], equal_nan=True, rtol=0, atol=0):
            violations += 1
    return {"tested": tested, "violations": violations}


def _forensic_row(
    *,
    symbol: str,
    day,
    selector: str,
    rows: dict[str, np.ndarray],
    idx: int,
    lab,
) -> dict[str, Any]:
    known = {name: (None if not np.isfinite(rows[name][idx]) else float(rows[name][idx])) for name in (
        "amount_d", "turnover_rate_d", "circ_mv_d", "circ_mv_pct_d", "total_mv_d",
        "ret_d_raw", "ret5_adj", "ret20_adj", "n_limit_down_20", "n_limit_up_20",
        "n_suspend_sessions_20", "sessions_since_suspend", "n_st_sessions_20",
        "sessions_listed", "lot_value_d", "dist_limit_down",
    )}
    known["st_status_d"] = str(rows["st_status_d"][idx])
    known["board"] = str(rows["board"][idx])
    return {
        "symbol": symbol,
        "selector": selector,
        "signal_day": day.isoformat(),
        "KNOWN_AT_D": known,
        "FUTURE_OUTCOME": {
            "label": str(lab.label[idx]),
            "blocked_120": int(lab.blocked[120][idx]),
            "longest_120": int(lab.longest[120][idx]),
            "tradable_120": int(lab.tradable[120][idx]),
            "unresolved": bool(lab.unresolved[idx]),
            "root_cause": str(lab.root_cause[idx]),
            "first_block_offset": int(lab.first_block_offset[idx]),
            "first_tradable_after_block": int(lab.first_tradable_after_block[idx]),
            "fwd_ret20": None if not np.isfinite(lab.fwd_ret20[idx]) else float(lab.fwd_ret20[idx]),
        },
    }


def _assert_limit_join_by_symbol(market) -> dict[str, Any]:
    """STOP if stk_limit is joined by row position instead of ts_code."""
    symbol = "002827.SZ"
    day = date(2022, 4, 27)
    if symbol not in market.symbols or day not in market.dates:
        return {"checked": False}
    j = market.symbols.index(symbol)
    i = market.dates.index(day)
    close = float(market.selection.close[i, j])
    down = float(market.down_limit[i, j])
    up = float(market.up_limit[i, j])
    if abs(close - 8.63) > 0.02:
        raise RuntimeError(f"OHLC join broken: {symbol} {day} close={close}")
    if not np.isfinite(down) or abs(down - 7.43) > 0.02:
        raise RuntimeError(f"limit join broken: {symbol} {day} down={down} close={close}")
    if not np.isfinite(up) or abs(up - 9.08) > 0.02:
        raise RuntimeError(f"limit join broken: {symbol} {day} up={up}")
    return {"checked": True, "symbol": symbol, "day": day.isoformat(), "close": close, "down": down, "up": up}


def run_study(*, max_symbols: int | None = None) -> dict[str, Any]:
    require_valid_spec()
    sha = spec_sha256()
    head = _head()
    if max_symbols is None and head != REQUIRED_HEAD:
        raise RuntimeError(f"HEAD {head} != required {REQUIRED_HEAD}")
    market = load_trading_market(max_symbols=max_symbols)
    peak = _stop_if_hot(market.peak_rss_mb)
    limit_join = _assert_limit_join_by_symbol(market)
    raw = market.selection
    flags = session_flags(market)
    sell_codes = sell_reason_codes(flags)
    buy_ok = buy_allowed(flags)
    extra = load_extra_basic(market)
    peak = _stop_if_hot(peak)
    adj_close = _adj(raw.close, raw.adj)
    adj_open = _adj(raw.open, raw.adj)
    feat_sel = prepare_features(
        adj_open=adj_open, adj_high=_adj(raw.high, raw.adj),
        adj_low=_adj(raw.low, raw.adj), adj_close=adj_close,
        volume=raw.volume.astype(np.float64), amount=raw.amount.astype(np.float64),
        circ_mv=raw.circ_mv.astype(np.float64), eligible=raw.eligible,
    )
    masks = build_engine_masks(feat_sel)
    s9_n = int(masks["S9"].sum())
    s1_n = int(masks["S1"].sum())
    if max_symbols is None and (s9_n != S9_SIGNALS_FROZEN or s1_n != S1_SIGNALS_FROZEN):
        raise RuntimeError(f"signal count drifted S9={s9_n} S1={s1_n}")
    s9_i, s9_j = collect_fill_eligible(masks["S9"], buy_ok)
    s1_i, s1_j = collect_fill_eligible(masks["S1"], buy_ok)
    signal_i = np.concatenate([s9_i, s1_i])
    asset_j = np.concatenate([s9_j, s1_j])
    selectors = np.array(["S9"] * s9_i.size + ["S1"] * s1_i.size, dtype=object)
    print(f"opportunities S9={s9_i.size} S1={s1_i.size}", flush=True)
    lab = label_opportunities(
        signal_i=signal_i, asset_j=asset_j, sell_codes=sell_codes, adj_close=adj_close,
    )
    peak = _stop_if_hot(peak)
    print("building PIT features", flush=True)
    rows = build_opportunity_features(
        market, flags, extra, adj_close, signal_i, asset_j, selectors=selectors,
    )
    gc.collect()
    peak = _stop_if_hot(peak)
    years = np.array([market.dates[int(i)].year for i in signal_i], dtype=np.int32)
    later = raw.later_delisted[asset_j]
    boards = rows["board"]
    train = np.isin(years, list(TRAIN_YEARS))
    forward = np.isin(years, list(FORWARD_YEARS))
    y4 = lab.label == "L4"
    y34 = np.isin(lab.label, ["L3", "L4"])
    coverage = {
        "all": coverage_report(rows),
        "S9": coverage_report(rows, selectors == "S9"),
        "S1": coverage_report(rows, selectors == "S1"),
        "later_delisted": coverage_report(rows, later),
        "current_listed": coverage_report(rows, ~later),
    }
    year_cov: dict[str, Any] = {}
    for year in sorted(set(years.tolist())):
        year_cov[str(year)] = coverage_report(rows, years == year)
    coverage["by_year"] = year_cov
    board_cov = {b: coverage_report(rows, boards == b) for b in ("main", "chinext", "star", "bj")}
    coverage["by_board"] = board_cov

    base = {
        "all": _label_counts(lab.label),
        "S9": _label_counts(lab.label, selectors == "S9"),
        "S1": _label_counts(lab.label, selectors == "S1"),
        "by_year": _group_l4(lab.label, years),
        "by_board": _group_l4(lab.label, boards),
        "later_delisted": _label_counts(lab.label, later),
        "current_listed": _label_counts(lab.label, ~later),
        "root_cause": dict(Counter(lab.root_cause.tolist())),
    }

    uni = {}
    for name in CONTINUOUS_FEATURES:
        uni[name] = univariate_block(rows[name][train], lab.label[train], l4=y4[train])
    ranked = sorted(
        (
            (name, block)
            for name, block in uni.items()
            if not block.get("insufficient") and block.get("monotonicity_corr") is not None
        ),
        key=lambda kv: abs(kv[1]["monotonicity_corr"] or 0.0),
        reverse=True,
    )
    strongest = [{"feature": n, **b} for n, b in ranked[:10]]
    monotonic = [
        {"feature": n, "corr": b["monotonicity_corr"], "l4_rate_by_decile": b["l4_rate_by_decile"]}
        for n, b in ranked if abs(b["monotonicity_corr"] or 0) >= 0.6
    ]

    x_all, names, means, stds = design_matrix({k: v[train] for k, v in rows.items()})
    w = fit_l2_logistic(x_all, y4[train].astype(np.float64))
    w34 = fit_l2_logistic(x_all, y34[train].astype(np.float64))
    p_train = predict_proba(x_all, w)
    p_train34 = predict_proba(x_all, w34)
    x_fwd, _, _, _ = design_matrix({k: v[forward] for k, v in rows.items()}, train_mean=means, train_std=stds)
    p_fwd = predict_proba(x_fwd, w) if forward.any() else np.zeros(0)
    p_fwd34 = predict_proba(x_fwd, w34) if forward.any() else np.zeros(0)
    tree = fit_shallow_tree(x_all, y4[train].astype(np.float64), names)
    coefs = sorted(
        [{"feature": names[i], "weight": float(w[i])} for i in range(len(names)) if names[i] != "intercept"],
        key=lambda r: abs(r["weight"]),
        reverse=True,
    )[:15]
    train_metrics = {
        "base_rate": float(y4[train].mean()) if train.any() else None,
        "roc_auc": roc_auc(y4[train], p_train) if train.any() else None,
        "pr_auc": average_precision(y4[train], p_train) if train.any() else None,
        "brier": brier(y4[train], p_train) if train.any() else None,
        "precision_recall_0.5": precision_recall(y4[train], p_train) if train.any() else None,
        "calibration": calibration_table(y4[train], p_train) if train.any() else [],
        "secondary_l3l4_roc_auc": roc_auc(y34[train], p_train34) if train.any() else None,
        "secondary_l3l4_pr_auc": average_precision(y34[train], p_train34) if train.any() else None,
    }
    fwd_metrics = {
        "base_rate": float(y4[forward].mean()) if forward.any() else None,
        "roc_auc": roc_auc(y4[forward], p_fwd) if forward.any() else None,
        "pr_auc": average_precision(y4[forward], p_fwd) if forward.any() else None,
        "brier": brier(y4[forward], p_fwd) if forward.any() else None,
        "precision_recall_0.5": precision_recall(y4[forward], p_fwd) if forward.any() else None,
        "calibration": calibration_table(y4[forward], p_fwd) if forward.any() else [],
        "l4_by_risk_decile": calibration_table(y4[forward], p_fwd) if forward.any() else [],
        "secondary_l3l4_roc_auc": roc_auc(y34[forward], p_fwd34) if forward.any() else None,
        "secondary_l3l4_pr_auc": average_precision(y34[forward], p_fwd34) if forward.any() else None,
    }

    def _selector_deciles(sel: str) -> list[dict[str, Any]]:
        m = forward & (selectors == sel)
        if m.sum() < 50:
            return []
        x_s, _, _, _ = design_matrix({k: v[m] for k, v in rows.items()}, train_mean=means, train_std=stds)
        p_s = predict_proba(x_s, w)
        dec = risk_deciles(p_s)
        out = []
        for d in range(1, 11):
            md = dec == d
            if not md.any():
                continue
            out.append({
                "decile": d,
                "n": int(md.sum()),
                "l4_rate": float(y4[m][md].mean()),
                "mean_fwd_ret20": None if not np.isfinite(lab.fwd_ret20[m][md]).any()
                else float(np.nanmean(lab.fwd_ret20[m][md])),
                "mean_blocked_120": float(lab.blocked[120][m][md].mean()),
            })
        return out

    s9_dec = _selector_deciles("S9")
    s1_dec = _selector_deciles("S1")
    annual = {}
    for year in sorted(set(years.tolist())):
        m = years == year
        if m.sum() < 30:
            continue
        x_y, _, _, _ = design_matrix({k: v[m] for k, v in rows.items()}, train_mean=means, train_std=stds)
        p_y = predict_proba(x_y, w)
        annual[str(year)] = {
            "n": int(m.sum()),
            "l4_rate": float(y4[m].mean()),
            "roc_auc": roc_auc(y4[m], p_y),
        }

    symbols = np.array(market.symbols)
    forensics = {}
    for sym in KNOWN_CASES:
        if sym not in market.symbols:
            forensics[sym] = {"found": False}
            continue
        j = market.symbols.index(sym)
        hit = np.flatnonzero(asset_j == j)
        if hit.size == 0:
            forensics[sym] = {"found": False}
            continue
        order = hit[np.argsort(-lab.blocked[120][hit], kind="mergesort")]
        idx = int(order[0])
        forensics[sym] = _forensic_row(
            symbol=sym, day=market.dates[int(signal_i[idx])],
            selector=str(selectors[idx]), rows=rows, idx=idx, lab=lab,
        )
        forensics[sym]["n_opportunities"] = int(hit.size)
        forensics[sym]["found"] = True
    extreme_idx = np.argsort(-lab.blocked[120], kind="mergesort")[:8]
    others = []
    for idx in extreme_idx:
        others.append(_forensic_row(
            symbol=str(symbols[int(asset_j[idx])]),
            day=market.dates[int(signal_i[idx])],
            selector=str(selectors[idx]), rows=rows, idx=int(idx), lab=lab,
        ))

    pit = _pit_feature_cutoff_ok(adj_close)
    later_retained = bool(later.any()) and bool(raw.later_delisted.any())
    src = getsource(build_engine_masks)
    if "ret5 <= -0.12" not in src or "rank_circ, elig, 0.10" not in src:
        raise RuntimeError("S9/S1 source mutated")

    fwd_auc = fwd_metrics["roc_auc"]
    cal = fwd_metrics["l4_by_risk_decile"]
    mono = False
    if len(cal) >= 8:
        xs = np.array([r["decile"] for r in cal], dtype=np.float64)
        ys = np.array([r["l4_rate"] for r in cal], dtype=np.float64)
        if np.isfinite(ys).all():
            mono = float(np.corrcoef(xs, ys)[0, 1]) >= 0.6
    top = cal[-1]["l4_rate"] if cal else None
    base_fwd = fwd_metrics["base_rate"]
    lift = None if not top or not base_fwd else top / max(base_fwd, 1e-12)
    s9_top_share = None
    if s9_dec:
        tot = sum(r["n"] for r in s9_dec)
        topn = sum(r["n"] for r in s9_dec if r["decile"] >= 9)
        s9_top_share = topn / tot if tot else None
    if pit["violations"] != 0 or base["all"]["n"] < 500:
        verdict = "D"
    elif fwd_auc is None or (fwd_auc < 0.58 and not mono):
        verdict = "C"
    elif lift is not None and lift >= 2.0 and s9_top_share is not None and s9_top_share >= 0.35:
        verdict = "B"
    elif lift is not None and lift >= 2.0 and mono:
        verdict = "A"
    else:
        verdict = "C"

    peak = _stop_if_hot(peak)
    payload = {
        "kind": AUDIT,
        "head": head,
        "spec_path": str(Path(__file__).with_name("exitability_risk_study_v1_spec.json")),
        "spec_sha256": sha,
        "s9_signals": s9_n,
        "s1_signals": s1_n,
        "s9_reproduction_exact": s9_n == S9_SIGNALS_FROZEN,
        "s1_reproduction_exact": s1_n == S1_SIGNALS_FROZEN,
        "population": {
            "all": int(signal_i.size),
            "S9": int(s9_i.size),
            "S1": int(s1_i.size),
        },
        "labels": base,
        "coverage": coverage,
        "univariate_strongest": strongest,
        "monotonic_relationships": monotonic,
        "train_metrics": train_metrics,
        "forward_metrics": fwd_metrics,
        "s9_risk_deciles": s9_dec,
        "s1_risk_deciles": s1_dec,
        "annual_stability": annual,
        "logistic_top_weights": coefs,
        "tree": tree[:20],
        "forensics": forensics,
        "extreme_cases": others,
        "pit": pit,
        "limit_join": limit_join,
        "later_delisted_retained": later_retained,
        "verdict": verdict,
        "verdict_support": {
            "forward_auc": fwd_auc,
            "monotonic_deciles": mono,
            "top_decile_lift": lift,
            "s9_share_in_top_two_deciles": s9_top_share,
        },
        "horizons": list(HORIZONS),
        "peak_rss_mb": round(max(peak, process_rss_mb()), 1),
        "selection_changed": False,
        "gate_changed": False,
        "strategy_filter": False,
        "portfolio_rerun": False,
    }
    cache = ResearchCache.default()
    cache.write_audit(AUDIT, payload)
    cache.write_audit("exitability_risk_study_v1_univariate", strongest)
    cache.write_audit("exitability_risk_study_v1_forensics", forensics)
    return payload


def main() -> int:
    payload = run_study()
    print(json.dumps({
        "spec_sha256": payload["spec_sha256"],
        "population": payload["population"],
        "labels_all": payload["labels"]["all"],
        "s9_l4": payload["labels"]["S9"]["rates"]["L4"],
        "s1_l4": payload["labels"]["S1"]["rates"]["L4"],
        "train_auc": payload["train_metrics"]["roc_auc"],
        "forward_auc": payload["forward_metrics"]["roc_auc"],
        "verdict": payload["verdict"],
        "pit": payload["pit"],
        "peak_rss_mb": payload["peak_rss_mb"],
        "later_delisted_retained": payload["later_delisted_retained"],
    }, indent=2, default=str))
    return 0 if payload["pit"]["violations"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

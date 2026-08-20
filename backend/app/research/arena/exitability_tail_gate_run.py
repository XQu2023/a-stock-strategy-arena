"""Exitability Tail-Gate V1. Common frozen logistic. Six diagnostic portfolios. Cache-only."""
from __future__ import annotations

import gc
import json
import subprocess
from datetime import date
from inspect import getsource
from pathlib import Path
from typing import Any

import numpy as np

from app.research.arena.exitability_features import build_opportunity_features, load_extra_basic
from app.research.arena.exitability_labels import collect_fill_eligible, label_opportunities
from app.research.arena.exitability_models import (
    average_precision,
    design_matrix,
    fit_l2_logistic,
    predict_proba,
    roc_auc,
)
from app.research.arena.exitability_run import _assert_limit_join_by_symbol
from app.research.arena.exitability_session import buy_allowed, sell_reason_codes, session_flags
from app.research.arena.exitability_spec import FORBIDDEN_PREDICTORS, REQUIRED_HEAD
from app.research.arena.exitability_tail_gate_spec import (
    G1_PERCENTILE,
    G2_PERCENTILE,
    GATE_FEATURES,
    HYGIENE_DROPPED,
    PHASE_36_SHA,
    S1_REP,
    S9_REP,
    SPEC_PATH,
    SUCCESS_EDGE_RETENTION,
    SUCCESS_L4_REDUCTION,
    SUCCESS_MDD_RELATIVE,
    frozen_thresholds,
    require_valid_spec,
    write_spec,
)
from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.selection_features import lagged_return
from app.research.arena.trading_market import load_trading_market
from app.research.arena.trading_metrics import summarize_portfolio
from app.research.arena.trading_metrics_v2 import concentration_metrics
from app.research.arena.trading_portfolio_v2 import simulate_portfolio_v2
from app.research.arena.trading_run import _adj
from app.research.arena.trading_run_v2 import EXITS
from app.research.arena.trading_spec_v2 import (
    HASH_SEED,
    INITIAL_CAPITAL,
    LOT_SIZE,
    MAX_EXPOSURE,
    S1_SIGNALS_FROZEN,
    S9_SIGNALS_FROZEN,
    SELECTION_SHA_FROZEN,
    TRADING_V1_SHA_FROZEN,
    structure_config,
)
from app.research.arena.trading_spec_v2 import spec_sha256 as trading_v2_spec_sha256
from app.research.tushare.cache import ResearchCache
from app.research.tushare.full_market_fill import process_rss_mb

AUDIT = "exitability_tail_gate_v1"
MAX_RSS_STOP_MB = 4096.0
FORWARD_START = date(2022, 1, 1)
OUTCOME_NAME = {
    0: "not_attempted",
    1: "FILLED",
    2: "RISK_GATE",
    3: "ALREADY_HELD",
    4: "LIMIT_UP",
    5: "CASH",
    6: "EXPOSURE",
    7: "LOT",
    8: "GAP",
    9: "INELIGIBLE",
    10: "THROTTLE",
    11: "OTHER",
    12: "SAME_DAY_SOLD",
}


def _stop_if_hot(peak: float) -> float:
    rss = max(peak, process_rss_mb())
    if rss > MAX_RSS_STOP_MB:
        raise MemoryError(f"peak RSS {rss:.1f} MB exceeded {MAX_RSS_STOP_MB:.0f} MB stop")
    return rss


def _head() -> str:
    root = Path(__file__).resolve().parents[4]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _slice_rows(rows: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    n = rows["amount_d"].shape[0]
    return {
        key: (value[idx] if isinstance(value, np.ndarray) and value.shape[0] == n else value)
        for key, value in rows.items()
    }


def _fwd_ret(adj: np.ndarray, signal_i: np.ndarray, asset_j: np.ndarray, horizon: int) -> np.ndarray:
    n_days = adj.shape[0]
    entry = signal_i.astype(np.int64) + 1
    out = np.full(signal_i.size, np.nan, dtype=np.float64)
    ok = (entry < n_days) & (entry + horizon < n_days)
    if not ok.any():
        return out
    i0 = entry[ok]
    i1 = i0 + horizon
    j = asset_j[ok].astype(np.int64)
    p0 = adj[i0, j]
    p1 = adj[i1, j]
    good = np.isfinite(p0) & np.isfinite(p1) & (p0 > 0) & (p1 > 0)
    tmp = np.full(ok.sum(), np.nan, dtype=np.float64)
    tmp[good] = p1[good] / p0[good] - 1.0
    out[ok] = tmp
    return out


def _mean(values: np.ndarray) -> float | None:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(finite.mean())


def _gate_table(
    *,
    mask: np.ndarray,
    reject: np.ndarray,
    y4: np.ndarray,
    blocked: np.ndarray,
    longest: np.ndarray,
    ret5: np.ndarray,
    ret10: np.ndarray,
    ret20: np.ndarray,
) -> dict[str, Any]:
    take = mask
    acc = take & ~reject
    rej = take & reject
    n = int(take.sum())
    n_acc = int(acc.sum())
    n_rej = int(rej.sum())
    l4_tot = int((take & y4).sum())
    l4_acc = int((acc & y4).sum())
    l4_rej = int((rej & y4).sum())
    return {
        "opportunities": n,
        "accepted": n_acc,
        "rejected": n_rej,
        "l4_total": l4_tot,
        "l4_accepted": l4_acc,
        "l4_rejected": l4_rej,
        "l4_rate_accepted": None if n_acc == 0 else l4_acc / n_acc,
        "l4_rate_rejected": None if n_rej == 0 else l4_rej / n_rej,
        "l4_recall": None if l4_tot == 0 else l4_rej / l4_tot,
        "precision_rejected": None if n_rej == 0 else l4_rej / n_rej,
        "blocked_sessions_removed": float(blocked[rej].sum()) if n_rej else 0.0,
        "longest_blocks_removed": float(longest[rej].sum()) if n_rej else 0.0,
        "edge": {
            "accepted_5d": _mean(ret5[acc]),
            "rejected_5d": _mean(ret5[rej]),
            "control_5d": _mean(ret5[take]),
            "accepted_10d": _mean(ret10[acc]),
            "rejected_10d": _mean(ret10[rej]),
            "control_10d": _mean(ret10[take]),
            "accepted_20d": _mean(ret20[acc]),
            "rejected_20d": _mean(ret20[rej]),
            "control_20d": _mean(ret20[take]),
        },
    }


def _retention(accepted_20: float | None, control_20: float | None) -> float | None:
    if accepted_20 is None or control_20 is None or abs(control_20) < 1e-15:
        return None
    return accepted_20 / control_20


def _spec_payload(*, t1: float, t2: float, train_missing_suspend: float) -> dict[str, Any]:
    return {
        "study_id": "exitability_tail_gate_v1",
        "phase": "3.7",
        "not_trading_arena_v3": True,
        "parameter_search": "forbidden",
        "threshold_optimization": "forbidden",
        "nav_optimization": "forbidden",
        "selection_mutation": "forbidden",
        "separate_s9_s1_models": "forbidden",
        "board_specific_models": "forbidden",
        "annual_retraining": "forbidden",
        "common_model": True,
        "required_head": REQUIRED_HEAD,
        "phase_3_6_spec_sha256": PHASE_36_SHA,
        "selection_arena_v1_sha256": SELECTION_SHA_FROZEN,
        "trading_arena_v1_sha256": TRADING_V1_SHA_FROZEN,
        "trading_arena_v2_spec_sha256": trading_v2_spec_sha256(),
        "canonical_portfolio_semantics": "V2_SLOT_CORRECTED",
        "limit_join": "ts_code",
        "artificial_ticker_cap": "forbidden",
        "train": {"start": "2017-01-01", "end": "2021-12-31"},
        "forward": {"start": "2022-01-01", "end": "2026-08-18"},
        "target": "L4_EXTREME_BLOCK",
        "model": {
            "kind": "l2_logistic",
            "penalty": "l2",
            "strength": 1.0,
            "max_epochs": 80,
            "learning_rate": 0.5,
            "standardize_on_train_only": True,
        },
        "hygiene_dropped_features": list(HYGIENE_DROPPED),
        "hygiene_reason": "100% missing in training; missingness artifact in Phase 3.6",
        "train_missing_pct_sessions_since_suspend": train_missing_suspend,
        "model_features": list(GATE_FEATURES),
        "gates": {
            "G0": {"kind": "control", "threshold": None},
            "G1": {"kind": "train_top_decile", "train_percentile": G1_PERCENTILE, "threshold": t1},
            "G2": {"kind": "train_top_5pct", "train_percentile": G2_PERCENTILE, "threshold": t2},
        },
        "representatives": {
            "S9": {**S9_REP, "reason": "V2 spec primary S9 baseline (P5, X7); not NAV-max"},
            "S1": {**S1_REP, "reason": "V2 spec S1 baseline (P5, X1, smallest_first); 002827 case"},
        },
        "success_criteria": {
            "l4_reduction_min": SUCCESS_L4_REDUCTION,
            "edge_retention_20d_min": SUCCESS_EDGE_RETENTION,
            "mdd_relative_improvement_min": SUCCESS_MDD_RELATIVE,
            "must_remain_profitable": True,
            "strong_success_mdd_le": 0.30,
        },
        "classification": {
            "A": "TAIL_GATE_VALIDATED",
            "B": "RISK_PREDICTABLE_BUT_GATE_NOT_ECONOMIC",
            "C": "GATE_HELPFUL_BUT_INSUFFICIENT",
            "D": "FORWARD_FAILURE",
            "E": "INFRASTRUCTURE_INVALID",
            "A_requires_both_selectors_same_gate": True,
        },
        "costs": {"flag": "COST_MODEL_PARTIAL"},
        "automated_execution": "forbidden",
        "annual_threshold_recalculation": "forbidden",
    }


def _score(rows: dict[str, np.ndarray], w: np.ndarray, means: dict, stds: dict) -> np.ndarray:
    n = rows["amount_d"].shape[0]
    out = np.empty(n, dtype=np.float64)
    step = 80_000
    for lo in range(0, n, step):
        hi = min(n, lo + step)
        idx = np.arange(lo, hi)
        x, _, _, _ = design_matrix(_slice_rows(rows, idx), train_mean=means, train_std=stds, continuous=GATE_FEATURES)
        out[lo:hi] = predict_proba(x, w)
        del x
    return out


def _portfolio_pack(result, *, start: date) -> dict[str, Any]:
    start_iso = start.isoformat()
    curve = [row for row in result.equity_curve if row["date"] >= start_iso]
    trades = [t for t in result.trades if str(t.entry_date) >= start_iso]
    initial = float(curve[0]["value"]) if curve else INITIAL_CAPITAL
    stats = summarize_portfolio(
        curve, trades, initial=initial,
        same_bar_ambiguity=result.same_bar_ambiguity, execution=result.execution,
    )
    conc = concentration_metrics(curve, trades)
    blocked_sessions = int(sum(int(t.blocked_exit_days or 0) for t in trades))
    longest_hold = int(max((int(t.blocked_exit_days or 0) for t in trades), default=0))
    locked = max((float(row.get("blocked_mv") or 0.0) for row in curve), default=0.0)
    stats.update({
        "cash_ratio": conc["cash_ratio"],
        "average_holdings": conc["average_positions"],
        "max_holdings": conc["maximum_positions"],
        "blocked_exit_events": int(sum(1 for t in trades if int(t.blocked_exit_days or 0) > 0)),
        "blocked_sell_sessions": blocked_sessions,
        "longest_blocked_hold": longest_hold,
        "capital_locked_worst": locked,
        "capacity": result.capacity,
        "forward_start_nav": initial,
        "profitable_vs_start": bool(stats["final_nav"] > initial),
        "profitable_vs_100k": bool(stats["final_nav"] > INITIAL_CAPITAL),
        "year_rows": stats.get("year_rows"),
    })
    return stats


def run_study(*, max_symbols: int | None = None) -> dict[str, Any]:
    head = _head()
    if max_symbols is None and head != REQUIRED_HEAD:
        raise RuntimeError(f"HEAD {head} != required {REQUIRED_HEAD}")
    src = getsource(build_engine_masks)
    if "ret5 <= -0.12" not in src or "rank_circ, elig, 0.10" not in src:
        raise RuntimeError("S9/S1 source mutated")
    if "len(positions) >= max_positions" in getsource(simulate_portfolio_v2):
        raise RuntimeError("artificial ticker cap present")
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
    feat_sel = prepare_features(
        adj_open=_adj(raw.open, raw.adj), adj_high=_adj(raw.high, raw.adj),
        adj_low=_adj(raw.low, raw.adj), adj_close=adj_close,
        volume=raw.volume.astype(np.float64), amount=raw.amount.astype(np.float64),
        circ_mv=raw.circ_mv.astype(np.float64), eligible=raw.eligible,
    )
    masks = build_engine_masks(feat_sel)
    s9_n = int(masks["S9"].sum())
    s1_n = int(masks["S1"].sum())
    if max_symbols is None and (s9_n != S9_SIGNALS_FROZEN or s1_n != S1_SIGNALS_FROZEN):
        raise RuntimeError(f"signal count drifted S9={s9_n} S1={s1_n}")
    if any(name in GATE_FEATURES for name in FORBIDDEN_PREDICTORS):
        raise RuntimeError("forbidden predictor leaked into GATE_FEATURES")
    if "sessions_since_suspend" in GATE_FEATURES:
        raise RuntimeError("sessions_since_suspend must be dropped before fit")
    s9_i, s9_j = collect_fill_eligible(masks["S9"], buy_ok)
    s1_i, s1_j = collect_fill_eligible(masks["S1"], buy_ok)
    signal_i = np.concatenate([s9_i, s1_i])
    asset_j = np.concatenate([s9_j, s1_j])
    selectors = np.array(["S9"] * s9_i.size + ["S1"] * s1_i.size, dtype=object)
    print(f"opportunities S9={s9_i.size} S1={s1_i.size}", flush=True)
    lab = label_opportunities(signal_i=signal_i, asset_j=asset_j, sell_codes=sell_codes, adj_close=adj_close)
    peak = _stop_if_hot(peak)
    print("building PIT features", flush=True)
    rows = build_opportunity_features(
        market, flags, extra, adj_close, signal_i, asset_j, selectors=selectors,
    )
    del extra, flags
    gc.collect()
    years = np.array([market.dates[int(i)].year for i in signal_i], dtype=np.int32)
    train = years <= 2021
    forward = years >= 2022
    miss = float(np.mean(~np.isfinite(rows["sessions_since_suspend"][train]))) if train.any() else 1.0
    if miss < 0.999:
        raise RuntimeError("sessions_since_suspend not 100% missing in train; re-inspect before drop")
    y4 = lab.label == "L4"
    x_train, names, means, stds = design_matrix(
        _slice_rows(rows, np.flatnonzero(train)), continuous=GATE_FEATURES,
    )
    w = fit_l2_logistic(x_train, y4[train].astype(np.float64))
    p_train = predict_proba(x_train, w)
    t1, t2 = frozen_thresholds(p_train)
    del x_train
    gc.collect()
    spec = _spec_payload(t1=t1, t2=t2, train_missing_suspend=miss)
    if max_symbols is None:
        sha = write_spec(spec)
        require_valid_spec()
        print(f"spec frozen sha={sha} t1={t1:.8f} t2={t2:.8f}", flush=True)
    else:
        sha = "mini"
    p = _score(rows, w, means, stds)
    pit = {"tested": 0, "violations": 0}
    for d in (80, 250, 500):
        if d + 6 >= adj_close.shape[0]:
            continue
        pit["tested"] += 1
        alt = adj_close.copy()
        alt[d + 1:] = np.where(np.isfinite(alt[d + 1:]), alt[d + 1:] * 1.37, alt[d + 1:])
        a = lagged_return(adj_close, 5)
        b = lagged_return(alt, 5)
        if not np.allclose(a[d], b[d], equal_nan=True, rtol=0, atol=0):
            pit["violations"] += 1
    if pit["violations"] != 0:
        raise RuntimeError("PIT violations are not zero")
    ret5 = _fwd_ret(adj_close, signal_i, asset_j, 5)
    ret10 = _fwd_ret(adj_close, signal_i, asset_j, 10)
    ret20 = _fwd_ret(adj_close, signal_i, asset_j, 20)
    blocked120 = lab.blocked[120]
    longest120 = lab.longest[120]
    g0_rej = np.zeros(p.shape, dtype=bool)
    g1_rej = p >= t1
    g2_rej = p >= t2
    tables: dict[str, dict[str, Any]] = {}
    for gate_name, rej in (("G0", g0_rej), ("G1", g1_rej), ("G2", g2_rej)):
        tables[gate_name] = {
            "ALL": _gate_table(
                mask=forward, reject=rej, y4=y4, blocked=blocked120, longest=longest120,
                ret5=ret5, ret10=ret10, ret20=ret20,
            ),
            "S9": _gate_table(
                mask=forward & (selectors == "S9"), reject=rej, y4=y4, blocked=blocked120,
                longest=longest120, ret5=ret5, ret10=ret10, ret20=ret20,
            ),
            "S1": _gate_table(
                mask=forward & (selectors == "S1"), reject=rej, y4=y4, blocked=blocked120,
                longest=longest120, ret5=ret5, ret10=ret10, ret20=ret20,
            ),
        }
    g0_fwd = {
        "opportunities": int(forward.sum()),
        "l4_rate": float(y4[forward].mean()) if forward.any() else None,
        "edge_20d": _mean(ret20[forward]),
    }

    def _year_diag(year: int) -> dict[str, Any]:
        m = years == year
        if m.sum() < 30:
            return {"n": int(m.sum()), "insufficient": True}
        return {
            "n": int(m.sum()),
            "l4_rate": float(y4[m].mean()),
            "roc_auc": roc_auc(y4[m], p[m]),
            "pr_auc": average_precision(y4[m], p[m]),
            "G1_accepted_l4": float(y4[m & ~g1_rej].mean()) if (m & ~g1_rej).any() else None,
            "G2_accepted_l4": float(y4[m & ~g2_rej].mean()) if (m & ~g2_rej).any() else None,
        }

    l4_fwd = np.flatnonzero(forward & y4)
    capture = {
        "n_l4": int(l4_fwd.size),
        "g1_captured": int(g1_rej[l4_fwd].sum()),
        "g2_captured": int(g2_rej[l4_fwd].sum()),
        "g1_fraction": None if l4_fwd.size == 0 else float(g1_rej[l4_fwd].mean()),
        "g2_fraction": None if l4_fwd.size == 0 else float(g2_rej[l4_fwd].mean()),
        "rows": [
            {
                "selector": str(selectors[i]),
                "symbol": market.symbols[int(asset_j[i])],
                "signal_day": market.dates[int(signal_i[i])].isoformat(),
                "score": float(p[i]),
                "g1": bool(g1_rej[i]),
                "g2": bool(g2_rej[i]),
                "blocked_120": int(blocked120[i]),
                "root_cause": str(lab.root_cause[i]),
            }
            for i in l4_fwd[:40]
        ],
    }

    n_days, n_sym = raw.close.shape
    g1_mat = np.zeros((n_days, n_sym), dtype=bool)
    g2_mat = np.zeros((n_days, n_sym), dtype=bool)
    g1_mat[signal_i[g1_rej], asset_j[g1_rej]] = True
    g2_mat[signal_i[g2_rej], asset_j[g2_rej]] = True
    fwd_i = next(i for i, day in enumerate(market.dates) if day >= FORWARD_START)
    recovery = np.where(feat_sel.adj_open > 0, feat_sel.adj_close / feat_sel.adj_open - 1.0, np.nan)
    s9_keys = (feat_sel.ret20, feat_sel.ret5, -recovery, feat_sel.rank_circ)
    s1_signal = masks["S1"].copy()
    s9_signal = masks["S9"].copy()
    s9_signal[:fwd_i] = False
    s1_signal[:fwd_i] = False
    later = bool(raw.later_delisted.any())
    portfolios: dict[str, Any] = {}
    recon: dict[str, Any] = {}
    g0_outcome = np.zeros((n_days, n_sym), dtype=np.uint8)
    for sel, signal, cfg_id, keys, circ in (
        ("S9", s9_signal, "S9-A", s9_keys, None),
        ("S1", s1_signal, "S1-A", (feat_sel.circ_mv,), feat_sel.circ_mv),
    ):
        cfg = structure_config(cfg_id)
        exit_id = S9_REP["exit"] if sel == "S9" else S1_REP["exit"]
        spec_exit = EXITS[exit_id]
        for gate_name, grej in (("G0", None), ("G1", g1_mat), ("G2", g2_mat)):
            print(f"portfolio {cfg_id} {exit_id} {gate_name}", flush=True)
            trace = g0_outcome if gate_name == "G0" else None
            result = simulate_portfolio_v2(
                market, signal, selector=sel, structure_id=cfg_id,
                priority=cfg["priority"], entry_id="E1",
                max_hold_days=int(spec_exit["max_hold_days"]),
                stop_loss_pct=spec_exit.get("stop_loss_pct"),
                take_profit_pct=spec_exit.get("take_profit_pct"),
                tier=float(cfg["tier"]), max_positions=int(cfg["max_positions"]),
                throttle_new_per_signal_date=cfg["throttle_new_per_signal_date"],
                rank_keys=keys, circ_mv=circ, hash_seed=HASH_SEED,
                gate_reject=grej, entry_outcome=trace,
            )
            if int(result.capacity.get("MAX_POSITIONS") or 0) != 0:
                raise RuntimeError("artificial ticker cap fired")
            if any(float(r["exposure"]) > MAX_EXPOSURE + 1e-9 for r in result.equity_curve):
                raise RuntimeError("exposure > 100%")
            portfolios[f"{sel}/{gate_name}"] = _portfolio_pack(result, start=FORWARD_START)
            portfolios[f"{sel}/{gate_name}"]["structure"] = cfg_id
            portfolios[f"{sel}/{gate_name}"]["exit"] = exit_id
            if gate_name != "G0":
                rej_idx = np.flatnonzero(forward & (selectors == sel) & (g1_rej if gate_name == "G1" else g2_rej))
                counts: dict[str, int] = {}
                would_fill = 0
                for i in rej_idx:
                    code = int(g0_outcome[int(signal_i[i]), int(asset_j[i])])
                    name = OUTCOME_NAME.get(code, "not_attempted")
                    counts[name] = counts.get(name, 0) + 1
                    if code == 1:
                        would_fill += 1
                recon[f"{sel}/{gate_name}"] = {
                    "gate_rejects": int(rej_idx.size),
                    "would_otherwise_fill": would_fill,
                    "would_fail_limit_up": int(counts.get("LIMIT_UP", 0)),
                    "would_fail_cash": int(counts.get("CASH", 0)),
                    "would_fail_exposure": int(counts.get("EXPOSURE", 0)),
                    "would_fail_lot": int(counts.get("LOT", 0)),
                    "would_fail_already_held": int(counts.get("ALREADY_HELD", 0)),
                    "would_fail_other_execution": int(
                        rej_idx.size
                        - would_fill
                        - int(counts.get("LIMIT_UP", 0))
                        - int(counts.get("CASH", 0))
                        - int(counts.get("EXPOSURE", 0))
                        - int(counts.get("LOT", 0))
                        - int(counts.get("ALREADY_HELD", 0))
                    ),
                    "g0_outcomes": counts,
                }
            del result
            gc.collect()
            peak = _stop_if_hot(peak)

    def _mdd_imp(g0: dict, g: dict) -> float | None:
        a, b = g0.get("mdd"), g.get("mdd")
        if not a:
            return None
        return 1.0 - float(b) / float(a)

    def _gate_pass(sel: str, gate: str) -> dict[str, Any]:
        table = tables[gate][sel]
        g0 = portfolios[f"{sel}/G0"]
        g = portfolios[f"{sel}/{gate}"]
        ctrl_l4 = table["l4_total"] / table["opportunities"] if table["opportunities"] else None
        acc_l4 = table["l4_rate_accepted"]
        l4_red = None if not ctrl_l4 else 1.0 - (acc_l4 or 0.0) / ctrl_l4
        edge = _retention(table["edge"]["accepted_20d"], table["edge"]["control_20d"])
        mdd_imp = _mdd_imp(g0, g)
        profit = bool(g.get("profitable_vs_100k"))
        return {
            "l4_reduction": l4_red,
            "edge_retention_20d": edge,
            "mdd_relative_improvement": mdd_imp,
            "profitable": profit,
            "mdd_le_30": bool(g.get("mdd") is not None and g["mdd"] <= 0.30 and profit),
            "pass_primary": bool(
                l4_red is not None and l4_red >= SUCCESS_L4_REDUCTION
                and edge is not None and edge >= SUCCESS_EDGE_RETENTION
                and mdd_imp is not None and mdd_imp >= SUCCESS_MDD_RELATIVE
                and profit
            ),
        }

    checks = {f"{sel}/{g}": _gate_pass(sel, g) for sel in ("S9", "S1") for g in ("G1", "G2")}
    both_g1 = checks["S9/G1"]["pass_primary"] and checks["S1/G1"]["pass_primary"]
    both_g2 = checks["S9/G2"]["pass_primary"] and checks["S1/G2"]["pass_primary"]
    any_primary = any(v["pass_primary"] for v in checks.values())
    l4_cut = any((v["l4_reduction"] or 0.0) >= SUCCESS_L4_REDUCTION for v in checks.values())
    edge_ok = any((v["edge_retention_20d"] or 0.0) >= SUCCESS_EDGE_RETENTION for v in checks.values())
    any_help = any((v["l4_reduction"] or 0.0) > 0 for v in checks.values())
    fwd_auc = roc_auc(y4[forward], p[forward]) if forward.any() else None
    g1_recall = tables["G1"]["ALL"]["l4_recall"]
    if pit["violations"] or (max_symbols is None and not limit_join.get("checked")):
        verdict = "E"
    elif fwd_auc is not None and fwd_auc < 0.55:
        verdict = "D"
    elif both_g1 or both_g2:
        verdict = "A"
    elif any_primary:
        verdict = "C"
    elif l4_cut and not edge_ok:
        verdict = "B"
    elif l4_cut or any_help:
        verdict = "C"
    elif (g1_recall or 0.0) < 0.10:
        verdict = "D"
    else:
        verdict = "C"

    def _reject_sample(gate: str, rej: np.ndarray, thr: float) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for kind, mask in (("rejected", forward & rej), ("accepted", forward & ~rej)):
            for i in np.flatnonzero(mask)[:40]:
                day = market.dates[int(signal_i[i])].isoformat()
                rows.append({
                    "kind": kind,
                    "signal_date": day,
                    "symbol": market.symbols[int(asset_j[i])],
                    "strategy": str(selectors[i]),
                    "predicted_risk": float(p[i]),
                    "frozen_threshold": thr,
                    "gate": gate,
                    "pit_feature_timestamp_max": day,
                })
        return rows

    yearly: dict[str, list[dict[str, Any]]] = {}
    for sel in ("S9", "S1"):
        for gate, rej in (("G0", g0_rej), ("G1", g1_rej), ("G2", g2_rej)):
            port_years = {
                int(row["year"]): row
                for row in (portfolios[f"{sel}/{gate}"].get("year_rows") or [])
            }
            rows = []
            for year in range(2022, 2027):
                m = (years == year) & (selectors == sel)
                acc = m & ~rej
                prow = port_years.get(year) or {}
                rows.append({
                    "year": year,
                    "return": prow.get("return"),
                    "mdd": prow.get("mdd"),
                    "trades": prow.get("trades"),
                    "l4_accepted_rate": None if not acc.any() else float(y4[acc].mean()),
                    "accepted": int(acc.sum()),
                    "opportunities": int(m.sum()),
                })
            yearly[f"{sel}/{gate}"] = rows

    peak = _stop_if_hot(peak)
    payload = {
        "kind": AUDIT,
        "head": head,
        "spec_path": str(SPEC_PATH),
        "spec_sha256": sha,
        "common_model": True,
        "train": spec["train"],
        "forward": spec["forward"],
        "g1_threshold": t1,
        "g2_threshold": t2,
        "train_l4_base": float(y4[train].mean()) if train.any() else None,
        "forward_l4_base": g0_fwd["l4_rate"],
        "feature_names": names,
        "logistic_weights": [
            {"feature": names[i], "weight": float(w[i])}
            for i in range(len(names)) if names[i] != "intercept"
        ],
        "tables": tables,
        "g0_forward": g0_fwd,
        "portfolios": portfolios,
        "reconciliation": recon,
        "year_diagnostics": {str(y): _year_diag(y) for y in range(2017, 2027)},
        "l4_capture": {
            "n_l4": capture["n_l4"],
            "g1_captured": capture["g1_captured"],
            "g2_captured": capture["g2_captured"],
            "g1_fraction": capture["g1_fraction"],
            "g2_fraction": capture["g2_fraction"],
        },
        "l4_capture_sample": capture["rows"],
        "gate_trade_sample": {
            "G1": _reject_sample("G1", g1_rej, t1),
            "G2": _reject_sample("G2", g2_rej, t2),
        },
        "forward_yearly": yearly,
        "checks": checks,
        "verdict": verdict,
        "pit": pit,
        "limit_join": limit_join,
        "later_delisted_retained": later,
        "ticker_cap_absent": True,
        "lot_size": LOT_SIZE,
        "max_exposure": MAX_EXPOSURE,
        "cost_model": "COST_MODEL_PARTIAL",
        "peak_rss_mb": round(max(peak, process_rss_mb()), 1),
        "hygiene_dropped": list(HYGIENE_DROPPED),
        "s9_signals": s9_n,
        "s1_signals": s1_n,
    }
    ResearchCache.default().write_audit(AUDIT, payload)
    return payload


def main() -> int:
    payload = run_study()
    print(json.dumps({
        "spec_sha256": payload["spec_sha256"],
        "g1_threshold": payload["g1_threshold"],
        "g2_threshold": payload["g2_threshold"],
        "forward_l4_base": payload["forward_l4_base"],
        "g1_all": payload["tables"]["G1"]["ALL"],
        "g2_all": payload["tables"]["G2"]["ALL"],
        "verdict": payload["verdict"],
        "peak_rss_mb": payload["peak_rss_mb"],
        "s9_g0_mdd": payload["portfolios"]["S9/G0"]["mdd"],
        "s9_g1_mdd": payload["portfolios"]["S9/G1"]["mdd"],
        "s1_g0_mdd": payload["portfolios"]["S1/G0"]["mdd"],
        "s1_g1_mdd": payload["portfolios"]["S1/G1"]["mdd"],
    }, indent=2, default=str))
    return 0 if payload["pit"]["violations"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

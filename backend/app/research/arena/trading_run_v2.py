"""Trading Arena V2 discovery run. Cache-only. Does not mutate S9/S1 selection."""
from __future__ import annotations

import gc
import json
from inspect import getsource
from typing import Any

import numpy as np

from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.selection_features import regime_of_ew
from app.research.arena.selection_spec import spec_sha256 as selection_spec_sha256
from app.research.arena.trading_exec import matcher_config
from app.research.arena.trading_market import load_trading_market
from app.research.arena.trading_metrics_v2 import summarize_v2
from app.research.arena.trading_portfolio_v2 import s9_cluster_diagnostics, simulate_portfolio_v2
from app.research.arena.trading_run import _adj, _digest, _look_ahead_masks
from app.research.arena.trading_spec import spec_sha256 as trading_v1_spec_sha256
from app.research.arena.trading_spec_v2 import (
    HASH_SEED,
    MATCHED_PAIRS,
    MAX_RSS_STOP_MB,
    S1_SIGNALS_FROZEN,
    S1_STRUCTURES,
    S9_SIGNALS_FROZEN,
    S9_STRUCTURES,
    SELECTION_SHA_FROZEN,
    SPEC_PATH,
    TRADING_V1_SHA_FROZEN,
    require_valid_spec,
    spec_sha256,
    structure_config,
)
from app.research.tushare.cache import ResearchCache
from app.research.tushare.full_market_fill import process_rss_mb

AUDIT = "trading_arena_v2"
EXITS = {
    "X1": {"max_hold_days": 5},
    "X3": {"max_hold_days": 20},
    "X7": {"max_hold_days": 20, "stop_loss_pct": 0.08, "take_profit_pct": 0.20},
}


def _stop_if_hot(peak: float) -> float:
    rss = max(peak, process_rss_mb())
    if rss > MAX_RSS_STOP_MB:
        raise MemoryError(f"peak RSS {rss:.1f} MB exceeded {MAX_RSS_STOP_MB:.0f} MB stop")
    return rss


def _run_structure(market, signal, *, cfg, exit_id, rank_keys, circ_mv, regimes, cluster):
    spec = EXITS[exit_id]
    result = simulate_portfolio_v2(
        market,
        signal,
        selector=cfg["selector"],
        structure_id=cfg["structure_id"],
        priority=cfg["priority"],
        entry_id="E1",
        max_hold_days=int(spec["max_hold_days"]),
        stop_loss_pct=spec.get("stop_loss_pct"),
        take_profit_pct=spec.get("take_profit_pct"),
        tier=float(cfg["tier"]),
        max_positions=int(cfg["max_positions"]),
        throttle_new_per_signal_date=cfg["throttle_new_per_signal_date"],
        rank_keys=rank_keys,
        circ_mv=circ_mv,
        hash_seed=HASH_SEED,
    )
    stats = summarize_v2(
        result.equity_curve,
        result.trades,
        capacity=result.capacity,
        fill_buckets=result.fill_buckets,
        same_bar_ambiguity=result.same_bar_ambiguity,
        execution=result.execution,
        regimes=regimes,
        dates=market.dates,
        cluster=cluster if cfg["selector"] == "S9" else None,
        reentry_after_exit=result.reentry_after_exit,
    )
    stats["structure"] = cfg["structure_id"]
    stats["selector"] = cfg["selector"]
    stats["entry"] = "E1"
    stats["exit"] = exit_id
    stats["sizing"] = cfg["position_id"]
    stats["priority"] = cfg["priority"]
    stats["throttle"] = cfg["throttle_new_per_signal_date"]
    stats["tier"] = cfg["tier"]
    return stats, result


def _slim(row: dict[str, Any]) -> dict[str, Any]:
    keep = [
        "structure", "selector", "entry", "exit", "sizing", "priority", "throttle", "tier",
        "final_nav", "cagr", "mdd", "calmar", "sharpe", "sortino", "profit_factor",
        "win_rate", "payoff", "trades", "avg_holding", "exposure",
        "average_positions", "median_positions", "p90_positions", "maximum_positions",
        "average_exposure", "p90_exposure", "maximum_exposure",
        "largest_single_name_pnl_contribution", "top5_pnl_contribution", "top10_pnl_contribution",
        "largest_single_day_pnl_contribution", "hhi_trade_pnl_by_symbol",
        "positive_years", "years", "year_rows",
        "first_half_profitable", "second_half_profitable", "both_halves_profitable", "first_half", "second_half",
        "remove_best_year_profitable", "remove_top5_profitable", "remove_top10_profitable",
        "qualified", "status", "capacity", "s1_fills_by_bucket", "regime_trades",
        "drawdown_forensic", "reentry_after_exit", "same_bar_ambiguity", "execution",
        "longest_drawdown_days", "avg_win", "avg_loss",
    ]
    return {key: row.get(key) for key in keep}


def _matched_size_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {(row["structure"], row["exit"]): row for row in rows}
    out = []
    for left_id, right_id in MATCHED_PAIRS:
        exits = ["X7", "X3"] if left_id.startswith("S9") else ["X1"]
        for exit_id in exits:
            a = by_key.get((left_id, exit_id))
            b = by_key.get((right_id, exit_id))
            if a is None or b is None:
                continue
            out.append({
                "pair": f"{left_id} vs {right_id}",
                "exit": exit_id,
                "cagr_gain": None if a["cagr"] is None or b["cagr"] is None else b["cagr"] - a["cagr"],
                "mdd_increase": None if a["mdd"] is None or b["mdd"] is None else b["mdd"] - a["mdd"],
                "calmar_change": None if a.get("calmar") is None or b.get("calmar") is None else b["calmar"] - a["calmar"],
                "left": {"structure": left_id, "nav": a["final_nav"], "cagr": a["cagr"], "mdd": a["mdd"], "calmar": a.get("calmar"), "sharpe": a["sharpe"]},
                "right": {"structure": right_id, "nav": b["final_nav"], "cagr": b["cagr"], "mdd": b["mdd"], "calmar": b.get("calmar"), "sharpe": b["sharpe"]},
            })
    return out


def run_trading_arena_v2(*, max_symbols: int | None = None) -> dict[str, Any]:
    spec = require_valid_spec()
    sha = spec_sha256()
    sel_sha = selection_spec_sha256()
    v1_sha = trading_v1_spec_sha256()
    assert sel_sha == SELECTION_SHA_FROZEN
    assert v1_sha == TRADING_V1_SHA_FROZEN
    source = getsource(build_engine_masks)
    assert "ret5 <= -0.12" in source and "ret20 <= -0.15" in source
    assert "rank_circ, elig, 0.10" in source
    market = load_trading_market(max_symbols=max_symbols)
    peak = _stop_if_hot(market.peak_rss_mb)
    raw = market.selection
    adj_close = _adj(raw.close, raw.adj)
    adj_open = _adj(raw.open, raw.adj)
    adj_high = _adj(raw.high, raw.adj)
    adj_low = _adj(raw.low, raw.adj)
    print("features", flush=True)
    feat = prepare_features(
        adj_open=adj_open, adj_high=adj_high, adj_low=adj_low, adj_close=adj_close,
        volume=raw.volume.astype(np.float64), amount=raw.amount.astype(np.float64),
        circ_mv=raw.circ_mv.astype(np.float64), eligible=raw.eligible,
    )
    masks = build_engine_masks(feat)
    s9 = masks["S9"]
    s1 = masks["S1"]
    s9_b = build_engine_masks(feat)["S9"]
    s1_b = build_engine_masks(feat)["S1"]
    s9_repro = bool(np.array_equal(s9, s9_b))
    s1_repro = bool(np.array_equal(s1, s1_b))
    if not s9_repro or not s1_repro:
        raise RuntimeError("selection reproduction failed")
    s9_n = int(s9.sum())
    s1_n = int(s1.sum())
    if max_symbols is None and (s9_n != S9_SIGNALS_FROZEN or s1_n != S1_SIGNALS_FROZEN):
        raise RuntimeError(f"signal count drifted S9={s9_n} S1={s1_n}")
    recovery = np.where(feat.adj_open > 0, feat.adj_close / feat.adj_open - 1.0, np.nan)
    s9_keys = (feat.ret20, feat.ret5, -recovery, feat.rank_circ)
    cluster = s9_cluster_diagnostics(s9)
    ew_close = np.array([
        float(np.nanmean(adj_close[i, raw.eligible[i]])) if raw.eligible[i].any() else np.nan
        for i in range(len(market.dates))
    ], dtype=np.float64)
    regimes = regime_of_ew(ew_close, 120)
    peak = _stop_if_hot(peak)

    costs = matcher_config()
    cost_report = {
        "commission": "fees_pct 0.0002 (2bps) per side",
        "stamp_duty": "unset / 0 (COST_MODEL_PARTIAL)",
        "slippage": "5 bps per side",
        "lot_size": 100,
        "transfer_fee": "not_modeled",
        "buy_cost_pct": costs.buy_cost_pct(),
        "sell_cost_pct": costs.sell_cost_pct(),
        "cost_model_partial": True,
        "flag": "COST_MODEL_PARTIAL",
    }

    rows: list[dict[str, Any]] = []
    for structure_id in S9_STRUCTURES:
        cfg = structure_config(structure_id, spec)
        for exit_id in cfg["exits"]:
            print(f"v2 {structure_id} {exit_id}", flush=True)
            stats, result = _run_structure(
                market, s9, cfg=cfg, exit_id=exit_id, rank_keys=s9_keys,
                circ_mv=feat.circ_mv, regimes=regimes, cluster=cluster,
            )
            rows.append(stats)
            del result
            gc.collect()
            peak = _stop_if_hot(peak)

    for structure_id in S1_STRUCTURES:
        cfg = structure_config(structure_id, spec)
        for exit_id in cfg["exits"]:
            print(f"v2 {structure_id} {exit_id}", flush=True)
            stats, result = _run_structure(
                market, s1, cfg=cfg, exit_id=exit_id, rank_keys=(feat.circ_mv,),
                circ_mv=feat.circ_mv, regimes=regimes, cluster=cluster,
            )
            rows.append(stats)
            del result
            gc.collect()
            peak = _stop_if_hot(peak)

    look_ahead = _look_ahead_masks(market, s9, s1, raw)
    pit_violations = int(look_ahead["selection_mismatches"])
    if pit_violations != 0:
        raise RuntimeError("PIT poison mismatches are not zero")
    peak = _stop_if_hot(peak)

    slim_rows = [_slim(row) for row in rows]
    s9_rows = [row for row in slim_rows if row["selector"] == "S9"]
    s1_rows = [row for row in slim_rows if row["selector"] == "S1"]
    qualified = [row for row in slim_rows if row.get("qualified")]
    qualified.sort(key=lambda row: row["final_nav"], reverse=True)
    disqualified = [row for row in slim_rows if not row.get("qualified")]
    disqualified.sort(key=lambda row: row["final_nav"], reverse=True)
    by_mdd = sorted(slim_rows, key=lambda row: (row["mdd"], -row["final_nav"]))

    payload = {
        "kind": AUDIT,
        "spec_path": str(SPEC_PATH),
        "spec_sha256": sha,
        "selection_spec_sha256": sel_sha,
        "trading_arena_v1_sha256": v1_sha,
        "selection_spec_unchanged": sel_sha == SELECTION_SHA_FROZEN,
        "trading_v1_spec_unchanged": v1_sha == TRADING_V1_SHA_FROZEN,
        "s9_reproduction_exact": s9_repro and s9_n == S9_SIGNALS_FROZEN,
        "s1_reproduction_exact": s1_repro and s1_n == S1_SIGNALS_FROZEN,
        "s9_hash": _digest(s9),
        "s1_hash": _digest(s1),
        "s9_signals": s9_n,
        "s1_signals": s1_n,
        "s9_cluster": {
            "signal_days": cluster["signal_days"],
            "max_names_on_one_day": cluster["max_names_on_one_day"],
            "mean_names_on_signal_day": cluster["mean_names_on_signal_day"],
            "median_names_on_signal_day": cluster["median_names_on_signal_day"],
            "p90_names_on_signal_day": cluster["p90_names_on_signal_day"],
            "distribution": cluster["distribution"],
            "repeat_symbol_share": None if not s9.any() else float(
                1.0 - np.unique(np.argwhere(s9)[:, 1]).size / max(int(s9.sum()), 1)
            ),
        },
        "pit_violations": pit_violations,
        "look_ahead": look_ahead,
        "costs": cost_report,
        "peak_rss_mb": round(peak, 1),
        "regime_filter_used": False,
        "parameter_search": False,
        "systems": slim_rows,
        "s9_table": s9_rows,
        "s1_table": s1_rows,
        "matched_5_vs_10": _matched_size_table(slim_rows),
        "lowest_mdd": None if not by_mdd else {
            "structure": by_mdd[0]["structure"], "exit": by_mdd[0]["exit"],
            "mdd": by_mdd[0]["mdd"], "final_nav": by_mdd[0]["final_nav"], "status": by_mdd[0]["status"],
        },
        "highest_nav_qualified": None if not qualified else {
            "structure": qualified[0]["structure"], "exit": qualified[0]["exit"],
            "final_nav": qualified[0]["final_nav"], "mdd": qualified[0]["mdd"],
        },
        "highest_nav_disqualified": None if not disqualified else {
            "structure": disqualified[0]["structure"], "exit": disqualified[0]["exit"],
            "final_nav": disqualified[0]["final_nav"], "mdd": disqualified[0]["mdd"],
        },
        "gate_changed": False,
        "execution_changed": False,
        "selection_changed": False,
        "spec": spec["arena_id"],
    }
    cache = ResearchCache.default()
    cache.write_audit(AUDIT, payload)
    cache.write_audit("trading_arena_v2_s9", s9_rows)
    cache.write_audit("trading_arena_v2_s1", s1_rows)
    cache.write_audit("trading_arena_v2_matched", payload["matched_5_vs_10"])
    cache.write_audit("trading_arena_v2_red_team", look_ahead)
    return payload


def main() -> int:
    payload = run_trading_arena_v2()
    print(json.dumps({
        "spec_sha256": payload["spec_sha256"],
        "trading_v1_spec_unchanged": payload["trading_v1_spec_unchanged"],
        "selection_spec_unchanged": payload["selection_spec_unchanged"],
        "s9_reproduction_exact": payload["s9_reproduction_exact"],
        "s1_reproduction_exact": payload["s1_reproduction_exact"],
        "pit_violations": payload["pit_violations"],
        "peak_rss_mb": payload["peak_rss_mb"],
        "lowest_mdd": payload.get("lowest_mdd"),
        "highest_nav_qualified": payload.get("highest_nav_qualified"),
        "highest_nav_disqualified": payload.get("highest_nav_disqualified"),
    }, indent=2, default=str))
    if payload["pit_violations"] != 0:
        return 1
    if not payload["s9_reproduction_exact"] or not payload["s1_reproduction_exact"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

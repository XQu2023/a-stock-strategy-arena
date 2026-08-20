"""V2_SLOT_CORRECTED replay. Does not overwrite frozen V2 artifacts or mutate S9/S1."""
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
from app.research.arena.trading_run_v2 import EXITS, _slim, _stop_if_hot
from app.research.arena.trading_spec import spec_sha256 as trading_v1_spec_sha256
from app.research.arena.trading_spec_v2 import (
    HASH_SEED,
    MAX_EXPOSURE,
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

AUDIT = "trading_arena_v2_slot_corrected"
FROZEN_V2_AUDIT = "trading_arena_v2"
WATCH = ("600149.SH", "002827.SZ", "002296.SZ")
V2_SHA_FROZEN = "2900c36a39342ea3b8b06393b69a7d998afa5985377e1ca4335687b9f62cb770"


class _Watch:
    def __init__(self) -> None:
        self.blocks: list[dict] = []
        self.eod: dict[str, dict] = {}

    def __call__(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "sell_blocked" and event.get("symbol") in WATCH:
            self.blocks.append(event)
            return
        if kind == "eod":
            watched = [p for p in event["positions"] if p["symbol"] in WATCH]
            if watched:
                self.eod[event["date"]] = {
                    "cash": event["cash"],
                    "nav": event["nav"],
                    "n_positions": event["n_positions"],
                    "positions": watched,
                }


def _run_structure(market, signal, *, cfg, exit_id, rank_keys, circ_mv, regimes, cluster, audit_hook=None):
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
        audit_hook=audit_hook,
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
    curve = result.equity_curve
    stats["max_curve_exposure"] = max((float(r["exposure"]) for r in curve), default=0.0)
    stats["min_curve_cash"] = min((float(r["cash"]) for r in curve), default=0.0)
    stats["exposure_gt_100_days"] = sum(1 for r in curve if float(r["exposure"]) > MAX_EXPOSURE + 1e-9)
    cap = int(cfg["max_positions"])
    stats["days_holdings_gt_spec_cap"] = sum(1 for r in curve if int(r.get("n_positions") or 0) > cap)
    return stats, result


def _compare(old: dict, new: dict) -> dict[str, Any]:
    old_cap = old.get("capacity") or {}
    new_cap = new.get("capacity") or {}
    old_max = int(old_cap.get("MAX_POSITIONS") or 0)
    fill_delta = int(new_cap.get("fills") or 0) - int(old_cap.get("fills") or 0)
    return {
        "structure": new["structure"],
        "exit": new["exit"],
        "nav_old": old.get("final_nav"),
        "nav_new": new.get("final_nav"),
        "cagr_old": old.get("cagr"),
        "cagr_new": new.get("cagr"),
        "mdd_old": old.get("mdd"),
        "mdd_new": new.get("mdd"),
        "calmar_old": old.get("calmar"),
        "calmar_new": new.get("calmar"),
        "sharpe_old": old.get("sharpe"),
        "sharpe_new": new.get("sharpe"),
        "pf_old": old.get("profit_factor"),
        "pf_new": new.get("profit_factor"),
        "trades_old": old.get("trades"),
        "trades_new": new.get("trades"),
        "exposure_old": old.get("exposure"),
        "exposure_new": new.get("exposure"),
        "avg_holdings_old": old.get("average_positions"),
        "avg_holdings_new": new.get("average_positions"),
        "max_holdings_old": old.get("maximum_positions"),
        "max_holdings_new": new.get("maximum_positions"),
        "positive_years_old": old.get("positive_years"),
        "positive_years_new": new.get("positive_years"),
        "cash_ratio_old": old.get("cash_ratio"),
        "cash_ratio_new": new.get("cash_ratio"),
        "old_max_positions_rejects": old_max,
        "fill_delta": fill_delta,
        "old_no_cash": int(old_cap.get("NO_CASH") or old_cap.get("INSUFFICIENT_CASH") or 0),
        "new_insufficient_cash": int(new_cap.get("INSUFFICIENT_CASH") or new_cap.get("NO_CASH") or 0),
        "old_exposure_limit": int(old_cap.get("EXPOSURE_LIMIT") or 0),
        "new_exposure_limit": int(new_cap.get("EXPOSURE_LIMIT") or 0),
        "old_lot_too_small": int(old_cap.get("LOT_TOO_SMALL") or 0),
        "new_lot_too_small": int(new_cap.get("LOT_TOO_SMALL") or 0),
        "old_already_held": int(old_cap.get("ALREADY_HELD") or 0),
        "new_already_held": int(new_cap.get("ALREADY_HELD") or 0),
        "old_limit_up": int(old_cap.get("LIMIT_UP") or 0),
        "new_limit_up": int(new_cap.get("LIMIT_UP") or 0),
        "old_ineligible": int(old_cap.get("INELIGIBLE") or 0),
        "new_ineligible": int(new_cap.get("INELIGIBLE") or 0),
        "new_gap": int(new_cap.get("GAP") or 0),
        "old_throttle": int(old_cap.get("THROTTLE") or 0),
        "new_throttle": int(new_cap.get("THROTTLE") or 0),
        "new_max_positions": int(new_cap.get("MAX_POSITIONS") or 0),
    }


def _reconstruct(symbol: str, trades: list, watch: _Watch, sessions: list[str]) -> dict[str, Any]:
    matches = [t for t in trades if t.symbol == symbol]
    blocks = [b for b in watch.blocks if b["symbol"] == symbol]
    if not matches and not blocks:
        return {"symbol": symbol, "found": False}
    rows = []
    for trade in matches:
        entry = str(trade.entry_date)
        exit_date = str(trade.exit_date)
        trade_blocks = [b for b in blocks if entry <= str(b["date"]) <= exit_date]
        first = min(trade_blocks, key=lambda b: b["date"]) if trade_blocks else None
        lock_dates = [d for d in sessions if entry <= d <= exit_date]
        mid = lock_dates[len(lock_dates) // 2] if lock_dates else None
        snaps = []
        for label, day in (("entry", entry), ("first_blocked", None if first is None else first["date"]), ("mid", mid)):
            if not day:
                continue
            eod = watch.eod.get(day)
            if eod is None:
                continue
            held = next((p for p in eod["positions"] if p["symbol"] == symbol), None)
            snaps.append({
                "label": label,
                "date": day,
                "market_value": None if held is None else held["market_value"],
                "mark": None if held is None else held["mark"],
                "cash": eod["cash"],
                "nav": eod["nav"],
                "n_holdings": eod["n_positions"],
                "still_held": held is not None,
            })
        lock_start = None if first is None else str(first["date"])
        new_buys = [
            t for t in trades
            if t.symbol != symbol
            and lock_start is not None
            and lock_start <= str(t.entry_date) <= exit_date
        ]
        rows.append({
            "entry_date": entry,
            "entry_price": float(trade.entry_price),
            "shares": float(trade.shares),
            "allocated": float(trade.entry_value),
            "first_blocked_exit_date": None if first is None else first["date"],
            "reason_blocked": None if first is None else first.get("reason"),
            "blocked_sessions": int(trade.blocked_exit_days or 0),
            "eventual_exit_date": exit_date,
            "exit_reason": trade.exit_reason,
            "new_buys_during_lock": len(new_buys),
            "snapshots": snaps,
        })
    return {"symbol": symbol, "found": True, "trades": rows, "blocked_events": len(blocks)}


def run_slot_corrected(*, max_symbols: int | None = None) -> dict[str, Any]:
    spec = require_valid_spec()
    sha = spec_sha256()
    assert sha == V2_SHA_FROZEN
    sel_sha = selection_spec_sha256()
    v1_sha = trading_v1_spec_sha256()
    assert sel_sha == SELECTION_SHA_FROZEN
    assert v1_sha == TRADING_V1_SHA_FROZEN
    source = getsource(build_engine_masks)
    assert "ret5 <= -0.12" in source and "rank_circ, elig, 0.10" in source
    sim_src = getsource(simulate_portfolio_v2)
    assert "len(positions) >= max_positions" not in sim_src
    market = load_trading_market(max_symbols=max_symbols)
    peak = _stop_if_hot(market.peak_rss_mb)
    raw = market.selection
    feat = prepare_features(
        adj_open=_adj(raw.open, raw.adj), adj_high=_adj(raw.high, raw.adj),
        adj_low=_adj(raw.low, raw.adj), adj_close=_adj(raw.close, raw.adj),
        volume=raw.volume.astype(np.float64), amount=raw.amount.astype(np.float64),
        circ_mv=raw.circ_mv.astype(np.float64), eligible=raw.eligible,
    )
    masks = build_engine_masks(feat)
    s9 = masks["S9"]
    s1 = masks["S1"]
    s9_n = int(s9.sum())
    s1_n = int(s1.sum())
    s9_repro = bool(np.array_equal(s9, build_engine_masks(feat)["S9"]))
    s1_repro = bool(np.array_equal(s1, build_engine_masks(feat)["S1"]))
    if max_symbols is None and (s9_n != S9_SIGNALS_FROZEN or s1_n != S1_SIGNALS_FROZEN):
        raise RuntimeError(f"signal count drifted S9={s9_n} S1={s1_n}")
    recovery = np.where(feat.adj_open > 0, feat.adj_close / feat.adj_open - 1.0, np.nan)
    s9_keys = (feat.ret20, feat.ret5, -recovery, feat.rank_circ)
    cluster = s9_cluster_diagnostics(s9)
    ew_close = np.array([
        float(np.nanmean(_adj(raw.close, raw.adj)[i, raw.eligible[i]])) if raw.eligible[i].any() else np.nan
        for i in range(len(market.dates))
    ], dtype=np.float64)
    regimes = regime_of_ew(ew_close, 120)
    costs = matcher_config()
    sessions = [day.isoformat() for day in market.dates[1:]]
    rows: list[dict[str, Any]] = []
    reconstructions: dict[str, Any] = {sym: {} for sym in WATCH}
    neg_cash = 0
    exp_breach = 0
    max_pos_left = 0

    for structure_id in S9_STRUCTURES + S1_STRUCTURES:
        cfg = structure_config(structure_id, spec)
        signal = s9 if cfg["selector"] == "S9" else s1
        keys = s9_keys if cfg["selector"] == "S9" else (feat.circ_mv,)
        for exit_id in cfg["exits"]:
            print(f"slot-corrected {structure_id} {exit_id}", flush=True)
            watch = _Watch()
            stats, result = _run_structure(
                market, signal, cfg=cfg, exit_id=exit_id, rank_keys=keys,
                circ_mv=feat.circ_mv, regimes=regimes, cluster=cluster, audit_hook=watch,
            )
            if int(result.capacity.get("MAX_POSITIONS") or 0) != 0:
                raise RuntimeError("MAX_POSITIONS ticker reject still firing")
            neg_cash += int(result.capacity.get("negative_cash_events") or 0)
            exp_breach += int(stats.get("exposure_gt_100_days") or 0)
            max_pos_left += int(result.capacity.get("MAX_POSITIONS") or 0)
            for symbol in WATCH:
                reconstructions[symbol][f"{structure_id}/{exit_id}"] = _reconstruct(
                    symbol, result.trades, watch, sessions,
                )
            rows.append(stats)
            del result, watch
            gc.collect()
            peak = _stop_if_hot(peak)

    look_ahead = _look_ahead_masks(market, s9, s1, raw)
    pit_violations = int(look_ahead["selection_mismatches"])
    if pit_violations != 0:
        raise RuntimeError("PIT poison mismatches are not zero")
    peak = _stop_if_hot(peak)

    slim_rows = [_slim(row) for row in rows]
    for slim, raw_row in zip(slim_rows, rows, strict=True):
        for key in (
            "median_exposure", "cash_ratio", "days_holdings_gt_20", "days_holdings_gt_10",
            "days_holdings_gt_spec_cap", "max_curve_exposure", "min_curve_cash",
            "exposure_gt_100_days",
        ):
            slim[key] = raw_row.get(key)

    cache = ResearchCache.default()
    frozen_path = cache.root / "audit" / f"{FROZEN_V2_AUDIT}.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8")) if frozen_path.exists() else None
    frozen_by = {}
    if frozen:
        for row in frozen.get("systems") or []:
            frozen_by[(row["structure"], row["exit"])] = row
    comparison = [
        _compare(frozen_by[(row["structure"], row["exit"])], row)
        for row in slim_rows
        if (row["structure"], row["exit"]) in frozen_by
    ]
    old_max_total = sum(int(c["old_max_positions_rejects"]) for c in comparison)
    fill_delta_total = sum(int(c["fill_delta"]) for c in comparison)
    converted_to_cash = sum(max(0, int(c["new_insufficient_cash"]) - int(c["old_no_cash"])) for c in comparison)
    converted_to_exposure = sum(max(0, int(c["new_exposure_limit"]) - int(c["old_exposure_limit"])) for c in comparison)
    converted_to_lot = sum(max(0, int(c["new_lot_too_small"]) - int(c["old_lot_too_small"])) for c in comparison)
    converted_to_already_held = sum(max(0, int(c["new_already_held"]) - int(c["old_already_held"])) for c in comparison)
    converted_to_tradability = sum(
        max(0, int(c["new_limit_up"]) - int(c["old_limit_up"]))
        + max(0, int(c["new_ineligible"]) - int(c["old_ineligible"]))
        + int(c.get("new_gap") or 0)
        for c in comparison
    )
    accounted = fill_delta_total + converted_to_cash + converted_to_exposure + converted_to_lot
    unexplained = old_max_total - accounted

    s9_rows = [row for row in slim_rows if row["selector"] == "S9"]
    s1_rows = [row for row in slim_rows if row["selector"] == "S1"]
    qualified = [row for row in slim_rows if row.get("qualified")]
    qualified.sort(key=lambda row: row["final_nav"], reverse=True)
    by_nav = sorted(slim_rows, key=lambda row: row["final_nav"], reverse=True)
    by_mdd = sorted(slim_rows, key=lambda row: (row["mdd"], -row["final_nav"]))
    p5 = [row for row in slim_rows if abs(float(row["tier"]) - 0.05) < 1e-12]
    p10 = [row for row in slim_rows if abs(float(row["tier"]) - 0.10) < 1e-12]

    payload = {
        "kind": AUDIT,
        "frozen_v2_kind": FROZEN_V2_AUDIT,
        "frozen_v2_sha256": V2_SHA_FROZEN,
        "spec_path": str(SPEC_PATH),
        "spec_sha256": sha,
        "selection_spec_sha256": sel_sha,
        "trading_arena_v1_sha256": v1_sha,
        "selection_spec_unchanged": sel_sha == SELECTION_SHA_FROZEN,
        "trading_v1_spec_unchanged": v1_sha == TRADING_V1_SHA_FROZEN,
        "trading_v2_spec_unchanged": sha == V2_SHA_FROZEN,
        "ticker_count_cap_removed": True,
        "s9_reproduction_exact": s9_repro and s9_n == S9_SIGNALS_FROZEN,
        "s1_reproduction_exact": s1_repro and s1_n == S1_SIGNALS_FROZEN,
        "s9_hash": _digest(s9),
        "s1_hash": _digest(s1),
        "s9_signals": s9_n,
        "s1_signals": s1_n,
        "pit_violations": pit_violations,
        "look_ahead": look_ahead,
        "costs": {
            "commission": "fees_pct 0.0002 (2bps) per side",
            "stamp_duty": "unset / 0 (COST_MODEL_PARTIAL)",
            "slippage": "5 bps per side",
            "lot_size": 100,
            "cost_model_partial": True,
            "flag": "COST_MODEL_PARTIAL",
            "buy_cost_pct": costs.buy_cost_pct(),
            "sell_cost_pct": costs.sell_cost_pct(),
        },
        "invariants": {
            "max_positions_rejects": max_pos_left,
            "negative_cash_events": neg_cash,
            "exposure_gt_100_days": exp_breach,
        },
        "peak_rss_mb": round(max(peak, process_rss_mb()), 1),
        "systems": slim_rows,
        "s9_table": s9_rows,
        "s1_table": s1_rows,
        "comparison": comparison,
        "old_max_positions_total": old_max_total,
        "fill_delta_total": fill_delta_total,
        "converted_to_fills": fill_delta_total,
        "converted_to_insufficient_cash": converted_to_cash,
        "converted_to_exposure": converted_to_exposure,
        "converted_to_lot": converted_to_lot,
        "converted_to_already_held": converted_to_already_held,
        "converted_to_tradability": converted_to_tradability,
        "unexplained_reconciliation": unexplained,
        "reconstructions": reconstructions,
        "lowest_mdd": None if not by_mdd else {
            "structure": by_mdd[0]["structure"], "exit": by_mdd[0]["exit"],
            "mdd": by_mdd[0]["mdd"], "final_nav": by_mdd[0]["final_nav"], "status": by_mdd[0]["status"],
        },
        "highest_nav": None if not by_nav else {
            "structure": by_nav[0]["structure"], "exit": by_nav[0]["exit"],
            "final_nav": by_nav[0]["final_nav"], "mdd": by_nav[0]["mdd"], "status": by_nav[0]["status"],
        },
        "highest_nav_qualified": None if not qualified else {
            "structure": qualified[0]["structure"], "exit": qualified[0]["exit"],
            "final_nav": qualified[0]["final_nav"], "mdd": qualified[0]["mdd"],
        },
        "p5_holdings": {
            "average": None if not p5 else float(np.mean([r["average_positions"] for r in p5])),
            "maximum": None if not p5 else int(max(r["maximum_positions"] for r in p5)),
            "days_gt_20": None if not p5 else int(sum(r.get("days_holdings_gt_20") or 0 for r in p5)),
        },
        "p10_holdings": {
            "average": None if not p10 else float(np.mean([r["average_positions"] for r in p10])),
            "maximum": None if not p10 else int(max(r["maximum_positions"] for r in p10)),
            "days_gt_10": None if not p10 else int(sum(r.get("days_holdings_gt_10") or 0 for r in p10)),
        },
        "frozen_v2_artifact_preserved": frozen_path.exists(),
        "gate_changed": False,
        "execution_changed": False,
        "selection_changed": False,
        "parameter_search": False,
    }
    cache.write_audit(AUDIT, payload)
    cache.write_audit("trading_arena_v2_slot_corrected_s9", s9_rows)
    cache.write_audit("trading_arena_v2_slot_corrected_s1", s1_rows)
    cache.write_audit("trading_arena_v2_slot_corrected_compare", comparison)
    cache.write_audit("trading_arena_v2_slot_corrected_forensics", reconstructions)
    return payload


def main() -> int:
    payload = run_slot_corrected()
    print(json.dumps({
        "spec_sha256": payload["spec_sha256"],
        "trading_v2_spec_unchanged": payload["trading_v2_spec_unchanged"],
        "s9_reproduction_exact": payload["s9_reproduction_exact"],
        "s1_reproduction_exact": payload["s1_reproduction_exact"],
        "pit_violations": payload["pit_violations"],
        "invariants": payload["invariants"],
        "peak_rss_mb": payload["peak_rss_mb"],
        "lowest_mdd": payload["lowest_mdd"],
        "highest_nav": payload["highest_nav"],
        "highest_nav_qualified": payload["highest_nav_qualified"],
        "old_max_positions_total": payload["old_max_positions_total"],
        "fill_delta_total": payload["fill_delta_total"],
        "converted_to_fills": payload["converted_to_fills"],
        "converted_to_insufficient_cash": payload["converted_to_insufficient_cash"],
        "converted_to_exposure": payload["converted_to_exposure"],
        "converted_to_lot": payload["converted_to_lot"],
        "unexplained_reconciliation": payload["unexplained_reconciliation"],
        "frozen_v2_artifact_preserved": payload["frozen_v2_artifact_preserved"],
    }, indent=2, default=str))
    if payload["pit_violations"] != 0:
        return 1
    if payload["invariants"]["max_positions_rejects"] != 0:
        return 1
    if payload["invariants"]["negative_cash_events"] != 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

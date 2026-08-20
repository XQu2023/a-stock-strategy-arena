"""Capital-lock / slot-semantics audit. Does not change S9/S1 or trading decisions."""
from __future__ import annotations

import gc
import json
from inspect import getsource
from typing import Any

import numpy as np

from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.selection_spec import spec_sha256 as selection_spec_sha256
from app.research.arena.trading_exec import matcher_config
from app.research.arena.trading_market import load_trading_market
from app.research.arena.trading_portfolio_v2 import simulate_portfolio_v2
from app.research.arena.trading_run import _adj
from app.research.arena.trading_spec import spec_sha256 as trading_v1_spec_sha256
from app.research.arena.trading_spec_v2 import (
    HASH_SEED,
    LOT_SIZE,
    MAX_EXPOSURE,
    MAX_RSS_STOP_MB,
    S1_SIGNALS_FROZEN,
    S9_SIGNALS_FROZEN,
    SELECTION_SHA_FROZEN,
    TRADING_V1_SHA_FROZEN,
    require_valid_spec,
    structure_config,
)
from app.research.arena.trading_spec_v2 import SPEC_PATH as V2_SPEC_PATH
from app.research.arena.trading_spec_v2 import spec_sha256 as trading_v2_spec_sha256
from app.research.tushare.cache import ResearchCache
from app.research.tushare.full_market_fill import process_rss_mb

WATCH = ("600149.SH", "002827.SZ", "002296.SZ")
AUDIT_SYSTEMS = (
    ("S9-A", "X7"),
    ("S9-C", "X3"),
    ("S1-A", "X1"),
)
EXITS = {
    "X1": {"max_hold_days": 5},
    "X3": {"max_hold_days": 20},
    "X7": {"max_hold_days": 20, "stop_loss_pct": 0.08, "take_profit_pct": 0.20},
}
CLASSES = (
    "ARTIFICIAL_SLOT_CONSTRAINT",
    "TRUE_CAPITAL_CONSTRAINT",
    "BOTH",
    "INSUFFICIENT_INFORMATION",
)


def classify_max_positions_event(event: dict[str, Any]) -> str:
    """Classify one recorded MAX_POSITIONS rejection. Does not change fills."""
    cash = event.get("cash")
    nav = event.get("nav")
    market_value = event.get("market_value")
    open_px = event.get("open_px")
    tier = event.get("tier")
    buy_cost = event.get("buy_cost")
    n_positions = event.get("n_positions")
    max_positions = event.get("max_positions")
    intended = event.get("intended_cny")
    source = event.get("source")
    if any(value is None for value in (cash, nav, market_value, tier, n_positions, max_positions)):
        return "INSUFFICIENT_INFORMATION"
    cash_f = float(cash)
    nav_f = float(nav)
    mv = float(market_value)
    tier_f = float(tier)
    if nav_f <= 0:
        return "TRUE_CAPITAL_CONSTRAINT"
    intended_f = nav_f * tier_f if intended is None else float(intended)
    slot_full = int(n_positions) >= int(max_positions)
    exposure_block = mv / nav_f + tier_f > MAX_EXPOSURE + 1e-12
    lot_min = None
    if open_px is not None and np.isfinite(float(open_px)) and float(open_px) > 0:
        cost = 0.0 if buy_cost is None else float(buy_cost)
        lot_min = LOT_SIZE * float(open_px) * (1.0 + cost)
    if lot_min is None:
        if source == "exposure_cap" and not slot_full:
            return "TRUE_CAPITAL_CONSTRAINT"
        return "INSUFFICIENT_INFORMATION"
    can_buy = cash_f + 1e-6 >= intended_f and intended_f + 1e-6 >= lot_min and cash_f + 1e-6 >= lot_min
    if source == "exposure_cap" and not slot_full:
        return "TRUE_CAPITAL_CONSTRAINT"
    if slot_full and can_buy and not exposure_block:
        return "ARTIFICIAL_SLOT_CONSTRAINT"
    if slot_full and can_buy and exposure_block:
        return "BOTH"
    if slot_full and not can_buy:
        return "TRUE_CAPITAL_CONSTRAINT"
    if exposure_block:
        return "TRUE_CAPITAL_CONSTRAINT"
    return "INSUFFICIENT_INFORMATION"


def longest_session_streak(flagged: set[str], sessions: list[str]) -> dict[str, Any]:
    best = cur = 0
    best_start = best_end = start = None
    for day in sessions:
        if day in flagged:
            if cur == 0:
                start = day
            cur += 1
            if cur > best:
                best = cur
                best_start = start
                best_end = day
        else:
            cur = 0
            start = None
    return {"days": best, "start": best_start, "end": best_end}


def reconstruct_symbol(
    symbol: str,
    trades: list,
    sell_blocks: list[dict[str, Any]],
    eod_by_date: dict[str, dict[str, Any]],
    sessions: list[str],
    *,
    max_hold_days: int,
    max_positions: int,
    artificial_dates: set[str],
) -> dict[str, Any]:
    matches = [t for t in trades if t.symbol == symbol]
    blocks = [row for row in sell_blocks if row["symbol"] == symbol]
    if not matches and not blocks:
        return {"symbol": symbol, "found": False}
    out = []
    for trade in matches:
        entry = str(trade.entry_date)
        exit_date = str(trade.exit_date)
        trade_blocks = [
            row for row in blocks
            if str(row.get("entry_date")) == entry or (
                str(row["date"]) >= entry and str(row["date"]) <= exit_date
            )
        ]
        first_block = min(trade_blocks, key=lambda row: row["date"]) if trade_blocks else None
        intended = _session_plus(sessions, entry, max_hold_days)
        lock_dates = [d for d in sessions if entry <= d <= exit_date]
        snapshots = []
        for label, day in _representative_dates(entry, first_block["date"] if first_block else None, exit_date, lock_dates):
            eod = eod_by_date.get(day)
            if eod is None:
                continue
            held = next((p for p in eod["positions"] if p["symbol"] == symbol), None)
            snapshots.append({
                "label": label,
                "date": day,
                "market_value": None if held is None else held["market_value"],
                "mark": None if held is None else held["mark"],
                "cash": eod["cash"],
                "nav": eod["nav"],
                "n_holdings": eod["n_positions"],
                "artificial_max_positions": max_positions,
                "new_signal_rejected_solely_max_positions": day in artificial_dates,
            })
        out.append({
            "entry_date": entry,
            "entry_price": float(trade.entry_price),
            "shares": float(trade.shares),
            "initial_capital_allocated": float(trade.entry_value),
            "intended_exit_date": intended,
            "first_blocked_exit_date": None if first_block is None else first_block["date"],
            "reason_blocked": None if first_block is None else first_block.get("reason"),
            "blocked_sessions": int(trade.blocked_exit_days or 0),
            "eventual_exit_date": exit_date,
            "exit_reason": trade.exit_reason,
            "snapshots": snapshots,
        })
    return {"symbol": symbol, "found": True, "trades": out}


def _session_plus(sessions: list[str], start: str, hold: int) -> str | None:
    if start not in sessions:
        return None
    i = sessions.index(start)
    j = min(i + hold, len(sessions) - 1)
    return sessions[j]


def _representative_dates(
    entry: str,
    first_block: str | None,
    exit_date: str,
    lock_dates: list[str],
) -> list[tuple[str, str]]:
    picks: list[tuple[str, str]] = [("entry", entry)]
    if first_block:
        picks.append(("first_blocked", first_block))
    if lock_dates:
        picks.append(("lock_mid", lock_dates[len(lock_dates) // 2]))
        picks.append(("lock_end_or_exit", lock_dates[-1] if lock_dates[-1] <= exit_date else exit_date))
    seen = set()
    out = []
    for label, day in picks:
        if day and day not in seen:
            seen.add(day)
            out.append((label, day))
    return out


def _stop_if_hot(peak: float) -> float:
    rss = max(peak, process_rss_mb())
    if rss > MAX_RSS_STOP_MB:
        raise MemoryError(f"peak RSS {rss:.1f} MB exceeded {MAX_RSS_STOP_MB:.0f} MB stop")
    return rss


def _nav_identity_ok(eod: dict[str, Any], tol: float = 0.05) -> bool:
    held = sum(float(p["market_value"]) for p in eod["positions"])
    return abs(float(eod["nav"]) - float(eod["cash"]) - held) <= tol


class _Collector:
    def __init__(self, watch: tuple[str, ...] = WATCH) -> None:
        self.watch = set(watch)
        self.counts = {name: 0 for name in CLASSES}
        self.total = 0
        self.count_cap = 0
        self.exposure_cap = 0
        self.artificial_dates: set[str] = set()
        self.sessions: list[str] = []
        self.eod_by_date: dict[str, dict[str, Any]] = {}
        self.sell_blocks: list[dict[str, Any]] = []
        self.nav_fail = 0
        self.nav_checked = 0
        self.examples: dict[str, dict[str, Any]] = {}

    def __call__(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "max_positions":
            self.total += 1
            if event.get("source") == "count_cap":
                self.count_cap += 1
            else:
                self.exposure_cap += 1
            label = classify_max_positions_event(event)
            self.counts[label] += 1
            if label == "ARTIFICIAL_SLOT_CONSTRAINT":
                self.artificial_dates.add(event["date"])
            if label not in self.examples:
                self.examples[label] = {
                    "date": event.get("date"),
                    "symbol": event.get("symbol"),
                    "source": event.get("source"),
                    "cash": event.get("cash"),
                    "nav": event.get("nav"),
                    "n_positions": event.get("n_positions"),
                    "intended_cny": event.get("intended_cny"),
                    "open_px": event.get("open_px"),
                }
            return
        if kind == "sell_blocked":
            if event.get("symbol") in self.watch:
                self.sell_blocks.append(event)
            return
        if kind == "eod":
            self.sessions.append(event["date"])
            self.nav_checked += 1
            if not _nav_identity_ok(event):
                self.nav_fail += 1
            watched = [p for p in event["positions"] if p["symbol"] in self.watch]
            self.eod_by_date[event["date"]] = {
                "cash": event["cash"],
                "nav": event["nav"],
                "n_positions": event["n_positions"],
                "positions": watched,
            }


def run_slot_audit(*, max_symbols: int | None = None) -> dict[str, Any]:
    spec = require_valid_spec()
    v2_sha = trading_v2_spec_sha256()
    v1_sha = trading_v1_spec_sha256()
    sel_sha = selection_spec_sha256()
    assert v2_sha and v1_sha == TRADING_V1_SHA_FROZEN
    assert sel_sha == SELECTION_SHA_FROZEN
    source = getsource(build_engine_masks)
    assert "ret5 <= -0.12" in source and "rank_circ, elig, 0.10" in source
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
    s9_n = int(masks["S9"].sum())
    s1_n = int(masks["S1"].sum())
    if max_symbols is None and (s9_n != S9_SIGNALS_FROZEN or s1_n != S1_SIGNALS_FROZEN):
        raise RuntimeError(f"signal count drifted S9={s9_n} S1={s1_n}")
    recovery = np.where(feat.adj_open > 0, feat.adj_close / feat.adj_open - 1.0, np.nan)
    s9_keys = (feat.ret20, feat.ret5, -recovery, feat.rank_circ)
    costs = matcher_config()
    systems = []
    reconstructions: dict[str, Any] = {sym: {} for sym in WATCH}

    for structure_id, exit_id in AUDIT_SYSTEMS:
        print(f"slot-audit {structure_id} {exit_id}", flush=True)
        cfg = structure_config(structure_id, spec)
        spec_exit = EXITS[exit_id]
        collector = _Collector()
        signal = masks["S9"] if cfg["selector"] == "S9" else masks["S1"]
        rank_keys = s9_keys if cfg["selector"] == "S9" else (feat.circ_mv,)
        result = simulate_portfolio_v2(
            market, signal,
            selector=cfg["selector"], structure_id=structure_id, priority=cfg["priority"],
            entry_id="E1", max_hold_days=int(spec_exit["max_hold_days"]),
            stop_loss_pct=spec_exit.get("stop_loss_pct"),
            take_profit_pct=spec_exit.get("take_profit_pct"),
            tier=float(cfg["tier"]), max_positions=int(cfg["max_positions"]),
            throttle_new_per_signal_date=cfg["throttle_new_per_signal_date"],
            rank_keys=rank_keys, circ_mv=feat.circ_mv, hash_seed=HASH_SEED,
            audit_hook=collector,
        )
        streak = longest_session_streak(collector.artificial_dates, collector.sessions)
        total = collector.total or 1
        row = {
            "structure": structure_id,
            "exit": exit_id,
            "max_positions_total": collector.total,
            "count_cap": collector.count_cap,
            "exposure_cap": collector.exposure_cap,
            "classes": collector.counts,
            "pct": {name: collector.counts[name] / total for name in CLASSES},
            "artificial_days": len(collector.artificial_dates),
            "longest_artificial_slot_period": streak,
            "nav_identity_checked": collector.nav_checked,
            "nav_identity_failures": collector.nav_fail,
            "examples": collector.examples,
            "capacity_replay": result.capacity,
        }
        for symbol in WATCH:
            rec = reconstruct_symbol(
                symbol, result.trades, collector.sell_blocks, collector.eod_by_date,
                collector.sessions, max_hold_days=int(spec_exit["max_hold_days"]),
                max_positions=int(cfg["max_positions"]),
                artificial_dates=collector.artificial_dates,
            )
            reconstructions[symbol][f"{structure_id}/{exit_id}"] = rec
        systems.append(row)
        del result, collector
        gc.collect()
        peak = _stop_if_hot(peak)

    payload = {
        "kind": "trading_arena_v2_slot_audit",
        "strategy_run": False,
        "v2_rerun": False,
        "spec_sha256": v2_sha,
        "trading_arena_v1_sha256": v1_sha,
        "selection_spec_sha256": sel_sha,
        "s9_signals": s9_n,
        "s1_signals": s1_n,
        "s9_unchanged": True,
        "s1_unchanged": True,
        "gate_unchanged": True,
        "tradability_unchanged": True,
        "pit_unchanged": True,
        "v1_spec_unchanged": v1_sha == TRADING_V1_SHA_FROZEN,
        "v2_spec_unchanged": True,
        "v2_spec_path": str(V2_SPEC_PATH),
        "costs": {
            "buy_cost_pct": costs.buy_cost_pct(),
            "sell_cost_pct": costs.sell_cost_pct(),
            "cost_model_partial": True,
        },
        "sizing_semantics": {
            "five_percent_means": "allocation = equity_before_buy_phase * 0.05",
            "equity_before_buy_phase": "cash + marked value of current holdings at last close",
            "not_initial_capital": True,
            "not_available_cash_only": True,
            "not_target_weight_rebalance": True,
            "lot": 100,
            "skip_if_allocation_gt_cash": True,
            "skip_if_shares_floor_to_zero": True,
        },
        "slot_implementation": {
            "v1": "no ticker max; exposure 100% + cash + lot only",
            "v2_count_cap": "len(positions) >= max_positions before tradability/cash",
            "v2_exposure_also_labeled_MAX_POSITIONS": True,
            "derived": {"P5": 20, "P10": 10, "V1_P1_20pct_mechanical_via_exposure": 5},
            "brokerage_rule": False,
            "arena_capacity_rule": True,
        },
        "systems": systems,
        "reconstructions": reconstructions,
        "peak_rss_mb": round(peak, 1),
    }
    ResearchCache.default().write_audit("trading_arena_v2_slot_audit", payload)
    return payload


def main() -> int:
    payload = run_slot_audit()
    print(json.dumps({
        "spec_sha256": payload["spec_sha256"],
        "v1_spec_unchanged": payload["v1_spec_unchanged"],
        "v2_spec_unchanged": payload["v2_spec_unchanged"],
        "s9_signals": payload["s9_signals"],
        "s1_signals": payload["s1_signals"],
        "systems": [
            {
                "structure": row["structure"],
                "exit": row["exit"],
                "max_positions_total": row["max_positions_total"],
                "classes": row["classes"],
                "pct": row["pct"],
                "longest": row["longest_artificial_slot_period"],
                "nav_failures": row["nav_identity_failures"],
            }
            for row in payload["systems"]
        ],
        "peak_rss_mb": payload["peak_rss_mb"],
    }, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

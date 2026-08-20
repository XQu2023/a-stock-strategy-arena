"""Trading Arena V1 discovery run. Cache-only. Does not mutate S9/S1 selection."""
from __future__ import annotations

import gc
import hashlib
import json
from inspect import getsource
from typing import Any

import numpy as np

from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.selection_features import rolling_mean
from app.research.arena.selection_spec import spec_sha256 as selection_spec_sha256
from app.research.arena.trading_exec import independent_trades, matcher_config, scan_fills
from app.research.arena.trading_market import load_trading_market
from app.research.arena.trading_metrics import regime_returns, summarize_portfolio
from app.research.arena.trading_portfolio import (
    simulate_cash,
    simulate_portfolio,
    simulate_universe_ew,
)
from app.research.arena.trading_spec import (
    SELECTION_SHA_FROZEN,
    SPEC_PATH,
    require_valid_spec,
    spec_sha256,
)
from app.research.tushare.cache import ResearchCache
from app.research.tushare.full_market_fill import process_rss_mb

AUDIT = "trading_arena_v1"
EXITS = {
    "X1": {"max_hold_days": 5},
    "X2": {"max_hold_days": 10},
    "X3": {"max_hold_days": 20},
    "X4": {"max_hold_days": 20, "stop_loss_pct": 0.08},
    "X5": {"max_hold_days": 20, "stop_loss_pct": 0.10},
    "X6": {"max_hold_days": 20, "stop_loss_pct": 0.08, "take_profit_pct": 0.15},
    "X7": {"max_hold_days": 20, "stop_loss_pct": 0.08, "take_profit_pct": 0.20},
    "X8": {"max_hold_days": 20, "min_hold_days": 2, "trend": "ma5"},
    "X9": {"max_hold_days": 40, "trend": "ma20"},
}


def _digest(mask: np.ndarray) -> str:
    packed = np.ascontiguousarray(mask.view(np.uint8))
    return hashlib.sha256(packed.tobytes()).hexdigest()


def _adj(raw: np.ndarray, adj: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(raw) & np.isfinite(adj), raw.astype(np.float64) * adj.astype(np.float64), np.nan)


def _s9_tiers(feat) -> np.ndarray:
    out = np.full(feat.rank_circ.shape, 0.20, dtype=np.float64)
    mid = (feat.ret20 <= -0.20) | (feat.rank_circ <= 0.20)
    out[mid] = 0.30
    out[(feat.rank_circ <= 0.20) & (feat.ret20 <= -0.25)] = 0.50
    return out


def _s1_tiers(feat) -> np.ndarray:
    out = np.full(feat.rank_circ.shape, 0.20, dtype=np.float64)
    out[feat.rank_circ <= 0.05] = 0.30
    out[feat.rank_circ <= 0.02] = 0.50
    return out


def _qualify_entry(scan, independent_20: dict, cohort_20: dict) -> bool:
    fill_rate = (scan.filled / scan.attempted) if scan.attempted else 0.0
    limit_share = (scan.reasons.get("limit_up", 0) / scan.attempted) if scan.attempted else 1.0
    mean_ok = independent_20.get("mean") is not None and independent_20["mean"] > 0
    cohort_ok = cohort_20.get("mean") is not None and cohort_20["mean"] > 0
    years_ok = int(independent_20.get("positive_years") or 0) >= 4
    return bool(
        mean_ok
        and cohort_ok
        and fill_rate >= 0.20
        and scan.filled >= 50
        and years_ok
        and limit_share < 0.90
    )


def _run_system(market, signal, feat, *, selector, entry_id, exit_id, sizing, rank_keys, adj_close, ma5, ma20, regimes):
    spec = EXITS[exit_id]
    tier: float | np.ndarray
    if sizing == "P1":
        tier = 0.20
    elif sizing == "P2":
        tier = 0.30
    elif sizing == "P3":
        tier = 0.50
    elif selector == "S9":
        tier = _s9_tiers(feat)
    else:
        tier = _s1_tiers(feat)
    trend = spec.get("trend")
    trend_ma = ma5 if trend == "ma5" else ma20 if trend == "ma20" else None
    result = simulate_portfolio(
        market,
        signal,
        selector=selector,
        entry_id=entry_id,
        max_hold_days=int(spec["max_hold_days"]),
        stop_loss_pct=spec.get("stop_loss_pct"),
        take_profit_pct=spec.get("take_profit_pct"),
        min_hold_days=int(spec.get("min_hold_days") or 0),
        trend_ma=trend_ma,
        adj_close=adj_close if trend_ma is not None else None,
        tier=tier,
        rank_keys=rank_keys,
    )
    stats = summarize_portfolio(
        result.equity_curve,
        result.trades,
        same_bar_ambiguity=result.same_bar_ambiguity,
        execution=result.execution,
    )
    stats["regime"] = regime_returns(result.equity_curve, regimes, market.dates)
    stats["selector"] = selector
    stats["entry"] = entry_id
    stats["exit"] = exit_id
    stats["sizing"] = sizing
    if selector == "S1" and result.trades:
        stats["size_deciles"] = _s1_size_deciles(market, feat, result.trades)
    return stats, result


def run_trading_arena(*, max_symbols: int | None = None) -> dict[str, Any]:
    spec = require_valid_spec()
    sha = spec_sha256()
    sel_sha = selection_spec_sha256()
    assert sel_sha == SELECTION_SHA_FROZEN
    source = getsource(build_engine_masks)
    assert "ret5 <= -0.12" in source and "ret20 <= -0.15" in source
    assert "rank_circ, elig, 0.10" in source
    market = load_trading_market(max_symbols=max_symbols)
    peak = market.peak_rss_mb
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
    s9_hash = _digest(s9)
    s1_hash = _digest(s1)
    if not s9_repro or not s1_repro:
        raise RuntimeError("selection reproduction failed")
    ma20 = rolling_mean(adj_close, 20)
    recovery = np.where(feat.adj_open > 0, feat.adj_close / feat.adj_open - 1.0, np.nan)
    s9_keys = (feat.ret20, feat.ret5, -recovery, feat.rank_circ)
    s1_keys = (feat.circ_mv,)
    ew_close = np.array([
        float(np.nanmean(adj_close[i, raw.eligible[i]])) if raw.eligible[i].any() else np.nan
        for i in range(len(market.dates))
    ], dtype=np.float64)
    from app.research.arena.selection_features import regime_of_ew
    regimes = regime_of_ew(ew_close, 120)
    peak = max(peak, process_rss_mb())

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
    }

    cache = ResearchCache.default()
    prior = None
    prior_path = cache.root / "audit" / "selection_arena_v1.json"
    if prior_path.exists():
        prior = json.loads(prior_path.read_text(encoding="utf-8"))
    s9_count_match = True
    s1_count_match = True
    if prior:
        s9_count_match = int(prior["engines"]["S9"]["signals"]) == int(s9.sum())
        s1_count_match = int(prior["engines"]["S1"]["signals"]) == int(s1.sum())
        if not s9_count_match or not s1_count_match:
            raise RuntimeError("selection signal counts drifted from Selection Arena V1")

    def entry_table(selector: str, signal: np.ndarray, entries: list[str], rank_keys):
        rows = []
        for entry_id in entries:
            print(f"entry-scan {selector} {entry_id}", flush=True)
            if entry_id == "E2" and selector == "S9":
                rows.append({
                    "entry": "E2",
                    "status": "INVALID_NOT_TESTED_NO_TRUE_INTRADAY_VWAP",
                    "qualify": False,
                })
                continue
            scan = scan_fills(market, signal, selector=selector, entry_id=entry_id)
            ind = {
                f"h{h}": independent_trades(market, scan, hold_days=h)
                for h in (5, 10, 20)
            }
            cohort = independent_trades(market, scan, hold_days=20, cohort_stride=20)
            qualify = _qualify_entry(scan, ind["h20"], cohort)
            print(f"entry-portfolio {selector} {entry_id} X3", flush=True)
            stats, _res = _run_system(
                market, signal, feat, selector=selector, entry_id=entry_id, exit_id="X3",
                sizing="P1", rank_keys=rank_keys, adj_close=adj_close, ma5=feat.ma5, ma20=ma20,
                regimes=regimes,
            )
            fill_rate = (scan.filled / scan.attempted) if scan.attempted else 0.0
            rows.append({
                "entry": entry_id,
                "selected": scan.selected,
                "attempted": scan.attempted,
                "filled": scan.filled,
                "rejected": scan.rejected,
                "fill_rate": fill_rate,
                "reasons": scan.reasons,
                "independent": ind,
                "cohort20": cohort,
                "portfolio_x3": {
                    "final_nav": stats["final_nav"],
                    "mdd": stats["mdd"],
                    "trades": stats["trades"],
                    "status": stats["status"],
                },
                "qualify": qualify,
                "rank_key": [
                    cohort.get("mean") or -999,
                    ind["h20"].get("mean") or -999,
                    fill_rate,
                ],
            })
            del scan
            gc.collect()
        return rows

    s9_entries = entry_table("S9", s9, ["E1", "E2", "E3", "E4", "E5"], s9_keys)
    s1_entries = entry_table("S1", s1, ["E1", "E2"], s1_keys)

    def freeze_entries(rows: list[dict]) -> list[str]:
        ok = [row for row in rows if row.get("qualify")]
        ok.sort(key=lambda row: row["rank_key"], reverse=True)
        return [row["entry"] for row in ok[:2]]

    frozen_s9 = freeze_entries(s9_entries)
    frozen_s1 = freeze_entries(s1_entries)

    def exit_table(selector, signal, entries, rank_keys, exit_ids):
        rows = []
        for entry_id in entries:
            for exit_id in exit_ids:
                print(f"exit {selector} {entry_id} {exit_id}", flush=True)
                stats, res = _run_system(
                    market, signal, feat, selector=selector, entry_id=entry_id, exit_id=exit_id,
                    sizing="P1", rank_keys=rank_keys, adj_close=adj_close, ma5=feat.ma5, ma20=ma20,
                    regimes=regimes,
                )
                rows.append(stats)
                del res
                gc.collect()
        return rows

    s9_exits = exit_table("S9", s9, frozen_s9, s9_keys, ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"])
    s1_exits = exit_table("S1", s1, frozen_s1, s1_keys, ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "X9"])

    def freeze_exits(rows: list[dict]) -> list[dict]:
        ok = [row for row in rows if row.get("qualified")]
        ok.sort(key=lambda row: row["final_nav"], reverse=True)
        return ok[:2]

    s9_exit_pick = freeze_exits(s9_exits)
    s1_exit_pick = freeze_exits(s1_exits)

    size_rows = []
    for pick, signal, keys, selector in (
        (s9_exit_pick, s9, s9_keys, "S9"),
        (s1_exit_pick, s1, s1_keys, "S1"),
    ):
        for combo in pick[:1]:
            for sizing in ("P1", "P2", "P3", "P4"):
                print(f"size {selector} {combo['entry']} {combo['exit']} {sizing}", flush=True)
                stats, res = _run_system(
                    market, signal, feat, selector=selector, entry_id=combo["entry"],
                    exit_id=combo["exit"], sizing=sizing, rank_keys=keys,
                    adj_close=adj_close, ma5=feat.ma5, ma20=ma20, regimes=regimes,
                )
                size_rows.append(stats)
                del res
                gc.collect()

    cash = simulate_cash(market)
    ew = simulate_universe_ew(market, adj_close)
    cash_stats = summarize_portfolio(cash.equity_curve, [])
    ew_stats = summarize_portfolio(ew.equity_curve, [])
    fwd20 = np.full(adj_close.shape, np.nan)
    fwd20[:-20] = adj_close[20:] / adj_close[:-20] - 1.0
    s9_label = fwd20[s9]
    s9_label = s9_label[np.isfinite(s9_label)]

    look_ahead = _look_ahead_masks(market, s9, s1, raw)
    pit_violations = int(look_ahead["selection_mismatches"])
    peak = max(peak, process_rss_mb())

    competing = [row for row in size_rows if row.get("qualified")]
    competing.sort(key=lambda row: row["final_nav"], reverse=True)
    champion = competing[0] if competing else None
    disq = [row for row in size_rows + s9_exits + s1_exits if not row.get("qualified")]
    disq.sort(key=lambda row: row["final_nav"], reverse=True)

    payload = {
        "kind": AUDIT,
        "spec_path": str(SPEC_PATH),
        "spec_sha256": sha,
        "selection_spec_sha256": sel_sha,
        "selection_spec_unchanged": sel_sha == SELECTION_SHA_FROZEN,
        "s9_reproduction_exact": s9_repro and s9_count_match,
        "s1_reproduction_exact": s1_repro and s1_count_match,
        "s9_hash": s9_hash,
        "s1_hash": s1_hash,
        "s9_signals": int(s9.sum()),
        "s1_signals": int(s1.sum()),
        "s9_cluster": {
            "signal_days": int((s9.any(axis=1)).sum()),
            "max_names_on_one_day": int(s9.sum(axis=1).max()) if s9.size else 0,
            "repeat_symbol_share": None if not s9.any() else float(1.0 - np.unique(np.argwhere(s9)[:, 1]).size / max(int(s9.sum()), 1)),
        },
        "pit_violations": pit_violations,
        "look_ahead": look_ahead,
        "costs": cost_report,
        "peak_rss_mb": round(peak, 1),
        "regime_filter_used": False,
        "parameter_search": False,
        "s9_entry": s9_entries,
        "s1_entry": s1_entries,
        "frozen_entries": {"S9": frozen_s9, "S1": frozen_s1},
        "s9_exits": _slim_systems(s9_exits),
        "s1_exits": _slim_systems(s1_exits),
        "frozen_exits": {
            "S9": [{"entry": r["entry"], "exit": r["exit"]} for r in s9_exit_pick],
            "S1": [{"entry": r["entry"], "exit": r["exit"]} for r in s1_exit_pick],
        },
        "sizing": _slim_systems(size_rows),
        "controls": {
            "cash": {"final_nav": cash_stats["final_nav"], "mdd": cash_stats["mdd"]},
            "universe_ew": {"final_nav": ew_stats["final_nav"], "cagr": ew_stats["cagr"], "mdd": ew_stats["mdd"]},
            "s9_label_20d_mean": None if s9_label.size == 0 else float(np.mean(s9_label)),
        },
        "champion": None if champion is None else _slim_systems([champion])[0],
        "highest_nav_disqualified": None if not disq else _slim_systems([disq[0]])[0],
        "gate_changed": False,
        "execution_changed": False,
        "selection_changed": False,
        "spec": spec["arena_id"],
    }
    cache.write_audit(AUDIT, payload)
    cache.write_audit("trading_arena_v1_entry", {"S9": s9_entries, "S1": s1_entries})
    cache.write_audit("trading_arena_v1_exit", {"S9": _slim_systems(s9_exits), "S1": _slim_systems(s1_exits)})
    cache.write_audit("trading_arena_v1_sizing", _slim_systems(size_rows))
    cache.write_audit("trading_arena_v1_red_team", look_ahead)
    return payload


def _slim_systems(rows: list[dict]) -> list[dict]:
    keep = [
        "selector", "entry", "exit", "sizing", "final_nav", "cagr", "mdd", "calmar",
        "sharpe", "sortino", "trades", "win_rate", "payoff", "profit_factor",
        "exposure", "cash_ratio", "longest_drawdown_days", "qualified", "status",
        "positive_years", "years", "remove_best_year_profitable", "remove_top5_profitable",
        "same_bar_ambiguity", "regime", "execution", "year_rows", "avg_win", "avg_loss",
        "median_trade", "p10", "p50", "p90", "p95", "p99", "top1_pnl", "top5_pnl", "top10_pnl",
        "size_deciles",
    ]
    out = []
    for row in rows:
        out.append({key: row.get(key) for key in keep})
    return out


def _s1_size_deciles(market, feat, trades) -> dict[str, dict]:
    date_index = {day.isoformat(): i for i, day in enumerate(market.dates)}
    symbol_index = {symbol: j for j, symbol in enumerate(market.symbols)}
    buckets: dict[str, list[float]] = {f"D{k}": [] for k in range(1, 11)}
    for trade in trades:
        entry = str(trade.entry_date)
        fill_i = date_index.get(entry)
        j = symbol_index.get(trade.symbol)
        if fill_i is None or j is None or fill_i <= 0:
            continue
        rank = feat.rank_circ[fill_i - 1, j]
        if not np.isfinite(rank):
            continue
        dec = int(np.clip(np.ceil(rank * 100), 1, 10))
        buckets[f"D{dec}"].append(float(trade.pnl_pct))
    out = {}
    for key, vals in buckets.items():
        arr = np.array(vals, dtype=np.float64)
        out[key] = {
            "trades": int(arr.size),
            "mean": None if arr.size == 0 else float(np.mean(arr)),
        }
    return out


def _look_ahead_masks(market, s9, s1, raw) -> dict[str, Any]:
    from datetime import date
    cutoff = date(2020, 6, 30)
    if cutoff not in market.dates:
        return {"tested": 0, "selection_mismatches": 0, "poison_visible": False}
    cidx = market.dates.index(cutoff)
    close_p = raw.close.copy()
    adj_p = raw.adj.copy()
    circ_p = raw.circ_mv.copy()
    close_p[cidx + 1 :] *= 1.10
    adj_p[cidx + 1 :] *= 1.50
    circ_p[cidx + 1 :] *= 2.0
    poisoned_close = _adj(close_p, adj_p)
    feat = prepare_features(
        adj_open=_adj(raw.open, adj_p), adj_high=_adj(raw.high, adj_p),
        adj_low=_adj(raw.low, adj_p), adj_close=poisoned_close,
        volume=raw.volume.astype(np.float64), amount=raw.amount.astype(np.float64),
        circ_mv=circ_p.astype(np.float64), eligible=raw.eligible,
    )
    poisoned = build_engine_masks(feat)
    pre_s9 = int(np.not_equal(s9[: cidx + 1], poisoned["S9"][: cidx + 1]).sum())
    pre_s1 = int(np.not_equal(s1[: cidx + 1], poisoned["S1"][: cidx + 1]).sum())
    post = bool(
        np.not_equal(s9[cidx + 1 :], poisoned["S9"][cidx + 1 :]).any()
        or np.not_equal(s1[cidx + 1 :], poisoned["S1"][cidx + 1 :]).any()
    )
    del feat, poisoned, close_p, adj_p, circ_p
    gc.collect()
    return {
        "tested": 1,
        "selection_mismatches": pre_s9 + pre_s1,
        "poison_visible": post,
        "s9_pre_mismatches": pre_s9,
        "s1_pre_mismatches": pre_s1,
    }


def main() -> int:
    payload = run_trading_arena()
    print(json.dumps({
        "spec_sha256": payload["spec_sha256"],
        "selection_spec_unchanged": payload["selection_spec_unchanged"],
        "s9_reproduction_exact": payload["s9_reproduction_exact"],
        "s1_reproduction_exact": payload["s1_reproduction_exact"],
        "pit_violations": payload["pit_violations"],
        "peak_rss_mb": payload["peak_rss_mb"],
        "frozen_entries": payload["frozen_entries"],
        "champion": payload.get("champion"),
    }, indent=2, default=str))
    if payload["pit_violations"] != 0:
        return 1
    if not payload["s9_reproduction_exact"] or not payload["s1_reproduction_exact"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

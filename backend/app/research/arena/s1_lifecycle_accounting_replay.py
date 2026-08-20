"""Phase 3.8.1 S1 lifecycle-accounting replay. Accounting only. No strategy change."""
from __future__ import annotations

import gc
import json
import subprocess
from datetime import date
from inspect import getsource
from pathlib import Path
from typing import Any

import numpy as np

from app.research.arena.delisting_accounting_spec import SEMANTIC_ID
from app.research.arena.delisting_accounting_spec import spec_sha256 as accounting_spec_sha256
from app.research.arena.exitability_features import build_opportunity_features, load_extra_basic
from app.research.arena.exitability_labels import collect_fill_eligible, label_opportunities
from app.research.arena.exitability_models import design_matrix, fit_l2_logistic
from app.research.arena.exitability_run import _assert_limit_join_by_symbol
from app.research.arena.exitability_session import buy_allowed, sell_reason_codes, session_flags
from app.research.arena.exitability_spec import FORBIDDEN_PREDICTORS, REQUIRED_HEAD
from app.research.arena.exitability_tail_gate_run import (
    _fwd_ret,
    _gate_table,
    _retention,
    _score,
    _slice_rows,
)
from app.research.arena.exitability_tail_gate_spec import (
    GATE_FEATURES,
    S1_REP,
)
from app.research.arena.exitability_tail_gate_spec import (
    require_valid_spec as require_gate_spec,
)
from app.research.arena.s1_lifecycle_accounting_replay_spec import (
    ACCOUNTING_SHA,
    OLD_DEAD_BOOK_START,
    classify_replay,
    require_valid_spec,
)
from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.selection_features import lagged_return
from app.research.arena.trading_market import load_trading_market
from app.research.arena.trading_metrics import max_drawdown, summarize_portfolio
from app.research.arena.trading_portfolio_v2 import simulate_portfolio_v2
from app.research.arena.trading_run import _adj
from app.research.arena.trading_run_v2 import EXITS
from app.research.arena.trading_spec_v2 import (
    HASH_SEED,
    INITIAL_CAPITAL,
    S1_SIGNALS_FROZEN,
    S9_SIGNALS_FROZEN,
    structure_config,
)
from app.research.tushare.cache import ResearchCache
from app.research.tushare.full_market_fill import process_rss_mb

AUDIT = "s1_lifecycle_accounting_replay_v1"
FORWARD_START = date(2022, 1, 1)
MAX_RSS_STOP_MB = 4096.0
X1_HOLD = 5
TIER = 0.05
FLOW_KEYS = (
    "signals", "attempts", "fills", "sells", "sell_blocked",
    "ALREADY_HELD", "EXPOSURE_LIMIT", "INSUFFICIENT_CASH", "LOT_TOO_SMALL",
    "LIMIT_UP", "INELIGIBLE", "GAP", "OTHER", "RISK_GATE", "THROTTLE",
    "exp_only", "cash_only", "both", "lot_only",
)


def _stop_if_hot(peak: float) -> float:
    rss = max(peak, process_rss_mb())
    if rss > MAX_RSS_STOP_MB:
        raise MemoryError(f"peak RSS {rss:.1f} MB exceeded {MAX_RSS_STOP_MB:.0f} MB stop")
    return rss


def _head() -> str:
    root = Path(__file__).resolve().parents[4]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _replay_s1(market, signal, *, gate_reject, circ, audit_hook, entry_outcome=None):
    cfg = structure_config("S1-A")
    spec_exit = EXITS[S1_REP["exit"]]
    return simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-A",
        priority=cfg["priority"], entry_id="E1",
        max_hold_days=int(spec_exit["max_hold_days"]),
        stop_loss_pct=spec_exit.get("stop_loss_pct"),
        take_profit_pct=spec_exit.get("take_profit_pct"),
        tier=float(cfg["tier"]), max_positions=int(cfg["max_positions"]),
        throttle_new_per_signal_date=cfg["throttle_new_per_signal_date"],
        rank_keys=(circ,), circ_mv=circ, hash_seed=HASH_SEED,
        gate_reject=gate_reject, audit_hook=audit_hook, entry_outcome=entry_outcome,
    )


class LeanTrace:
    """Session numbers and fills only. No daily holdings tape."""

    def __init__(self) -> None:
        self.days: list[dict[str, Any]] = []
        self.fills: list[dict[str, Any]] = []
        self.sizing_violations = 0
        self.accounting_violations = 0

    def __call__(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "fill":
            alloc = float(event["allocation"])
            equity = float(event["tradable_nav_before"])
            expected = equity * float(event.get("tier") or TIER)
            if abs(alloc - expected) > 1e-6:
                self.sizing_violations += 1
            residual = float(event.get("unpriced_residual_last_mark") or 0.0)
            reference = float(event.get("reference_nav_before") or 0.0)
            if residual > 1e-6 and abs(alloc - reference * TIER) <= 1e-6 and abs(alloc - expected) > 1e-6:
                self.sizing_violations += 1
            self.fills.append({
                "date": event["date"],
                "symbol": event["symbol"],
                "allocation": alloc,
                "sizing_equity": float(event["sizing_equity"]),
                "tradable_nav_before": equity,
                "reference_nav_before": reference,
                "cash_before": float(event["cash_before"]),
                "n_unpriced": int(event.get("n_unpriced") or 0),
                "entry_value": float(event["entry_value"]),
                "shares": float(event["shares"]),
            })
            return
        if kind != "eod":
            return
        flow = event.get("flow") or {}
        row = {
            "date": event["date"],
            "cash": float(event["cash"]),
            "tradable_mark_value": float(event.get("tradable_mark_value") or 0.0),
            "temporary_untradable_mark_value": float(event.get("temporary_untradable_mark_value") or 0.0),
            "delisting_process_mark_value": float(event.get("delisting_process_mark_value") or 0.0),
            "unpriced_residual_last_mark": float(event.get("unpriced_residual_last_mark") or 0.0),
            "unknown_lifecycle_last_mark": float(event.get("unknown_lifecycle_last_mark") or 0.0),
            "tradable_nav": float(event["tradable_nav"]),
            "reference_nav": float(event["reference_nav"]),
            "tradable_exposure": float(event.get("tradable_exposure") or 0.0),
            "unpriced_asset_count": int(event.get("n_unpriced") or 0),
            "tradable_position_count": int(event.get("n_tradable") or 0),
            "recovery_unknown_count": int(event.get("recovery_value_unknown_count") or 0),
            "successful_buys": int(flow.get("fills") or 0),
            "successful_sells": int(flow.get("sells") or 0),
            "blocked_sells": int(flow.get("sell_blocked") or 0),
        }
        for key in FLOW_KEYS:
            row[key] = int(flow.get(key) or 0)
        expected = (
            row["tradable_nav"]
            + row["unpriced_residual_last_mark"]
            + row["unknown_lifecycle_last_mark"]
        )
        if row["cash"] < -1e-9:
            self.accounting_violations += 1
        if row["tradable_exposure"] > 1.0 + 1e-9:
            self.accounting_violations += 1
        if abs(row["reference_nav"] - expected) > 1e-4:
            self.accounting_violations += 1
        self.days.append(row)


def _sum_flow(days: list[dict[str, Any]], *, after: str | None = None) -> dict[str, int]:
    out = {key: 0 for key in FLOW_KEYS}
    for row in days:
        if after is not None and str(row["date"]) <= after:
            continue
        for key in FLOW_KEYS:
            out[key] += int(row.get(key) or 0)
    return out


def _remap(curve: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in curve:
        item = dict(row)
        item["value"] = float(row[key])
        item["exposure"] = float(row.get("tradable_exposure") or 0.0)
        out.append(item)
    return out


def _forward_curve(curve: list[dict[str, Any]]) -> list[dict[str, Any]]:
    start = FORWARD_START.isoformat()
    return [row for row in curve if str(row["date"]) >= start]


def _half_returns(curve: list[dict[str, Any]]) -> dict[str, Any]:
    first = [row for row in curve if int(str(row["date"])[:4]) in (2022, 2023)]
    second = [row for row in curve if int(str(row["date"])[:4]) in (2024, 2025, 2026)]

    def _one(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if len(rows) < 2:
            return {"return": None, "positive": False}
        start = float(rows[0]["tradable_nav"])
        end = float(rows[-1]["tradable_nav"])
        ret = (end / start - 1.0) if start > 0 else None
        return {"return": ret, "positive": bool(ret is not None and ret > 0), "start": start, "end": end}

    a = _one(first)
    b = _one(second)
    return {"first": a, "second": b, "both_positive": bool(a["positive"] and b["positive"])}


def _residual_summary(events: list[dict[str, Any]], days: list[dict[str, Any]]) -> dict[str, Any]:
    if not events:
        last = days[-1] if days else {}
        return {
            "count": 0,
            "cost_basis": 0.0,
            "last_mark_reference_total": float(last.get("unpriced_residual_last_mark") or 0.0),
            "first_transition_date": None,
            "last_transition_date": None,
            "maximum_simultaneous_residual_count": int(max((row.get("unpriced_asset_count") or 0) for row in days) if days else 0),
            "residual_reference_over_reference_nav": 0.0,
        }
    last = days[-1] if days else {}
    ref = float(last.get("reference_nav") or 0.0)
    residual = float(last.get("unpriced_residual_last_mark") or 0.0)
    return {
        "count": int(last.get("unpriced_asset_count") or len(events)),
        "cost_basis": float(sum(float(ev.get("cost_basis") or 0.0) for ev in events)),
        "last_mark_reference_total": residual,
        "first_transition_date": events[0]["date"],
        "last_transition_date": events[-1]["date"],
        "maximum_simultaneous_residual_count": int(max(row.get("unpriced_asset_count") or 0 for row in days) if days else 0),
        "residual_reference_over_reference_nav": (residual / ref) if ref > 0 else None,
        "recovery_value": "RECOVERY_VALUE_UNKNOWN",
    }


def _first_buy_after(fills: list[dict[str, Any]], after: str) -> dict[str, Any] | None:
    later = [row for row in fills if str(row["date"]) > after]
    return later[0] if later else None


def _pack_system(
    *,
    name: str,
    result,
    trace: LeanTrace,
    fictitious_sells: int,
) -> dict[str, Any]:
    fwd = _forward_curve(trace.days)
    tradable = _remap(fwd, "tradable_nav")
    stats = summarize_portfolio(
        tradable, result.trades, initial=INITIAL_CAPITAL,
        same_bar_ambiguity=result.same_bar_ambiguity, execution=result.execution,
    )
    ref_mdd, _ = max_drawdown(np.array([row["reference_nav"] for row in fwd], dtype=np.float64)) if fwd else (0.0, 0)
    death_row = next((row for row in fwd if str(row["date"]) >= OLD_DEAD_BOOK_START), None)
    first = _first_buy_after(trace.fills, OLD_DEAD_BOOK_START)
    post_fills = [row for row in trace.fills if str(row["date"]) > OLD_DEAD_BOOK_START]
    post_flow = _sum_flow(fwd, after=OLD_DEAD_BOOK_START)
    last = fwd[-1] if fwd else {}
    events = list(result.lifecycle_events)
    halves = _half_returns(fwd)
    return {
        "name": name,
        "initial_capital": INITIAL_CAPITAL,
        "ending_cash": float(last.get("cash") or 0.0),
        "ending_tradable_nav": float(last.get("tradable_nav") or 0.0),
        "ending_reference_nav": float(last.get("reference_nav") or 0.0),
        "unpriced_residual_reference": float(last.get("unpriced_residual_last_mark") or 0.0),
        "recovery_unknown_count": int(last.get("recovery_unknown_count") or 0),
        "cagr": stats["cagr"],
        "tradable_nav_mdd": stats["mdd"],
        "reference_nav_mdd": ref_mdd,
        "economic_total_wealth_mdd": "UNKNOWN",
        "sharpe": stats["sharpe"],
        "sortino": stats["sortino"],
        "calmar": stats["calmar"],
        "trades": stats["trades"],
        "win_rate": stats["win_rate"],
        "payoff": stats["payoff"],
        "profit_factor": stats["profit_factor"],
        "avg_tradable_exposure": stats["exposure"],
        "avg_cash_ratio": stats["cash_ratio"],
        "positive_years": stats["positive_years"],
        "years": stats["years"],
        "year_rows": stats["year_rows"],
        "max_drawdown_duration": stats["longest_drawdown_days"],
        "remove_best_year_profitable": stats["remove_best_year_profitable"],
        "remove_top5_profitable": stats["remove_top5_profitable"],
        "forward_halves": halves,
        "capacity": dict(result.capacity),
        "execution": dict(result.execution),
        "flow_full": _sum_flow(fwd),
        "flow_post_death": post_flow,
        "blocked_sell_sessions": int(sum(1 for row in fwd if int(row.get("blocked_sells") or 0) > 0)),
        "blocked_sell_events": int(sum(int(row.get("blocked_sells") or 0) for row in fwd)),
        "lifecycle_transitions": len(events),
        "residual": _residual_summary(events, fwd),
        "lifecycle_events": events,
        "fills": [(row["date"], row["symbol"]) for row in trace.fills],
        "n_fills": len(trace.fills),
        "post_death_fills": len(post_fills),
        "resumed_after_old_death": bool(post_fills),
        "first_buy_after_old_death": first,
        "death_session": death_row,
        "sizing_violations": int(trace.sizing_violations),
        "accounting_violations": int(trace.accounting_violations),
        "fictitious_sells": int(fictitious_sells),
        "curve": fwd,
        "qualification_diagnostic": {
            "positive_cagr": bool(stats["cagr"] > 0),
            "tradable_nav_mdd_le_30": bool(stats["mdd"] <= 0.30),
            "both_forward_halves_positive": halves["both_positive"],
            "remove_best_year_profitable": stats["remove_best_year_profitable"],
            "remove_top5_profitable": stats["remove_top5_profitable"],
            "ten_year_sample": False,
            "forward_years": stats["years"],
        },
    }


def _fill_sets(pack: dict[str, Any]) -> set[tuple[str, str]]:
    return {(str(a), str(b)) for a, b in pack["fills"]}


def _first_div(a: list[tuple[str, str]], b: list[tuple[str, str]]) -> dict[str, Any]:
    n = min(len(a), len(b))
    idx = None
    for i in range(n):
        if a[i] != b[i]:
            idx = i
            break
    if idx is None and len(a) != len(b):
        idx = n
    if idx is None:
        return {"date": None, "g0": None, "other": None, "index": None}
    g0_trade = a[idx] if idx < len(a) else None
    other = b[idx] if idx < len(b) else None
    return {"index": idx, "date": (g0_trade or other or (None, None))[0], "g0": g0_trade, "other": other}


def _direct_rejects(g0_fills: list[tuple[str, str]], mat, iso_index: dict[str, int], sym_j: dict[str, int]) -> int:
    n = 0
    for day, symbol in g0_fills:
        time_id = iso_index.get(day)
        j = sym_j.get(symbol)
        if time_id is None or j is None or time_id <= 0:
            continue
        if bool(mat[time_id - 1, j]):
            n += 1
    return n


def _residual_forensics(
    events: list[dict[str, Any]],
    *,
    market,
    iso_index: dict[str, int],
    scores: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ev in events:
        symbol = str(ev["symbol"])
        entry = ev.get("entry_date") or None
        intended = None
        signal_day = None
        if entry and entry in iso_index:
            entry_i = iso_index[entry]
            if entry_i + X1_HOLD < len(market.dates):
                intended = market.dates[entry_i + X1_HOLD].isoformat()
            if entry_i > 0:
                signal_day = market.dates[entry_i - 1].isoformat()
        delist = None
        as_of = date.fromisoformat(str(ev["date"]))
        mem = market.universe.membership(symbol, as_of)
        if mem.record is not None:
            delist = None if mem.record.delist_date is None else mem.record.delist_date.isoformat()
        gate = scores.get((str(signal_day), symbol), {}) if signal_day else {}
        out.append({
            "symbol": symbol,
            "entry_date": entry,
            "intended_x1": intended,
            "last_daily": ev.get("last_exchange_date"),
            "delist_date": delist,
            "lifecycle_transition_date": ev["date"],
            "shares": ev.get("shares"),
            "cost_basis": ev.get("cost_basis"),
            "last_exchange_close": ev.get("last_exchange_close"),
            "last_mark_reference": None if ev.get("last_exchange_close") is None else float(ev["shares"]) * float(ev["last_exchange_close"] or 0),
            "gate_score": gate.get("score"),
            "g1_accept": None if not gate else (not gate.get("g1")),
            "g2_accept": None if not gate else (not gate.get("g2")),
            "l4": gate.get("l4"),
            "recovery_value": "RECOVERY_VALUE_UNKNOWN",
        })
    return out


def _write(payload: dict[str, Any]) -> Path:
    cache = ResearchCache.default()
    path = cache.write_audit(AUDIT, payload)
    print(f"wrote {path}", flush=True)
    return path


def _fictitious(result) -> int:
    n = 0
    for trade in result.trades:
        if str(getattr(trade, "exit_reason", "")) == "FINAL_EXCHANGE_EXIT_UNPRICED":
            n += 1
    for ev in result.lifecycle_events:
        if ev.get("fictitious_sell") or abs(float(ev.get("cash_delta") or 0.0)) > 1e-9:
            n += 1
        if ev.get("realized_pnl") is not None:
            n += 1
    return n


def run_replay(*, max_symbols: int | None = None) -> dict[str, Any]:
    spec = require_valid_spec()
    gate_spec = require_gate_spec()
    head = _head()
    if max_symbols is None and head != REQUIRED_HEAD:
        raise RuntimeError(f"HEAD {head} != required {REQUIRED_HEAD}")
    if accounting_spec_sha256() != ACCOUNTING_SHA:
        raise RuntimeError("accounting spec SHA drifted")
    if "len(positions) >= max_positions" in getsource(simulate_portfolio_v2):
        raise RuntimeError("artificial ticker cap present")
    cfg = structure_config("S1-A")
    if cfg["priority"] != "smallest_first" or abs(float(cfg["tier"]) - TIER) > 1e-12:
        raise RuntimeError("S1-A structure mutated")
    t1 = float(gate_spec["gates"]["G1"]["threshold"])
    t2 = float(gate_spec["gates"]["G2"]["threshold"])
    payload: dict[str, Any] = {
        "phase": "3.8.1",
        "head": head,
        "accounting_semantic": SEMANTIC_ID,
        "accounting_spec_sha256": ACCOUNTING_SHA,
        "s1_spec_unchanged": True,
        "g0_g1_g2_thresholds_unchanged": True,
        "g1_threshold": t1,
        "g2_threshold": t2,
        "cost_model": "COST_MODEL_PARTIAL",
        "trading_arena_v3": False,
        "automated_execution": False,
        "old_dead_book_start": OLD_DEAD_BOOK_START,
        "classification_frozen_before_nav": True,
        "classification_priority": list(spec["classification_priority"]),
        "economic_total_wealth_mdd": "UNKNOWN",
        "status": "running",
    }
    _write(payload)
    market = load_trading_market(max_symbols=max_symbols)
    peak = _stop_if_hot(market.peak_rss_mb)
    limit_join = _assert_limit_join_by_symbol(market)
    raw = market.selection
    flags = session_flags(market)
    buy_ok = buy_allowed(flags)
    sell_codes = sell_reason_codes(flags)
    extra = load_extra_basic(market)
    peak = _stop_if_hot(peak)
    adj_close = _adj(raw.close, raw.adj)
    feat = prepare_features(
        adj_open=_adj(raw.open, raw.adj), adj_high=_adj(raw.high, raw.adj),
        adj_low=_adj(raw.low, raw.adj), adj_close=adj_close,
        volume=raw.volume.astype(np.float64), amount=raw.amount.astype(np.float64),
        circ_mv=raw.circ_mv.astype(np.float64), eligible=raw.eligible,
    )
    masks = build_engine_masks(feat)
    s9_n = int(masks["S9"].sum())
    s1_n = int(masks["S1"].sum())
    if max_symbols is None and (s9_n != S9_SIGNALS_FROZEN or s1_n != S1_SIGNALS_FROZEN):
        raise RuntimeError(f"signal count drifted S9={s9_n} S1={s1_n}")
    if any(name in GATE_FEATURES for name in FORBIDDEN_PREDICTORS):
        raise RuntimeError("forbidden predictor leaked into GATE_FEATURES")
    fwd_i = next(i for i, day in enumerate(market.dates) if day >= FORWARD_START)
    s1_signal = masks["S1"].copy()
    s1_signal[:fwd_i] = False
    circ = feat.circ_mv
    print("rebuild frozen G1/G2 scores; thresholds stay pinned", flush=True)
    s9_i, s9_j = collect_fill_eligible(masks["S9"], buy_ok)
    s1_i, s1_j = collect_fill_eligible(masks["S1"], buy_ok)
    signal_i = np.concatenate([s9_i, s1_i])
    asset_j = np.concatenate([s9_j, s1_j])
    selectors = np.array(["S9"] * s9_i.size + ["S1"] * s1_i.size, dtype=object)
    lab = label_opportunities(signal_i=signal_i, asset_j=asset_j, sell_codes=sell_codes, adj_close=adj_close)
    rows = build_opportunity_features(
        market, flags, extra, adj_close, signal_i, asset_j, selectors=selectors,
    )
    del extra, flags, masks
    gc.collect()
    peak = _stop_if_hot(peak)
    years = np.array([market.dates[int(i)].year for i in signal_i], dtype=np.int32)
    train = years <= 2021
    forward = years >= 2022
    y4 = lab.label == "L4"
    blocked120 = lab.blocked[120]
    longest120 = lab.longest[120]
    x_train, _names, means, stds = design_matrix(
        _slice_rows(rows, np.flatnonzero(train)), continuous=GATE_FEATURES,
    )
    w = fit_l2_logistic(x_train, y4[train].astype(np.float64))
    del x_train
    gc.collect()
    p = _score(rows, w, means, stds)
    g1_rej = p >= t1
    g2_rej = p >= t2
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
    ret20 = _fwd_ret(adj_close, signal_i, asset_j, 20)
    s1_fwd = forward & (selectors == "S1")
    s1_tables = {
        "G0": _gate_table(
            mask=s1_fwd, reject=np.zeros(p.shape, dtype=bool), y4=y4,
            blocked=blocked120, longest=longest120,
            ret5=ret20, ret10=ret20, ret20=ret20,
        ),
        "G1": _gate_table(
            mask=s1_fwd, reject=g1_rej, y4=y4, blocked=blocked120, longest=longest120,
            ret5=ret20, ret10=ret20, ret20=ret20,
        ),
        "G2": _gate_table(
            mask=s1_fwd, reject=g2_rej, y4=y4, blocked=blocked120, longest=longest120,
            ret5=ret20, ret10=ret20, ret20=ret20,
        ),
    }
    edge_g1 = _retention(s1_tables["G1"]["edge"]["accepted_20d"], s1_tables["G1"]["edge"]["control_20d"])
    edge_g2 = _retention(s1_tables["G2"]["edge"]["accepted_20d"], s1_tables["G2"]["edge"]["control_20d"])
    l4_g1 = s1_tables["G1"]["l4_recall"]
    l4_g2 = s1_tables["G2"]["l4_recall"]
    n_days, n_sym = raw.close.shape
    g1_mat = np.zeros((n_days, n_sym), dtype=bool)
    g2_mat = np.zeros((n_days, n_sym), dtype=bool)
    g1_mat[signal_i[g1_rej], asset_j[g1_rej]] = True
    g2_mat[signal_i[g2_rej], asset_j[g2_rej]] = True
    scores: dict[tuple[str, str], dict[str, Any]] = {}
    for k in np.flatnonzero(s1_fwd):
        day = market.dates[int(signal_i[k])].isoformat()
        symbol = market.symbols[int(asset_j[k])]
        scores[(day, symbol)] = {
            "score": float(p[k]),
            "g1": bool(g1_rej[k]),
            "g2": bool(g2_rej[k]),
            "l4": bool(y4[k]),
        }
    del rows, p, lab, ret20, y4, blocked120, longest120
    gc.collect()
    peak = _stop_if_hot(peak)
    iso_index = {d.isoformat(): i for i, d in enumerate(market.dates)}
    sym_j = {s: j for j, s in enumerate(market.symbols)}
    payload["pit"] = pit
    payload["limit_join"] = limit_join
    payload["s1_opportunity_tables"] = s1_tables
    payload["edge_retention_20d"] = {"G1": edge_g1, "G2": edge_g2}
    payload["l4_recall"] = {"G1": l4_g1, "G2": l4_g2}
    _write(payload)

    print("replay S1 G0", flush=True)
    g0_trace = LeanTrace()
    g0_outcome = np.zeros((n_days, n_sym), dtype=np.uint8)
    g0_result = _replay_s1(
        market, s1_signal, gate_reject=None, circ=circ,
        audit_hook=g0_trace, entry_outcome=g0_outcome,
    )
    peak = _stop_if_hot(peak)
    if int(g0_result.capacity.get("MAX_POSITIONS") or 0) != 0:
        raise RuntimeError("artificial ticker cap fired")
    g0_fake = _fictitious(g0_result)
    g0_pack = _pack_system(name="G0", result=g0_result, trace=g0_trace, fictitious_sells=g0_fake)
    g0_pack["residual_forensics"] = _residual_forensics(
        g0_pack["lifecycle_events"], market=market, iso_index=iso_index, scores=scores,
    )
    g0_fills = list(g0_pack["fills"])
    payload["G0"] = g0_pack
    payload["peak_rss_mb"] = peak
    _write(payload)
    del g0_result, g0_trace
    gc.collect()
    peak = _stop_if_hot(peak)

    print("replay S1 G1", flush=True)
    g1_trace = LeanTrace()
    g1_result = _replay_s1(market, s1_signal, gate_reject=g1_mat, circ=circ, audit_hook=g1_trace)
    peak = _stop_if_hot(peak)
    g1_pack = _pack_system(name="G1", result=g1_result, trace=g1_trace, fictitious_sells=_fictitious(g1_result))
    g1_pack["residual_forensics"] = _residual_forensics(
        g1_pack["lifecycle_events"], market=market, iso_index=iso_index, scores=scores,
    )
    payload["G1"] = g1_pack
    payload["peak_rss_mb"] = peak
    _write(payload)
    del g1_result, g1_trace
    gc.collect()
    peak = _stop_if_hot(peak)

    print("replay S1 G2", flush=True)
    g2_trace = LeanTrace()
    g2_result = _replay_s1(market, s1_signal, gate_reject=g2_mat, circ=circ, audit_hook=g2_trace)
    peak = _stop_if_hot(peak)
    g2_pack = _pack_system(name="G2", result=g2_result, trace=g2_trace, fictitious_sells=_fictitious(g2_result))
    g2_pack["residual_forensics"] = _residual_forensics(
        g2_pack["lifecycle_events"], market=market, iso_index=iso_index, scores=scores,
    )
    payload["G2"] = g2_pack
    del g2_result, g2_trace
    gc.collect()
    peak = _stop_if_hot(peak)

    g1_fills = list(g1_pack["fills"])
    g2_fills = list(g2_pack["fills"])
    g0_set = _fill_sets(g0_pack)
    g1_set = _fill_sets(g1_pack)
    g2_set = _fill_sets(g2_pack)
    s1_g1_idx = np.flatnonzero(s1_fwd & g1_rej)
    s1_g2_idx = np.flatnonzero(s1_fwd & g2_rej)

    def _would_fill(idx: np.ndarray, outcome: np.ndarray) -> dict[str, int]:
        would = 0
        for i in idx:
            if int(outcome[int(signal_i[i]), int(asset_j[i])]) == 1:
                would += 1
        return {"gate_rejects": int(idx.size), "would_otherwise_fill": would}

    recon = {"G1": _would_fill(s1_g1_idx, g0_outcome), "G2": _would_fill(s1_g2_idx, g0_outcome)}
    comparison = {
        "g0_g1_first_divergence": _first_div(g0_fills, g1_fills),
        "g0_g2_first_divergence": _first_div(g0_fills, g2_fills),
        "shared_fills_g0_g1": len(g0_set & g1_set),
        "shared_fills_g0_g2": len(g0_set & g2_set),
        "g0_only_vs_g1": len(g0_set - g1_set),
        "g0_only_vs_g2": len(g0_set - g2_set),
        "g1_only": len(g1_set - g0_set),
        "g2_only": len(g2_set - g0_set),
        "direct_gate_rejects_that_would_fill": recon,
        "direct_from_g0_fills_g1": _direct_rejects(g0_fills, g1_mat, iso_index, sym_j),
        "direct_from_g0_fills_g2": _direct_rejects(g0_fills, g2_mat, iso_index, sym_j),
        "downstream_substitutions_g1": len(g1_set - g0_set),
        "downstream_substitutions_g2": len(g2_set - g0_set),
    }
    sizing = int(g0_pack["sizing_violations"] + g1_pack["sizing_violations"] + g2_pack["sizing_violations"])
    accounting = int(
        g0_pack["accounting_violations"] + g1_pack["accounting_violations"] + g2_pack["accounting_violations"]
    )
    fake = int(g0_pack["fictitious_sells"] + g1_pack["fictitious_sells"] + g2_pack["fictitious_sells"])
    classification = classify_replay(
        spec,
        pit_violations=int(pit["violations"]),
        sizing_violations=sizing,
        accounting_violations=accounting,
        incomplete=False,
        g0=g0_pack,
        g1=g1_pack,
        g2=g2_pack,
        edge_retention_g1=edge_g1,
        edge_retention_g2=edge_g2,
        l4_reduction_g1=l4_g1,
        l4_reduction_g2=l4_g2,
    )
    any_bar = any(
        pack["qualification_diagnostic"]["positive_cagr"]
        and pack["qualification_diagnostic"]["tradable_nav_mdd_le_30"]
        for pack in (g0_pack, g1_pack, g2_pack)
    )
    payload.update({
        "comparison": comparison,
        "pit_violations": int(pit["violations"]),
        "sizing_violations": sizing,
        "accounting_invariant_violations": accounting,
        "fictitious_sells": fake,
        "peak_rss_mb": peak,
        "classification": classification,
        "any_positive_cagr_and_mdd_le_30": any_bar,
        "status": "complete",
    })
    # Drop bulky daily curves from the in-memory return after writing a compact copy.
    compact = json.loads(json.dumps(payload, ensure_ascii=False, default=str))
    path = _write(compact)
    compact["artifact_path"] = str(path)
    del g0_outcome, g1_mat, g2_mat, scores, s1_signal, circ
    gc.collect()
    compact["peak_rss_mb"] = _stop_if_hot(peak)
    _write(compact)
    return compact


def main() -> None:
    payload = run_replay()
    print(json.dumps({
        "classification": payload.get("classification"),
        "peak_rss_mb": payload.get("peak_rss_mb"),
        "artifact": payload.get("artifact_path"),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

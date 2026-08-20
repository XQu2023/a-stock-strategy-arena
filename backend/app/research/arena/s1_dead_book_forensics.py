"""S1 G0 dead-book forensics. Reconstruct only. No strategy, gate, or sizing change."""
from __future__ import annotations

import gc
import json
import subprocess
from collections import Counter, defaultdict
from datetime import date
from inspect import getsource
from pathlib import Path
from typing import Any

import numpy as np

from app.research.arena.exitability_features import build_opportunity_features, load_extra_basic
from app.research.arena.exitability_labels import collect_fill_eligible, label_opportunities
from app.research.arena.exitability_models import design_matrix, fit_l2_logistic
from app.research.arena.exitability_run import _assert_limit_join_by_symbol
from app.research.arena.exitability_session import buy_allowed, sell_reason_codes, session_flags
from app.research.arena.exitability_spec import REQUIRED_HEAD
from app.research.arena.exitability_tail_gate_run import _score, _slice_rows
from app.research.arena.exitability_tail_gate_spec import (
    GATE_FEATURES,
    S1_REP,
    SPEC_PATH,
    require_valid_spec,
    spec_sha256,
)
from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.trading_exec import side_allowed
from app.research.arena.trading_market import load_trading_market
from app.research.arena.trading_portfolio_v2 import simulate_portfolio_v2
from app.research.arena.trading_run import _adj
from app.research.arena.trading_run_v2 import EXITS
from app.research.arena.trading_spec_v2 import (
    HASH_SEED,
    LOT_SIZE,
    MAX_EXPOSURE,
    S1_SIGNALS_FROZEN,
    S9_SIGNALS_FROZEN,
    structure_config,
)
from app.research.tradability import TradabilityEngine
from app.research.tushare.cache import ResearchCache
from app.research.tushare.full_market_fill import process_rss_mb

AUDIT = "s1_dead_book_forensics"
PHASE_37_SHA = "c05ece3d62180b65a5063c25904c2fbed0d779e52508f486688d11afb775ca50"
FORWARD_START = date(2022, 1, 1)
MAX_RSS_STOP_MB = 4096.0
X1_HOLD = 5


def _stop_if_hot(peak: float) -> float:
    rss = max(peak, process_rss_mb())
    if rss > MAX_RSS_STOP_MB:
        raise MemoryError(f"peak RSS {rss:.1f} MB exceeded {MAX_RSS_STOP_MB:.0f} MB stop")
    return rss


def _head() -> str:
    root = Path(__file__).resolve().parents[4]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def classify_block_reason(reason: str | None) -> str:
    text = str(reason or "").lower()
    if "limit_down" in text:
        return "LIMIT_DOWN"
    if "halt" in text or "suspend" in text:
        return "SUSPENSION"
    if "unknown" in text:
        return "UNKNOWN"
    if "delist" in text or "lifecycle" in text or "not_listed" in text:
        return "LIFECYCLE"
    return "OTHER"


def find_dead_book(trades, dates: tuple, *, forward_start: date) -> dict[str, Any]:
    start = forward_start.isoformat()
    buys = sorted(str(t.entry_date) for t in trades if str(t.entry_date) >= start)
    sells = sorted(str(t.exit_date) for t in trades if str(t.exit_date) >= start)
    last_buy = buys[-1] if buys else None
    last_sell = sells[-1] if sells else None
    iso = [d.isoformat() for d in dates]
    dead = None
    if last_buy is None:
        dead = start
    else:
        after = [d for d in iso if d > last_buy]
        dead = after[0] if after else last_buy
    return {"last_buy": last_buy, "last_sell": last_sell, "dead_book_start": dead, "n_buys": len(buys), "n_sells": len(sells)}


def capacity_reject_class(*, cash: float, equity: float, market_value: float, open_px: float, tier: float, buy_cost: float) -> str:
    if not np.isfinite(equity) or equity <= 0 or not np.isfinite(open_px) or open_px <= 0:
        return "OTHER"
    exp_fail = market_value / equity + tier > MAX_EXPOSURE + 1e-12
    alloc = equity * tier
    cash_fail = alloc > cash + 1e-6
    shares = float(np.floor(alloc / (open_px * (1 + buy_cost)) / LOT_SIZE) * LOT_SIZE)
    lot_fail = shares <= 0
    if exp_fail and cash_fail:
        return "both"
    if exp_fail:
        return "exp_only"
    if cash_fail:
        return "cash_only"
    if lot_fail:
        return "lot_only"
    return "OTHER"


class _Trace:
    def __init__(self) -> None:
        self.days: list[dict[str, Any]] = []
        self.holdings: dict[str, list[dict[str, Any]]] = {}
        self.sell_blocked: list[dict[str, Any]] = []
        self.nav_violations = 0
        self.cash_violations = 0
        self.exp_violations = 0
        self.blocked_cash_violations = 0
        self._prev_cash: float | None = None
        self._prev_blocked = 0

    def __call__(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "sell_blocked":
            if len(self.sell_blocked) < 50_000:
                self.sell_blocked.append({
                    "date": event["date"],
                    "symbol": event["symbol"],
                    "reason": classify_block_reason(event.get("reason")),
                    "raw": event.get("reason"),
                    "blocked_exit_days": event.get("blocked_exit_days"),
                    "mark": event.get("mark"),
                    "shares": event.get("shares"),
                })
            return
        if kind != "eod":
            return
        nav = float(event["nav"])
        cash = float(event["cash"])
        mv = float(event["market_value"])
        if abs(nav - cash - mv) > 0.05:
            self.nav_violations += 1
        if cash < -1e-6:
            self.cash_violations += 1
        exposure = (mv / nav) if nav > 0 else 0.0
        if exposure > MAX_EXPOSURE + 1e-6:
            self.exp_violations += 1
        n_blocked = int(event.get("n_blocked") or 0)
        if n_blocked and self._prev_cash is not None and abs(cash - self._prev_cash) > 1e-6 and n_blocked >= self._prev_blocked:
            # cash change on a blocked day is not itself a violation (fills can happen), tracked later
            pass
        self._prev_cash = cash
        self._prev_blocked = n_blocked
        flow = event.get("flow") or {}
        self.days.append({
            "date": event["date"],
            "nav": nav,
            "cash": cash,
            "market_value": mv,
            "cash_pct": (cash / nav) if nav > 0 else None,
            "exposure": exposure,
            "holdings": int(event["n_positions"]),
            "n_blocked": n_blocked,
            "signals": int(flow.get("signals") or 0),
            "attempts": int(flow.get("attempts") or 0),
            "fills": int(flow.get("fills") or 0),
            "EXPOSURE_LIMIT": int(flow.get("EXPOSURE_LIMIT") or 0),
            "INSUFFICIENT_CASH": int(flow.get("INSUFFICIENT_CASH") or 0),
            "LOT_TOO_SMALL": int(flow.get("LOT_TOO_SMALL") or 0),
            "ALREADY_HELD": int(flow.get("ALREADY_HELD") or 0),
            "LIMIT_UP": int(flow.get("LIMIT_UP") or 0),
            "INELIGIBLE": int(flow.get("INELIGIBLE") or 0),
            "GAP": int(flow.get("GAP") or 0),
            "OTHER": int(flow.get("OTHER") or 0),
            "RISK_GATE": int(flow.get("RISK_GATE") or 0),
            "sells": int(flow.get("sells") or 0),
            "sell_blocked": int(flow.get("sell_blocked") or 0),
            "exp_only": int(flow.get("exp_only") or 0),
            "cash_only": int(flow.get("cash_only") or 0),
            "both": int(flow.get("both") or 0),
            "lot_only": int(flow.get("lot_only") or 0),
        })
        self.holdings[event["date"]] = list(event.get("positions") or [])


def _year_of(iso: str) -> int:
    return int(iso[:4])


def _replay_s1(market, signal, *, gate_reject, circ, trace: _Trace | None) -> Any:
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
        gate_reject=gate_reject, audit_hook=trace,
    )


def run_forensics(*, max_symbols: int | None = None) -> dict[str, Any]:
    head = _head()
    if max_symbols is None and head != REQUIRED_HEAD:
        raise RuntimeError(f"HEAD {head} != required {REQUIRED_HEAD}")
    spec = require_valid_spec()
    sha = spec_sha256()
    if max_symbols is None and sha != PHASE_37_SHA:
        raise RuntimeError(f"Phase 3.7 spec SHA drifted: {sha}")
    if "len(positions) >= max_positions" in getsource(simulate_portfolio_v2):
        raise RuntimeError("artificial ticker cap present")
    market = load_trading_market(max_symbols=max_symbols)
    peak = _stop_if_hot(market.peak_rss_mb)
    limit_join = _assert_limit_join_by_symbol(market)
    raw = market.selection
    flags = session_flags(market)
    buy_ok = buy_allowed(flags)
    sell_codes = sell_reason_codes(flags)
    adj_close = _adj(raw.close, raw.adj)
    feat = prepare_features(
        adj_open=_adj(raw.open, raw.adj), adj_high=_adj(raw.high, raw.adj),
        adj_low=_adj(raw.low, raw.adj), adj_close=adj_close,
        volume=raw.volume.astype(np.float64), amount=raw.amount.astype(np.float64),
        circ_mv=raw.circ_mv.astype(np.float64), eligible=raw.eligible,
    )
    masks = build_engine_masks(feat)
    s1_n = int(masks["S1"].sum())
    s9_n = int(masks["S9"].sum())
    if max_symbols is None and (s1_n != S1_SIGNALS_FROZEN or s9_n != S9_SIGNALS_FROZEN):
        raise RuntimeError(f"signal count drifted S9={s9_n} S1={s1_n}")
    fwd_i = next(i for i, day in enumerate(market.dates) if day >= FORWARD_START)
    s1_signal = masks["S1"].copy()
    s1_signal[:fwd_i] = False
    circ = feat.circ_mv
    print("replay S1 G0", flush=True)
    g0_trace = _Trace()
    g0 = _replay_s1(market, s1_signal, gate_reject=None, circ=circ, trace=g0_trace)
    peak = _stop_if_hot(peak)
    if int(g0.capacity.get("MAX_POSITIONS") or 0) != 0:
        raise RuntimeError("artificial ticker cap fired")
    death = find_dead_book(g0.trades, market.dates, forward_start=FORWARD_START)
    dead_iso = death["dead_book_start"]
    dead_eod = next((row for row in g0_trace.days if row["date"] >= dead_iso), None)
    dead_held = g0_trace.holdings.get(dead_eod["date"] if dead_eod else dead_iso, [])
    iso_index = {d.isoformat(): i for i, d in enumerate(market.dates)}
    dead_i = iso_index.get(dead_eod["date"] if dead_eod else dead_iso, fwd_i)

    later = raw.later_delisted
    sym_j = {s: j for j, s in enumerate(market.symbols)}
    holdings_at_death = []
    for pos in dead_held:
        j = sym_j.get(pos["symbol"])
        # intended exit is entry + X1 hold sessions
        entry_i = iso_index.get(str(pos["entry_date"]))
        intended_iso = None
        if entry_i is not None and entry_i + X1_HOLD < len(market.dates):
            intended_iso = market.dates[entry_i + X1_HOLD].isoformat()
        st = bool(market.st_risk[dead_i, j]) if j is not None else None
        halt = bool(flags["halted"][dead_i, j]) if j is not None else None
        rank = None
        if j is not None and entry_i is not None:
            val = float(feat.rank_circ[entry_i, j])
            rank = val if np.isfinite(val) else None
        mv = float(pos["market_value"])
        pnl = mv - float(pos["entry_value"])
        holdings_at_death.append({
            **pos,
            "intended_exit_date": intended_iso,
            "past_intended_exit": bool(pos.get("hold_days", 0) >= X1_HOLD),
            "st": st,
            "suspended": halt,
            "later_delisted": bool(later[j]) if j is not None else None,
            "circ_mv_pct_entry": rank,
            "pnl": pnl,
        })
    holdings_at_death.sort(key=lambda r: (-float(r["market_value"]), -int(r.get("blocked_exit_days") or 0)))

    blocked_held = [h for h in holdings_at_death if h.get("blocked")]
    past_exit = [h for h in holdings_at_death if h.get("past_intended_exit")]
    tradable_now = [h for h in holdings_at_death if not h.get("blocked")]
    nav_d = float(dead_eod["nav"]) if dead_eod else None
    mv_d = float(dead_eod["market_value"]) if dead_eod else 0.0
    blocked_mv = float(sum(float(h["market_value"]) for h in blocked_held))
    past_exit_mv = float(sum(float(h["market_value"]) for h in past_exit))
    past_blocked_mv = float(sum(float(h["market_value"]) for h in past_exit if h.get("blocked")))
    past_tradable_mv = past_exit_mv - past_blocked_mv
    tradable_mv = float(sum(float(h["market_value"]) for h in tradable_now))

    lock_episodes: list[dict[str, Any]] = []
    by_sym: dict[str, list] = defaultdict(list)
    for row in g0_trace.sell_blocked:
        by_sym[row["symbol"]].append(row)
    for t in g0.trades:
        if int(t.blocked_exit_days or 0) <= 0:
            continue
        lock_episodes.append({
            "symbol": t.symbol,
            "entry_date": t.entry_date,
            "exit_date": t.exit_date,
            "blocked_sessions": int(t.blocked_exit_days or 0),
            "entry_value": float(t.entry_value or 0),
            "exit_value": float(t.exit_value or 0),
            "unresolved": False,
            "reason": classify_block_reason((by_sym.get(t.symbol) or [{}])[-1].get("raw")),
        })
    last_day = g0_trace.days[-1]["date"] if g0_trace.days else None
    for pos in (g0_trace.holdings.get(last_day) or []):
        if int(pos.get("blocked_exit_days") or 0) <= 0 and int(pos.get("hold_days") or 0) < X1_HOLD:
            continue
        lock_episodes.append({
            "symbol": pos["symbol"],
            "entry_date": pos["entry_date"],
            "exit_date": None,
            "blocked_sessions": int(pos.get("blocked_exit_days") or 0),
            "entry_value": float(pos["entry_value"]),
            "exit_value": float(pos["market_value"]),
            "unresolved": True,
            "reason": classify_block_reason(pos.get("blocked_reason")),
            "hold_days": int(pos.get("hold_days") or 0),
        })
    lock_episodes.sort(key=lambda r: (-float(r.get("entry_value") or 0) * (1 + int(r.get("blocked_sessions") or 0)), -int(r.get("blocked_sessions") or 0)))
    top20 = lock_episodes[:20]

    engine = TradabilityEngine(market.universe, t_plus_one=True, fill_policy="conservative")
    stuck = 0
    retried_ok = 0
    long_blocks = 0
    for t in g0.trades:
        bdays = int(t.blocked_exit_days or 0)
        if bdays >= 1:
            long_blocks += 1
            retried_ok += 1  # eventually sold
    for pos in (g0_trace.holdings.get(last_day) or []):
        if int(pos.get("blocked_exit_days") or 0) > 0:
            j = sym_j.get(pos["symbol"])
            last_i = iso_index[last_day]
            if j is not None:
                ok, _ = side_allowed(
                    market, engine, last_i, j, float(pos["mark"] or 0) or 1.0,
                    side="sell", held_since=date.fromisoformat(str(pos["entry_date"])),
                )
                if ok:
                    stuck += 1

    after = [row for row in g0_trace.days if row["date"] >= dead_iso]
    reject_after = {
        "EXPOSURE_LIMIT": int(sum(r["EXPOSURE_LIMIT"] for r in after)),
        "INSUFFICIENT_CASH": int(sum(r["INSUFFICIENT_CASH"] for r in after)),
        "LOT_TOO_SMALL": int(sum(r["LOT_TOO_SMALL"] for r in after)),
        "ALREADY_HELD": int(sum(r["ALREADY_HELD"] for r in after)),
        "LIMIT_UP": int(sum(r["LIMIT_UP"] for r in after)),
        "INELIGIBLE": int(sum(r["INELIGIBLE"] for r in after)),
        "GAP": int(sum(r["GAP"] for r in after)),
        "OTHER": int(sum(r["OTHER"] for r in after)),
        "signals": int(sum(r["signals"] for r in after)),
        "attempts": int(sum(r["attempts"] for r in after)),
        "fills": int(sum(r["fills"] for r in after)),
        "sells": int(sum(r["sells"] for r in after)),
        "sell_blocked": int(sum(r["sell_blocked"] for r in after)),
        "exp_only": int(sum(r["exp_only"] for r in after)),
        "cash_only": int(sum(r["cash_only"] for r in after)),
        "both": int(sum(r["both"] for r in after)),
        "lot_only": int(sum(r["lot_only"] for r in after)),
    }

    # exposure-limit formula check on death day using snapshot
    exp_ok = True
    if dead_eod:
        nav = dead_eod["nav"]
        mv = dead_eod["market_value"]
        if nav > 0 and mv / nav + 0.05 > MAX_EXPOSURE + 1e-12:
            pass  # genuine
        elif reject_after["EXPOSURE_LIMIT"] and nav > 0 and mv / nav + 0.05 <= MAX_EXPOSURE:
            exp_ok = False

    s1_i, s1_j = collect_fill_eligible(masks["S1"], buy_ok)
    years = np.array([market.dates[int(i)].year for i in s1_i], dtype=np.int32)
    supply = {}
    fills_by_year = Counter(_year_of(str(t.entry_date)) for t in g0.trades)
    for year in (2022, 2023, 2024, 2025, 2026):
        m = years == year
        sig_year = 0
        for i, day in enumerate(market.dates):
            if day.year != year or i < fwd_i:
                continue
            sig_year += int(s1_signal[i].sum())
        supply[year] = {
            "selection_signals": sig_year,
            "e1_fill_eligible": int(m.sum()),
            "actual_fills": int(fills_by_year.get(year, 0)),
        }

    # window around death
    dead_pos = next((k for k, row in enumerate(g0_trace.days) if row["date"] >= dead_iso), 0)
    lo = max(0, dead_pos - 60)
    hi = min(len(g0_trace.days), dead_pos + 121)
    timeline = g0_trace.days[lo:hi]

    causes = {
        "A_mv_near_nav": bool(dead_eod and dead_eod["nav"] > 0 and dead_eod["exposure"] >= 0.95),
        "B_cash_near_zero": bool(dead_eod and dead_eod["nav"] > 0 and (dead_eod["cash_pct"] or 0) < 0.05),
        "C_cannot_sell": bool(dead_eod and dead_eod["n_blocked"] > 0),
        "D_past_5d_held": bool(past_exit),
        "E_lot_unusable": bool(reject_after["LOT_TOO_SMALL"] > 0 and reject_after["fills"] == 0),
    }

    print("rebuild frozen gate for G1/G2 comparison", flush=True)
    extra = load_extra_basic(market)
    peak = _stop_if_hot(peak)
    s9_i, s9_j = collect_fill_eligible(masks["S9"], buy_ok)
    signal_i = np.concatenate([s9_i, s1_i])
    asset_j = np.concatenate([s9_j, s1_j])
    selectors = np.array(["S9"] * s9_i.size + ["S1"] * s1_i.size, dtype=object)
    lab = label_opportunities(signal_i=signal_i, asset_j=asset_j, sell_codes=sell_codes, adj_close=adj_close)
    rows = build_opportunity_features(
        market, flags, extra, adj_close, signal_i, asset_j, selectors=selectors,
    )
    del extra
    gc.collect()
    opp_years = np.array([market.dates[int(i)].year for i in signal_i], dtype=np.int32)
    train = opp_years <= 2021
    y4 = lab.label == "L4"
    x_train, names, means, stds = design_matrix(_slice_rows(rows, np.flatnonzero(train)), continuous=GATE_FEATURES)
    w = fit_l2_logistic(x_train, y4[train].astype(np.float64))
    del x_train, lab
    gc.collect()
    p = _score(rows, w, means, stds)
    t1 = float(spec["gates"]["G1"]["threshold"])
    t2 = float(spec["gates"]["G2"]["threshold"])
    g1_rej = p >= t1
    g2_rej = p >= t2
    n_days, n_sym = raw.close.shape
    g1_mat = np.zeros((n_days, n_sym), dtype=bool)
    g2_mat = np.zeros((n_days, n_sym), dtype=bool)
    g1_mat[signal_i[g1_rej], asset_j[g1_rej]] = True
    g2_mat[signal_i[g2_rej], asset_j[g2_rej]] = True
    del rows, p
    gc.collect()
    print("replay S1 G1", flush=True)
    g1_trace = _Trace()
    g1 = _replay_s1(market, s1_signal, gate_reject=g1_mat, circ=circ, trace=g1_trace)
    peak = _stop_if_hot(peak)
    print("replay S1 G2", flush=True)
    g2_trace = _Trace()
    g2 = _replay_s1(market, s1_signal, gate_reject=g2_mat, circ=circ, trace=g2_trace)
    peak = _stop_if_hot(peak)

    def _fill_keys(result) -> list[tuple[str, str]]:
        return [(str(t.entry_date), t.symbol) for t in result.trades]

    g0_fills = _fill_keys(g0)
    g1_fills = _fill_keys(g1)
    g2_fills = _fill_keys(g2)
    g0_set = set(g0_fills)
    g1_set = set(g1_fills)
    g2_set = set(g2_fills)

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
        return {"index": idx, "date": (g0_trade or other or [None])[0], "g0": g0_trade, "other": other}

    div1 = _first_div(g0_fills, g1_fills)
    div2 = _first_div(g0_fills, g2_fills)

    def _later_blocked(pair: tuple[str, str] | None, result) -> bool:
        if not pair:
            return False
        for t in result.trades:
            if str(t.entry_date) == pair[0] and t.symbol == pair[1]:
                return int(t.blocked_exit_days or 0) > 0
        return False

    causal1 = []
    # first 10 G0 fills that G1 never took, on/after first div date
    div_date = div1["date"]
    g1_only = sorted(g1_set - g0_set)
    g0_only = sorted(g0_set - g1_set)
    for pair in g0_only:
        if div_date and pair[0] < div_date:
            continue
        causal1.append({
            "g0_fill": pair,
            "g1_rejected_gate": bool(g1_mat[iso_index[pair[0]], sym_j[pair[1]]]) if pair[0] in iso_index and pair[1] in sym_j else None,
            "later_blocked": _later_blocked(pair, g0),
        })
        if len(causal1) >= 10:
            break

    substitution = {
        "g1_fills": len(g1_fills),
        "g0_fills": len(g0_fills),
        "shared": len(g0_set & g1_set),
        "g0_only": len(g0_only),
        "g1_only": len(g1_only),
        "path_dependent_substitution": len(g1_only),
    }

    window_path = []
    if div_date:
        for row in g0_trace.days:
            if row["date"] < div_date:
                continue
            if len(window_path) >= 15:
                break
            g1d = next((r for r in g1_trace.days if r["date"] == row["date"]), None)
            window_path.append({
                "date": row["date"],
                "g0_nav": row["nav"], "g1_nav": None if not g1d else g1d["nav"],
                "g0_cash": row["cash"], "g1_cash": None if not g1d else g1d["cash"],
                "g0_exp": row["exposure"], "g1_exp": None if not g1d else g1d["exposure"],
                "g0_fills": row["fills"], "g1_fills": None if not g1d else g1d["fills"],
            })

    # invariants across G0 days
    for row in g0_trace.days:
        if row["exposure"] > MAX_EXPOSURE + 1e-6:
            g0_trace.exp_violations += 1

    bug = (
        g0_trace.nav_violations > 0
        or g0_trace.cash_violations > 0
        or g0_trace.exp_violations > 0
        or stuck > 0
        or not limit_join.get("checked")
        or not exp_ok
    )

    if bug:
        verdict = "D"
    else:
        lock_frac = (blocked_mv / nav_d) if nav_d else 0.0
        if causes["C_cannot_sell"] and lock_frac >= 0.20:
            verdict = "A"
        elif causes["E_lot_unusable"] and not causes["C_cannot_sell"] and (dead_eod or {}).get("holdings", 1) == 0:
            verdict = "C" if reject_after["LOT_TOO_SMALL"] < 100 else "E"
        elif substitution["path_dependent_substitution"] > 50 and (causes["A_mv_near_nav"] or causes["E_lot_unusable"]):
            verdict = "B"
        elif causes["A_mv_near_nav"] and not causes["C_cannot_sell"] and reject_after["EXPOSURE_LIMIT"] > 0:
            verdict = "C"
        else:
            verdict = "E"

    signals_after = int(sum(r["signals"] for r in after))
    g0_fwd_trades = [t for t in g0.trades if str(t.entry_date) >= FORWARD_START.isoformat()]
    payload = {
        "kind": AUDIT,
        "head": head,
        "phase_3_7_spec_sha256": sha,
        "spec_path": str(SPEC_PATH),
        "target": {"structure": "S1-A", "entry": "E1", "exit": "X1", "sizing": "P5", "gate": "G0"},
        "forward": {"start": "2022-01-01", "end": "2026-08-18"},
        "s1_signals_total": s1_n,
        "s1_forward_signals": int(s1_signal.sum()),
        "g0_fills": len(g0_fwd_trades),
        "g0_nav": float(g0.equity_curve[-1]["value"]) if g0.equity_curve else None,
        "death": death,
        "at_death": dead_eod,
        "holdings_at_death": holdings_at_death,
        "blocked_holdings": len(blocked_held),
        "blocked_mv": blocked_mv,
        "blocked_pct_nav": None if not nav_d else blocked_mv / nav_d,
        "past_intended_exit_holdings": len(past_exit),
        "capital_lock": {
            "nav": nav_d,
            "cash": None if not dead_eod else dead_eod["cash"],
            "marked_holdings": mv_d,
            "tradable_mv": tradable_mv,
            "blocked_mv": blocked_mv,
            "past_exit_tradable_mv": past_tradable_mv,
            "past_exit_blocked_mv": past_blocked_mv,
        },
        "causes": causes,
        "reject_after_death": reject_after,
        "supply": supply,
        "timeline_window": timeline,
        "top20_lock_episodes": top20,
        "long_blocked_exits": long_blocks,
        "retry_eventually_works": retried_ok,
        "stuck_exit_bug": stuck,
        "invariants": {
            "nav_violations": g0_trace.nav_violations,
            "cash_violations": g0_trace.cash_violations,
            "exposure_violations": g0_trace.exp_violations,
            "limit_join": limit_join,
            "exposure_formula_ok": exp_ok,
            "ticker_cap_absent": True,
        },
        "divergence_g1": {
            **div1,
            "g0_trade_blocked": _later_blocked(div1.get("g0"), g0),
            "first10": causal1,
            "substitution": substitution,
            "path_window": window_path,
        },
        "divergence_g2": {
            **div2,
            "g0_only": len(g0_set - g2_set),
            "g2_only": len(g2_set - g0_set),
            "shared": len(g0_set & g2_set),
            "g2_fills": len(g2_fills),
            "g2_nav": float(g2.equity_curve[-1]["value"]) if g2.equity_curve else None,
        },
        "g1_nav": float(g1.equity_curve[-1]["value"]) if g1.equity_curve else None,
        "g1_fills": len(g1.trades),
        "signals_after_death": signals_after,
        "selector_continues": signals_after > 0,
        "verdict": verdict,
        "peak_rss_mb": round(max(peak, process_rss_mb()), 1),
        "cost_model": "COST_MODEL_PARTIAL",
        "feature_names": names,
    }
    if max_symbols is None:
        ResearchCache.default().write_audit(AUDIT, payload)
    return payload


def main() -> int:
    payload = run_forensics()
    print(json.dumps({
        "verdict": payload["verdict"],
        "dead_book_start": payload["death"],
        "at_death": payload["at_death"],
        "supply": payload["supply"],
        "reject_after_death": payload["reject_after_death"],
        "blocked_pct_nav": payload["blocked_pct_nav"],
        "divergence_g1": {k: payload["divergence_g1"][k] for k in ("date", "g0", "other", "substitution")},
        "stuck_exit_bug": payload["stuck_exit_bug"],
        "peak_rss_mb": payload["peak_rss_mb"],
        "g0_fills": payload["g0_fills"],
        "g0_nav": payload["g0_nav"],
        "invariants": payload["invariants"],
        "selector_continues": payload["selector_continues"],
    }, indent=2, default=str))
    return 0 if payload["invariants"]["nav_violations"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

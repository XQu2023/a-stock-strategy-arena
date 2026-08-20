"""S1 dead-book forensics tests. Synthetic markets only. No 5886 scan."""
from __future__ import annotations

from datetime import date
from inspect import getsource

import numpy as np

from app.research.arena.s1_dead_book_forensics import (
    capacity_reject_class,
    classify_block_reason,
    find_dead_book,
)
from app.research.arena.trading_market import align_members_to_symbols, load_trading_market
from app.research.arena.trading_portfolio_v2 import simulate_portfolio_v2
from app.research.arena.trading_spec_v2 import LOT_SIZE, MAX_EXPOSURE
from tests.research.test_trading_arena_v2 import _mini_market


def test_dead_book_date_is_day_after_last_buy():
    class T:
        def __init__(self, entry, exit_):
            self.entry_date = entry
            self.exit_date = exit_

    dates = (date(2022, 1, 4), date(2022, 1, 5), date(2022, 1, 6), date(2022, 1, 7))
    trades = [T("2022-01-04", "2022-01-05"), T("2022-01-05", "2022-01-06")]
    out = find_dead_book(trades, dates, forward_start=date(2022, 1, 1))
    assert out["last_buy"] == "2022-01-05"
    assert out["last_sell"] == "2022-01-06"
    assert out["dead_book_start"] == "2022-01-06"


def test_signals_continue_after_lot_death():
    market = _mini_market(n_days=12, n_sym=3, price=80.0)
    signal = np.zeros((12, 3), dtype=bool)
    signal[1, 0] = True
    signal[6, 1] = True
    signal[8, 2] = True
    days = []

    def hook(event):
        if event.get("event") == "eod":
            days.append(event)

    result = simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=5, tier=0.05, max_positions=20, initial_capital=10_000.0,
        circ_mv=market.selection.circ_mv.astype(np.float64), audit_hook=hook,
    )
    later = [d for d in days if d["date"] >= market.dates[7].isoformat()]
    assert any(int((d.get("flow") or {}).get("signals") or 0) > 0 for d in later)
    assert result.capacity["fills"] == 0
    assert result.capacity["LOT_TOO_SMALL"] >= 1


def test_exit_retry_blocked_to_tradable():
    market = _mini_market(n_days=14, n_sym=1, price=10.0)
    signal = np.zeros((14, 1), dtype=bool)
    signal[1, 0] = True
    for i in (7, 8):
        market.selection.open[i, 0] = 9.0
        market.selection.high[i, 0] = 9.0
        market.selection.low[i, 0] = 9.0
        market.selection.close[i, 0] = 9.0
        market.down_limit[i, 0] = 9.0
    result = simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=5, tier=0.05, max_positions=20,
        circ_mv=market.selection.circ_mv.astype(np.float64),
    )
    assert result.trades
    assert result.trades[0].blocked_exit_days >= 1
    assert str(result.trades[0].exit_date) >= market.dates[9].isoformat()


def test_cash_and_exposure_accounting_and_stale_mark():
    market = _mini_market(n_days=10, n_sym=4, price=10.0)
    signal = np.zeros((10, 4), dtype=bool)
    signal[1] = True
    days = []

    def hook(event):
        if event.get("event") == "eod":
            days.append(event)

    result = simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=20, tier=0.05, max_positions=20,
        circ_mv=market.selection.circ_mv.astype(np.float64), audit_hook=hook,
    )
    assert all(abs(d["nav"] - d["cash"] - d["market_value"]) < 0.05 for d in days)
    assert all(d["cash"] >= -1e-9 for d in days)
    assert all((d["market_value"] / d["nav"] <= MAX_EXPOSURE + 1e-6) if d["nav"] > 0 else True for d in days)
    assert result.capacity["MAX_POSITIONS"] == 0
    halted = _mini_market(n_days=10, n_sym=1, price=10.0)
    sig = np.zeros((10, 1), dtype=bool)
    sig[1, 0] = True
    halted.selection.open[6, 0] = 0.0
    halted.selection.high[6, 0] = 0.0
    halted.selection.low[6, 0] = 0.0
    halted.selection.close[6, 0] = 0.0
    eod = []

    def hook2(event):
        if event.get("event") == "eod":
            eod.append(event)

    simulate_portfolio_v2(
        halted, sig, selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=20, tier=0.05, max_positions=20,
        circ_mv=halted.selection.circ_mv.astype(np.float64), audit_hook=hook2,
    )
    row = next(d for d in eod if d["date"] == halted.dates[6].isoformat())
    assert row["n_positions"] == 1
    assert abs(row["nav"] - row["cash"] - row["market_value"]) < 0.05
    assert row["market_value"] > 0


def test_path_divergence_when_gate_rejects_first_fill():
    market = _mini_market(n_days=10, n_sym=3, price=10.0)
    signal = np.zeros((10, 3), dtype=bool)
    signal[1] = True
    reject = np.zeros((10, 3), dtype=bool)
    reject[1, 0] = True
    g0 = simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=5, tier=0.05, max_positions=20,
        circ_mv=market.selection.circ_mv.astype(np.float64),
    )
    g1 = simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=5, tier=0.05, max_positions=20,
        circ_mv=market.selection.circ_mv.astype(np.float64), gate_reject=reject,
    )
    g0_first = (g0.trades[0].entry_date, g0.trades[0].symbol)
    g1_first = (g1.trades[0].entry_date, g1.trades[0].symbol)
    assert g0_first != g1_first
    assert g1.capacity["RISK_GATE"] >= 1


def test_ts_code_limit_join_and_deterministic_replay():
    from types import SimpleNamespace

    members = [SimpleNamespace(symbol="000001.SZ"), SimpleNamespace(symbol="002827.SZ")]
    aligned = align_members_to_symbols(members, ("002827.SZ", "000001.SZ"))
    assert [item.symbol for item in aligned] == ["002827.SZ", "000001.SZ"]
    text = getsource(load_trading_market)
    assert "align_members_to_symbols" in text
    assert "limit_tasks[task.symbol]" in text
    market = _mini_market(n_days=8, n_sym=4, price=10.0)
    signal = np.zeros((8, 4), dtype=bool)
    signal[1] = True
    kwargs = dict(
        selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=5, tier=0.05, max_positions=20,
        circ_mv=market.selection.circ_mv.astype(np.float64),
    )
    a = simulate_portfolio_v2(market, signal, **kwargs)
    b = simulate_portfolio_v2(market, signal, **kwargs)
    assert [t.symbol for t in a.trades] == [t.symbol for t in b.trades]
    assert a.capacity["fills"] == b.capacity["fills"]


def test_capacity_reject_classes_and_block_reason():
    assert capacity_reject_class(
        cash=100.0, equity=100000.0, market_value=98000.0, open_px=10.0, tier=0.05, buy_cost=0.001,
    ) in {"exp_only", "both"}
    assert capacity_reject_class(
        cash=50.0, equity=100000.0, market_value=1000.0, open_px=10.0, tier=0.05, buy_cost=0.001,
    ) == "cash_only"
    lot = capacity_reject_class(
        cash=100000.0, equity=100000.0, market_value=0.0, open_px=80.0, tier=0.05, buy_cost=0.001,
    )
    assert lot in {"lot_only", "OTHER"}
    assert classify_block_reason("sell_limit_down") == "LIMIT_DOWN"
    assert classify_block_reason("halted") == "SUSPENSION"
    assert LOT_SIZE == 100
    assert MAX_EXPOSURE == 1.0

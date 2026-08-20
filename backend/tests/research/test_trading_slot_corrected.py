"""Slot-corrected V2 simulator tests. Synthetic only. No 5886 scan."""
from __future__ import annotations

from inspect import getsource

import numpy as np

from app.research.arena.trading_portfolio_v2 import simulate_portfolio_v2
from app.research.arena.trading_spec_v2 import spec_sha256
from tests.research.test_trading_arena_v2 import _mini_market

V2_SHA_FROZEN = "2900c36a39342ea3b8b06393b69a7d998afa5985377e1ca4335687b9f62cb770"


def test_frozen_v2_spec_sha_unchanged():
    assert spec_sha256() == V2_SHA_FROZEN


def test_no_ticker_count_rejection_in_source():
    text = getsource(simulate_portfolio_v2)
    assert "len(positions) >= max_positions" not in text


def _drop_held_marks(market, *, from_day: int, n_held: int, factor: float) -> None:
    for name in ("open", "high", "low", "close"):
        getattr(market.selection, name)[from_day:, :n_held] *= factor


def test_more_than_twenty_holdings_when_cash_and_exposure_allow():
    market = _mini_market(n_days=10, n_sym=21, price=10.0)
    signal = np.zeros((10, 21), dtype=bool)
    signal[0, :20] = True
    _drop_held_marks(market, from_day=2, n_held=20, factor=0.55)
    signal[4, 20] = True
    result = simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=20, tier=0.05, max_positions=20,
        circ_mv=market.selection.circ_mv.astype(np.float64),
    )
    assert result.capacity["MAX_POSITIONS"] == 0
    held = max(int(row["n_positions"]) for row in result.equity_curve)
    assert held == 21
    assert result.capacity["fills"] == 21
    buy_day = next(row for row in result.equity_curve if int(row["n_positions"]) == 21)
    assert buy_day["exposure"] <= 1.0 + 1e-9
    assert all(row["cash"] >= -1e-9 for row in result.equity_curve)
    assert all(row["exposure"] <= 1.0 + 1e-9 for row in result.equity_curve)


def test_more_than_ten_holdings_under_p10():
    market = _mini_market(n_days=10, n_sym=12, price=10.0)
    signal = np.zeros((10, 12), dtype=bool)
    signal[0, :10] = True
    _drop_held_marks(market, from_day=2, n_held=10, factor=0.50)
    signal[4, 10] = True
    result = simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-D", priority="smallest_first",
        max_hold_days=20, tier=0.10, max_positions=10,
        circ_mv=market.selection.circ_mv.astype(np.float64),
    )
    assert result.capacity["MAX_POSITIONS"] == 0
    held = max(int(row["n_positions"]) for row in result.equity_curve)
    assert held > 10
    assert result.capacity["fills"] > 10
    assert all(row["exposure"] <= 1.0 + 1e-9 for row in result.equity_curve)


def test_insufficient_cash_not_ticker_count():
    market = _mini_market(n_days=10, n_sym=21, price=10.0)
    signal = np.zeros((10, 21), dtype=bool)
    signal[0, :20] = True
    for name in ("open", "high", "low", "close"):
        getattr(market.selection, name)[:, 20] = 250.0
    market.up_limit[:, 20] = 275.0
    market.down_limit[:, 20] = 225.0
    signal[4, 20] = True
    result = simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=20, tier=0.05, max_positions=20,
        circ_mv=market.selection.circ_mv.astype(np.float64),
    )
    assert result.capacity["MAX_POSITIONS"] == 0
    assert result.capacity["fills"] == 20
    assert max(int(row["n_positions"]) for row in result.equity_curve) == 20
    assert result.capacity["INSUFFICIENT_CASH"] >= 1 or result.capacity["LOT_TOO_SMALL"] >= 1


def test_exposure_limit_not_ticker_count():
    market = _mini_market(n_days=8, n_sym=21, price=1.0)
    signal = np.zeros((8, 21), dtype=bool)
    signal[0] = True
    result = simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=20, tier=0.05, max_positions=20,
        circ_mv=market.selection.circ_mv.astype(np.float64),
    )
    assert result.capacity["MAX_POSITIONS"] == 0
    assert result.capacity["EXPOSURE_LIMIT"] >= 1
    assert all(row["exposure"] <= 1.0 + 1e-9 for row in result.equity_curve)
    assert all(row["cash"] >= -1e-9 for row in result.equity_curve)


def test_blocked_holding_stays_in_nav_and_releases_no_cash():
    market = _mini_market(n_days=12, n_sym=1, price=10.0)
    signal = np.zeros((12, 1), dtype=bool)
    signal[1, 0] = True
    market.selection.open[7, 0] = 9.0
    market.selection.high[7, 0] = 9.0
    market.selection.low[7, 0] = 9.0
    market.selection.close[7, 0] = 9.0
    eod = []

    def hook(event):
        if event.get("event") == "eod":
            eod.append(event)

    result = simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=5, tier=0.05, max_positions=20,
        circ_mv=market.selection.circ_mv.astype(np.float64),
        audit_hook=hook,
    )
    blocked = next(row for row in eod if row["date"] == market.dates[7].isoformat())
    assert blocked["n_positions"] == 1
    assert blocked["n_blocked"] == 1
    assert abs(blocked["nav"] - blocked["cash"] - blocked["market_value"]) < 0.05
    prior = next(row for row in eod if row["date"] == market.dates[6].isoformat())
    assert blocked["cash"] == prior["cash"]
    assert result.trades[0].blocked_exit_days >= 1


def test_already_held_and_lot_size_still_enforced():
    market = _mini_market(n_days=12, n_sym=1, price=10.0)
    signal = np.zeros((12, 1), dtype=bool)
    signal[1, 0] = True
    signal[2, 0] = True
    held = simulate_portfolio_v2(
        market, signal, selector="S9", structure_id="S9-A", priority="s9_intensity",
        max_hold_days=20, tier=0.05, max_positions=20,
        rank_keys=(np.zeros((12, 1)),),
    )
    assert held.capacity["fills"] == 1
    assert held.capacity["ALREADY_HELD"] >= 1
    expensive = _mini_market(n_days=8, n_sym=1, price=80.0)
    sig = np.zeros((8, 1), dtype=bool)
    sig[1, 0] = True
    lots = simulate_portfolio_v2(
        expensive, sig, selector="S9", structure_id="S9-A", priority="s9_intensity",
        max_hold_days=20, tier=0.05, max_positions=20, initial_capital=10000.0,
        rank_keys=(np.zeros((8, 1)),),
    )
    assert lots.capacity["LOT_TOO_SMALL"] == 1
    assert lots.capacity["fills"] == 0


def test_deterministic_replay_and_no_max_positions():
    market = _mini_market(n_days=10, n_sym=8, price=10.0)
    signal = np.zeros((10, 8), dtype=bool)
    signal[1] = True
    kwargs = dict(
        selector="S9", structure_id="S9-A", priority="s9_intensity",
        max_hold_days=20, tier=0.05, max_positions=2,
        rank_keys=(np.zeros((10, 8)),),
    )
    a = simulate_portfolio_v2(market, signal, **kwargs)
    b = simulate_portfolio_v2(market, signal, **kwargs)
    assert a.capacity["fills"] == b.capacity["fills"]
    assert a.capacity["MAX_POSITIONS"] == 0
    assert b.capacity["MAX_POSITIONS"] == 0
    assert [t.symbol for t in a.trades] == [t.symbol for t in b.trades]

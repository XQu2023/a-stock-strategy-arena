"""Slot / capital-lock audit tests. Synthetic only. Does not rerun V2."""
from __future__ import annotations

from inspect import getsource

import numpy as np

from app.research.arena.trading_portfolio import simulate_portfolio
from app.research.arena.trading_portfolio_v2 import simulate_portfolio_v2
from app.research.arena.trading_slot_audit import (
    classify_max_positions_event,
    longest_session_streak,
)
from app.research.arena.trading_spec_v2 import require_valid_spec, spec_sha256
from tests.research.test_trading_arena_v2 import _mini_market


def test_v2_spec_unchanged_during_slot_audit():
    spec = require_valid_spec()
    assert spec["position_sizes"]["P5"]["max_simultaneous_positions"] == 20
    assert len(spec_sha256()) == 64


def test_v1_has_no_ticker_slot_cap():
    text = getsource(simulate_portfolio)
    assert "max_positions" not in text
    assert "MAX_POSITIONS" not in text
    assert "buy_exposure" in text
    assert "buy_cash" in text


def test_v2_ticker_count_cap_removed():
    text = getsource(simulate_portfolio_v2)
    assert "len(positions) >= max_positions" not in text
    assert "EXPOSURE_LIMIT" in text


def test_classify_artificial_slot_when_cash_can_buy():
    label = classify_max_positions_event({
        "source": "count_cap",
        "cash": 40000.0,
        "nav": 100000.0,
        "market_value": 60000.0,
        "n_positions": 20,
        "max_positions": 20,
        "tier": 0.05,
        "open_px": 10.0,
        "buy_cost": 0.0007,
        "intended_cny": 5000.0,
    })
    assert label == "ARTIFICIAL_SLOT_CONSTRAINT"


def test_classify_true_capital_when_cash_cannot_buy():
    label = classify_max_positions_event({
        "source": "count_cap",
        "cash": 50.0,
        "nav": 100000.0,
        "market_value": 99950.0,
        "n_positions": 20,
        "max_positions": 20,
        "tier": 0.05,
        "open_px": 10.0,
        "buy_cost": 0.0007,
        "intended_cny": 5000.0,
    })
    assert label == "TRUE_CAPITAL_CONSTRAINT"


def test_classify_both_when_slot_full_and_exposure_binds():
    label = classify_max_positions_event({
        "source": "count_cap",
        "cash": 40000.0,
        "nav": 100000.0,
        "market_value": 98000.0,
        "n_positions": 20,
        "max_positions": 20,
        "tier": 0.05,
        "open_px": 10.0,
        "buy_cost": 0.0007,
        "intended_cny": 5000.0,
    })
    assert label == "BOTH"


def test_classify_exposure_cap_without_slot_is_capital():
    label = classify_max_positions_event({
        "source": "exposure_cap",
        "cash": 100.0,
        "nav": 100000.0,
        "market_value": 99900.0,
        "n_positions": 8,
        "max_positions": 20,
        "tier": 0.05,
        "open_px": 10.0,
        "buy_cost": 0.0007,
        "intended_cny": 5000.0,
    })
    assert label == "TRUE_CAPITAL_CONSTRAINT"


def test_classify_insufficient_without_price_on_count_cap():
    label = classify_max_positions_event({
        "source": "count_cap",
        "cash": 40000.0,
        "nav": 100000.0,
        "market_value": 60000.0,
        "n_positions": 20,
        "max_positions": 20,
        "tier": 0.05,
        "open_px": None,
        "buy_cost": 0.0007,
        "intended_cny": 5000.0,
    })
    assert label == "INSUFFICIENT_INFORMATION"


def test_five_percent_is_equity_before_buy_phase():
    market = _mini_market(n_days=8, n_sym=1, price=10.0)
    signal = np.zeros((8, 1), dtype=bool)
    signal[1, 0] = True
    result = simulate_portfolio_v2(
        market, signal, selector="S9", structure_id="S9-A", priority="s9_intensity",
        max_hold_days=20, tier=0.05, max_positions=20,
        rank_keys=(np.zeros((8, 1)),),
    )
    assert result.trades
    assert abs(result.trades[0].entry_value / 100000.0 - result.trades[0].position_pct) < 1e-9
    assert 0.04 < result.trades[0].position_pct < 0.06


def test_blocked_exit_does_not_release_cash_or_drop_holding():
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
    blocked_day = next(row for row in eod if row["date"] == market.dates[7].isoformat())
    assert blocked_day["n_positions"] == 1
    assert blocked_day["cash"] < 100000.0
    assert blocked_day["n_blocked"] == 1
    assert abs(blocked_day["nav"] - blocked_day["cash"] - blocked_day["market_value"]) < 0.05
    assert result.trades[0].blocked_exit_days >= 1


def test_audit_hook_does_not_change_fills():
    market = _mini_market(n_days=10, n_sym=5, price=10.0)
    signal = np.zeros((10, 5), dtype=bool)
    signal[1] = True
    kwargs = dict(
        selector="S9", structure_id="S9-A", priority="s9_intensity",
        max_hold_days=20, tier=0.05, max_positions=2,
        rank_keys=(np.zeros((10, 5)),),
    )
    plain = simulate_portfolio_v2(market, signal, **kwargs)
    hooked = simulate_portfolio_v2(market, signal, audit_hook=lambda _e: None, **kwargs)
    assert plain.capacity["fills"] == hooked.capacity["fills"]
    assert plain.capacity["MAX_POSITIONS"] == hooked.capacity["MAX_POSITIONS"]
    assert [t.symbol for t in plain.trades] == [t.symbol for t in hooked.trades]


def test_longest_artificial_slot_streak_uses_sessions():
    sessions = ["2017-01-03", "2017-01-04", "2017-01-05", "2017-01-06", "2017-01-09"]
    flagged = {"2017-01-04", "2017-01-05", "2017-01-06"}
    out = longest_session_streak(flagged, sessions)
    assert out["days"] == 3
    assert out["start"] == "2017-01-04"
    assert out["end"] == "2017-01-06"

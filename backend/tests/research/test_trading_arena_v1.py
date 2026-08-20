"""Trading Arena V1 tests. Synthetic matrices only. No 5886 scan."""
from __future__ import annotations

from datetime import date, timedelta
from inspect import getsource

import numpy as np

from app.research.arena.selection_engines import build_engine_masks
from app.research.arena.selection_market import SelectionMarket
from app.research.arena.selection_spec import spec_sha256 as selection_sha
from app.research.arena.trading_exec import gap_ok, matcher_config, scan_fills
from app.research.arena.trading_market import TradingMarket
from app.research.arena.trading_metrics import summarize_portfolio
from app.research.arena.trading_portfolio import simulate_portfolio
from app.research.arena.trading_spec import (
    SELECTION_SHA_FROZEN,
    SPEC_PATH,
    require_valid_spec,
    spec_sha256,
    validate_spec,
)
from app.research.universe import HistoricalUniverse, InstrumentLifetime


def test_trading_spec_is_frozen_and_selection_sha_unchanged():
    spec = require_valid_spec()
    assert spec["parameter_search"] == "forbidden"
    assert spec["regime_filter"] == "forbidden"
    assert spec["selection_mutation"] == "forbidden"
    assert spec["selectors"] == ["S9", "S1"]
    assert spec["costs"]["stamp_tax_pct"] is None
    assert spec["costs"]["cost_model_partial"] is True
    assert selection_sha() == SELECTION_SHA_FROZEN
    assert spec["selection_arena_v1_sha256"] == SELECTION_SHA_FROZEN
    assert len(spec_sha256()) == 64
    assert SPEC_PATH.exists()
    mutated = dict(spec)
    mutated["s9"] = dict(spec["s9"])
    mutated["s9"]["selection"] = "retuned"
    assert validate_spec(mutated)


def test_frozen_s9_and_s1_source_unchanged():
    text = getsource(build_engine_masks)
    assert "ret5 <= -0.12" in text
    assert "ret20 <= -0.15" in text
    assert "adj_close > feat.adj_open" in text
    assert "rank_circ, elig, 0.10" in text
    assert "regime" not in text


def test_entry_timing_is_next_open():
    market = _mini_market(n_days=8, n_sym=2, price=10.0)
    signal = np.zeros((8, 2), dtype=bool)
    signal[1, 0] = True
    scan = scan_fills(market, signal, selector="S9", entry_id="E1")
    assert scan.fill_index[1, 0] == 2
    assert abs(scan.fill_price[1, 0] - 10.0) < 1e-9


def test_d1_gap_rules():
    assert gap_ok("E1", "S9", 12.0, 10.0)
    assert not gap_ok("E2", "S9", 10.0, 10.0)
    assert gap_ok("E3", "S9", 10.2, 10.0)
    assert not gap_ok("E3", "S9", 10.4, 10.0)
    assert gap_ok("E4", "S9", 10.0, 10.0)
    assert not gap_ok("E4", "S9", 10.01, 10.0)
    assert gap_ok("E5", "S9", 9.8, 10.0)
    assert not gap_ok("E5", "S9", 9.6, 10.0)
    assert gap_ok("E2", "S1", 10.2, 10.0)


def test_fixed_exit_max_hold():
    market = _mini_market(n_days=12, n_sym=1, price=10.0)
    signal = np.zeros((12, 1), dtype=bool)
    signal[1, 0] = True
    result = simulate_portfolio(
        market, signal, selector="S9", entry_id="E1", max_hold_days=5,
        rank_keys=(np.zeros((12, 1)),),
    )
    assert result.trades
    assert result.trades[0].exit_reason == "max_hold"
    assert result.trades[0].duration >= 5


def test_stop_take_same_bar_assumes_stop_first():
    market = _mini_market(n_days=8, n_sym=1, price=10.0)
    market.selection.high[3, 0] = 13.0
    market.selection.low[3, 0] = 8.0
    signal = np.zeros((8, 1), dtype=bool)
    signal[1, 0] = True
    result = simulate_portfolio(
        market, signal, selector="S9", entry_id="E1", max_hold_days=20,
        stop_loss_pct=0.08, take_profit_pct=0.15,
        rank_keys=(np.zeros((8, 1)),),
    )
    assert result.same_bar_ambiguity >= 1
    assert result.trades
    assert result.trades[0].exit_reason == "stop_loss"


def test_sizing_20_30_50_and_conflict_priority():
    market = _mini_market(n_days=10, n_sym=3, price=10.0)
    signal = np.zeros((10, 3), dtype=bool)
    signal[1] = True
    circ = np.array([[30.0, 10.0, 20.0]] * 10)
    result = simulate_portfolio(
        market, signal, selector="S1", entry_id="E1", max_hold_days=5,
        tier=0.50, rank_keys=(circ,),
    )
    symbols = [t.symbol for t in result.trades]
    assert "000001.SZ" in symbols
    assert len(result.trades) <= 2
    result20 = simulate_portfolio(
        market, signal, selector="S1", entry_id="E1", max_hold_days=5,
        tier=0.20, rank_keys=(circ,),
    )
    assert result20.trades
    assert max(t.position_pct for t in result20.trades) < 0.35


def test_mdd_disqualification():
    curve = [
        {"date": "2017-01-04", "value": 100000.0, "cash": 0.0, "exposure": 1.0},
        {"date": "2017-01-05", "value": 120000.0, "cash": 0.0, "exposure": 1.0},
        {"date": "2017-01-06", "value": 80000.0, "cash": 0.0, "exposure": 1.0},
    ]
    stats = summarize_portfolio(curve, [])
    assert stats["mdd"] > 0.30
    assert stats["status"] == "DISQUALIFIED"


def test_transaction_cost_applied_on_flat_round_trip():
    cfg = matcher_config()
    assert cfg.buy_cost_pct() == 0.0002 + 0.0005
    assert cfg.sell_cost_pct() == 0.0002 + 0.0005
    market = _mini_market(n_days=8, n_sym=1, price=10.0)
    signal = np.zeros((8, 1), dtype=bool)
    signal[1, 0] = True
    result = simulate_portfolio(
        market, signal, selector="S9", entry_id="E1", max_hold_days=1,
        rank_keys=(np.zeros((8, 1)),),
    )
    assert result.trades
    assert result.trades[0].pnl_pct < 0


def test_spec_forbids_regime_filter():
    spec = require_valid_spec()
    assert spec["regime"]["used_as_filter"] is False
    assert spec["regime_filter"] == "forbidden"


def _mini_market(*, n_days: int, n_sym: int, price: float) -> TradingMarket:
    dates = tuple(date(2017, 1, 3) + timedelta(days=i) for i in range(n_days))
    symbols = tuple(f"{i:06d}.SZ" for i in range(n_sym))
    ones = np.ones((n_days, n_sym), dtype=np.float32) * price
    vol = np.full((n_days, n_sym), 1_000_000.0, dtype=np.float32)
    adj = np.ones((n_days, n_sym), dtype=np.float32)
    eligible = np.ones((n_days, n_sym), dtype=bool)
    listed = np.ones((n_days, n_sym), dtype=bool)
    st_known = np.ones((n_days, n_sym), dtype=bool)
    selection = SelectionMarket(
        symbols=symbols,
        dates=dates,
        later_delisted=np.zeros(n_sym, dtype=bool),
        listed=listed,
        open=ones.copy(),
        high=ones * 1.01,
        low=ones * 0.99,
        close=ones.copy(),
        volume=vol,
        amount=vol * price,
        adj=adj,
        circ_mv=np.linspace(10, 100, n_sym).astype(np.float32) * np.ones((n_days, 1), dtype=np.float32),
        st_known=st_known,
        eligible=eligible,
        universe_sha="test",
        peak_rss_mb=1.0,
        leak=False,
    )
    lifetimes = []
    for symbol in symbols:
        lifetimes.append(InstrumentLifetime(
            symbol=symbol,
            asset_type="stock",
            list_date=date(2010, 1, 1),
            delist_date=None,
            list_date_known=True,
            delist_date_known=True,
            names_known=True,
            risk_warnings=(),
            risk_warnings_known=True,
            list_date_source="authoritative",
            delist_date_source="authoritative",
        ))
    return TradingMarket(
        selection=selection,
        up_limit=ones * 1.1,
        down_limit=ones * 0.9,
        st_risk=np.zeros((n_days, n_sym), dtype=bool),
        universe=HistoricalUniverse.from_lifetimes(lifetimes, includes_delisted=True),
        peak_rss_mb=1.0,
    )

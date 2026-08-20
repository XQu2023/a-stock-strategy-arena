"""Phase 3.1 arena specification, PIT delay, and 20/30/50 allocation tests."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from app.research.arena.data import ArenaMarket
from app.research.arena.features import build_features, lagged_return, ordinary_limit_up
from app.research.arena.metrics import summarize_result
from app.research.arena.portfolio import simulate_arena
from app.research.arena.signals import StrategySignals, _delay_present
from app.research.arena.spec import (
    ALLOWED_TIERS,
    DRAWDOWN_HARD_LIMIT,
    FROZEN_SPEC,
    SPEC_PATH,
    canonical_spec_text,
    require_valid_spec,
    spec_sha256,
    validate_spec,
    write_frozen_spec,
)
from app.research.tushare.limits import interpret_limit_pair
from app.research.universe import HistoricalUniverse, InstrumentLifetime


def test_write_and_validate_frozen_spec():
    write_frozen_spec(SPEC_PATH)
    loaded = require_valid_spec()
    assert loaded == FROZEN_SPEC
    assert validate_spec(loaded) == []
    digest = spec_sha256()
    assert len(digest) == 64
    assert SPEC_PATH.read_text(encoding="utf-8") == canonical_spec_text()
    mutated = dict(loaded)
    mutated["research_window"] = {"start": "2018-01-01", "end": "2026-08-18"}
    assert validate_spec(mutated)


def test_spec_forbids_search_and_keeps_capital_rules():
    spec = require_valid_spec()
    assert spec["parameter_search"] == "forbidden"
    assert spec["capital"]["allowed_tiers"] == list(ALLOWED_TIERS)
    assert spec["capital"]["max_single_position"] == 0.50
    assert spec["risk"]["max_drawdown_hard_limit"] == DRAWDOWN_HARD_LIMIT
    assert spec["execution"]["entry_fill"] == "open_t+1"
    assert spec["execution"]["intraday"] is False


def _market(n_days: int = 40, symbols: tuple[str, ...] = ("AAA.SH", "BBB.SH", "CCC.SH")) -> ArenaMarket:
    start = date(2017, 1, 3)
    dates = tuple(start + timedelta(days=i) for i in range(n_days))
    n = len(symbols)
    shape = (n_days, n)
    close = np.full(shape, 10.0)
    for j in range(n):
        close[:, j] = 10.0 + 0.01 * np.arange(n_days)
    open_px = close.copy()
    high = close + 0.2
    low = close - 0.2
    volume = np.full(shape, 1_000_000.0)
    amount = np.full(shape, 50_000.0)
    adj = np.ones(shape)
    present = np.ones(shape, dtype=bool)
    eligible = np.ones(shape, dtype=bool)
    up = close * 1.1
    down = close * 0.9
    lifetimes = [
        InstrumentLifetime(
            symbol=symbol,
            asset_type="stock",
            list_date=date(2010, 1, 1),
            list_date_known=True,
            delist_date_known=True,
            risk_warnings_known=True,
            list_date_source="authoritative",
            delist_date_source="authoritative",
        )
        for symbol in symbols
    ]
    limits_by_key = {}
    eligible_map = {}
    for i, day in enumerate(dates):
        for j, symbol in enumerate(symbols):
            limits_by_key[(symbol, day)] = {
                "up_limit": float(up[i, j]),
                "down_limit": float(down[i, j]),
            }
            eligible_map[(symbol, day)] = True
    return ArenaMarket(
        symbols=symbols,
        dates=dates,
        trade_start_index=2,
        open=open_px,
        high=high,
        low=low,
        close=close,
        volume=volume,
        amount=amount,
        adj_factor=adj,
        present=present,
        eligible=eligible,
        up_limit=up,
        down_limit=down,
        limit_source=np.ones(shape, dtype=np.int8),
        universe=HistoricalUniverse.from_lifetimes(lifetimes),
        sample_sha256="test",
        spec_sha256=spec_sha256(),
        limits_by_key=limits_by_key,
        eligible_map=eligible_map,
    )


def _blank_signals(market: ArenaMarket, **kwargs) -> StrategySignals:
    shape = market.close.shape
    return StrategySignals(
        strategy_id="TEST",
        entry=kwargs.get("entry", np.zeros(shape, dtype=bool)),
        exit=kwargs.get("exit", np.zeros(shape, dtype=bool)),
        tier=kwargs.get("tier", np.zeros(shape, dtype=np.float64)),
        strength=kwargs.get("strength", np.zeros(shape, dtype=np.float64)),
        stop_loss_pct=kwargs.get("stop_loss_pct", 0.50),
        take_profit_pct=kwargs.get("take_profit_pct"),
        max_hold_days=kwargs.get("max_hold_days", 10),
    )


def test_allocation_50_plus_50_skips_third():
    market = _market()
    entry = np.zeros(market.close.shape, dtype=bool)
    tier = np.zeros(market.close.shape)
    strength = np.zeros(market.close.shape)
    fill_day = 5
    entry[fill_day] = True
    tier[fill_day, 0] = 0.50
    tier[fill_day, 1] = 0.50
    tier[fill_day, 2] = 0.30
    strength[fill_day, 0] = 3
    strength[fill_day, 1] = 2
    strength[fill_day, 2] = 1
    result = simulate_arena(market, _blank_signals(market, entry=entry, tier=tier, strength=strength))
    held_or_traded = {trade.symbol for trade in result.trades}
    assert "AAA.SH" in held_or_traded
    assert "BBB.SH" in held_or_traded
    assert "CCC.SH" not in held_or_traded
    assert all(round(trade.position_pct, 2) <= 0.51 for trade in result.trades)


def test_leftover_cash_does_not_upgrade_tier():
    market = _market()
    entry = np.zeros(market.close.shape, dtype=bool)
    tier = np.zeros(market.close.shape)
    strength = np.zeros(market.close.shape)
    fill_day = 5
    entry[fill_day, 0] = True
    entry[fill_day, 1] = True
    tier[fill_day, 0] = 0.50
    tier[fill_day, 1] = 0.20
    strength[fill_day, 0] = 2
    strength[fill_day, 1] = 1
    result = simulate_arena(market, _blank_signals(market, entry=entry, tier=tier, strength=strength))
    by_symbol = {trade.symbol: trade for trade in result.trades}
    assert round(by_symbol["BBB.SH"].position_pct, 2) <= 0.21


def test_signal_delay_fills_next_present_bar_not_same_close():
    market = _market()
    raw = np.zeros(market.close.shape, dtype=bool)
    raw[8, 0] = True
    delayed = _delay_present(raw, market.present)
    assert not delayed[8, 0]
    assert delayed[9, 0]
    entry = delayed
    tier = np.zeros(market.close.shape)
    tier[9, 0] = 0.20
    strength = np.zeros(market.close.shape)
    strength[9, 0] = 1
    result = simulate_arena(market, _blank_signals(market, entry=entry, tier=tier, strength=strength, max_hold_days=2))
    assert result.trades
    assert result.trades[0].entry_date == market.dates[9].isoformat()
    assert result.trades[0].entry_price == float(market.open[9, 0])
    assert result.trades[0].entry_price != float(market.close[8, 0])


def test_lagged_return_does_not_read_future_bar():
    adj = np.arange(1, 21, dtype=np.float64).reshape(20, 1)
    ret = lagged_return(adj, 1)
    adj_future = adj.copy()
    adj_future[-1, 0] = 999.0
    ret_future = lagged_return(adj_future, 1)
    assert np.allclose(ret[:-1], ret_future[:-1], equal_nan=True)


def test_sentinel_pair_is_not_ordinary_limit_up():
    market = _market(n_days=5, symbols=("AAA.SH",))
    market.up_limit[:, 0] = 99999.99
    market.down_limit[:, 0] = 0.0
    market.limits_by_key = {
        (market.symbols[0], day): {"up_limit": 99999.99, "down_limit": 0.0}
        for day in market.dates
    }
    pair = interpret_limit_pair(99999.99, 0.0)
    assert pair.is_sentinel is True
    flags = ordinary_limit_up(market)
    assert bool(flags.any()) is False


def test_mdd_hard_gate_disqualifies_above_30pct():
    market = _market()
    curve = []
    nav = 100_000.0
    for i, day in enumerate(market.dates[market.trade_start_index :]):
        if i == 10:
            nav = 65_000.0
        curve.append({"date": day.isoformat(), "value": nav, "exposure": 1.0})
    from app.research.arena.portfolio import ArenaSimResult
    summary = summarize_result(
        ArenaSimResult(equity_curve=curve, trades=[], stats={}),
        window_start=date(2017, 1, 1),
        window_end=date(2026, 8, 18),
    )
    assert summary["max_drawdown"] < -0.30
    assert summary["status"] == "DISQUALIFIED"


def test_features_build_on_synthetic_market():
    market = _market()
    feat = build_features(market)
    assert feat.adj_close.shape == market.close.shape
    assert np.isfinite(feat.ret_1d[3, 0])
    assert feat.universe_median_ret20.shape[0] == market.close.shape[0]

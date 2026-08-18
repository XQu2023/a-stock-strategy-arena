"""Tradability Engine: 真实不可成交日不得产生虚构成交。"""
from __future__ import annotations

from datetime import date

from app.research.tradability import MarketBar, TradabilityContext, TradabilityEngine
from app.research.universe import (
    HistoricalUniverse,
    InstrumentLifetime,
    NameInterval,
    RiskWarningInterval,
)


def _bar(
    close: float = 10.0,
    *,
    volume: float | None = 1000.0,
    previous_close: float | None = 10.0,
    open_: float | None = None,
    high: float | None = None,
    low: float | None = None,
) -> MarketBar:
    price = close
    return MarketBar(
        open=open_ if open_ is not None else price,
        high=high if high is not None else price,
        low=low if low is not None else price,
        close=close,
        volume=volume,
        previous_close=previous_close,
        raw_open=open_ if open_ is not None else price,
        raw_high=high if high is not None else price,
        raw_low=low if low is not None else price,
        raw_close=close,
    )


def _ctx(
    bar: MarketBar,
    *,
    asset_type: str = "stock",
    fill_price: float | None = None,
    held_since: date | None = None,
    instrument=None,
) -> TradabilityContext:
    return TradabilityContext(
        bar=bar,
        asset_type=asset_type,  # type: ignore[arg-type]
        fill_price=fill_price,
        held_since=held_since,
        instrument=instrument,
    )


def test_halt_and_zero_volume_cannot_trade():
    engine = TradabilityEngine()
    halted = _bar(volume=0.0)
    buy = engine.can_buy("600000.SH", date(2024, 1, 3), _ctx(halted))
    sell = engine.can_sell("600000.SH", date(2024, 1, 3), _ctx(halted))
    assert not buy.allowed and buy.reason == "buy_no_volume"
    assert not sell.allowed and sell.reason == "sell_no_volume"


def test_missing_bar_cannot_trade():
    engine = TradabilityEngine()
    empty = MarketBar()
    assert engine.can_buy("600000.SH", date(2024, 1, 3), _ctx(empty)).reason == "buy_no_bar"


def test_unknown_volume_fails_closed():
    engine = TradabilityEngine()
    bar = _bar(volume=None)
    decision = engine.can_buy("600000.SH", date(2024, 1, 3), _ctx(bar))
    assert not decision.allowed
    assert decision.reason == "buy_unknown_volume"


def test_limit_up_blocks_buy_not_sell():
    engine = TradabilityEngine()
    # 主板 10%: 昨收 10 → 涨停 11.00
    bar = _bar(11.0, previous_close=10.0)
    buy = engine.can_buy("600000.SH", date(2024, 1, 3), _ctx(bar))
    sell = engine.can_sell("600000.SH", date(2024, 1, 3), _ctx(bar, held_since=date(2024, 1, 2)))
    assert not buy.allowed
    assert buy.reason == "buy_limit_up"
    assert sell.allowed


def test_limit_down_blocks_sell_not_buy():
    engine = TradabilityEngine()
    bar = _bar(9.0, previous_close=10.0)
    buy = engine.can_buy("600000.SH", date(2024, 1, 3), _ctx(bar))
    sell = engine.can_sell("600000.SH", date(2024, 1, 3), _ctx(bar, held_since=date(2024, 1, 2)))
    assert buy.allowed
    assert not sell.allowed
    assert sell.reason == "sell_limit_down"


def test_st_changes_main_board_limit_before_rule_change():
    universe = HistoricalUniverse.from_lifetimes([
        InstrumentLifetime(
            symbol="600001.SH",
            asset_type="stock",
            list_date=date(2000, 1, 4),
            risk_warnings=(RiskWarningInterval("*ST", date(2020, 1, 2)),),
            risk_warnings_known=True,
        ),
    ])
    engine = TradabilityEngine(universe)
    # ST 5%: 昨收 10 → 涨停 10.50。普通 10% 涨停 11.00 在 ST 规则下不可作为可买价。
    st_bar = _bar(10.50, previous_close=10.0)
    buy = engine.can_buy("600001.SH", date(2026, 7, 3), _ctx(st_bar))
    assert not buy.allowed
    assert buy.reason == "buy_limit_up"
    assert buy.limit_pct == 0.05
    assert buy.st_status == "*ST"


def test_chinext_star_beijing_limits():
    engine = TradabilityEngine()
    cases = [
        ("300001.SZ", 0.20, 12.0),
        ("688001.SH", 0.20, 12.0),
        ("830001.BJ", 0.30, 13.0),
    ]
    for symbol, expected_pct, limit_close in cases:
        bar = _bar(limit_close, previous_close=10.0)
        buy = engine.can_buy(symbol, date(2024, 1, 3), _ctx(bar))
        assert not buy.allowed, symbol
        assert buy.limit_pct == expected_pct, symbol
        assert buy.reason == "buy_limit_up", symbol


def test_etf_does_not_use_stock_st_limit():
    universe = HistoricalUniverse.from_lifetimes([
        InstrumentLifetime(
            symbol="510300.SH",
            asset_type="etf",
            list_date=date(2012, 5, 28),
            names=(NameInterval("某ST主题ETF", date(2012, 5, 28)),),
            names_known=True,
            risk_warnings_known=False,
        ),
    ])
    engine = TradabilityEngine(universe)
    # 若误套 ST 5%、10.50 会被当成涨停.ETF 应按 10%、10.50 可买。
    bar = _bar(10.50, previous_close=10.0)
    buy = engine.can_buy(
        "510300.SH",
        date(2024, 1, 3),
        _ctx(bar, asset_type="etf"),
    )
    assert buy.allowed
    assert buy.limit_pct == 0.10
    assert buy.st_status == "not_applicable"


def test_unknown_st_does_not_silently_use_five_percent():
    universe = HistoricalUniverse.from_lifetimes([
        InstrumentLifetime(
            symbol="600001.SH",
            asset_type="stock",
            list_date=date(2000, 1, 4),
            risk_warnings_known=False,
        ),
    ])
    engine = TradabilityEngine(universe)
    bar = _bar(10.50, previous_close=10.0)
    buy = engine.can_buy("600001.SH", date(2024, 1, 3), _ctx(bar))
    assert not buy.allowed
    assert buy.reason == "unknown_st_status"
    assert buy.st_status == "unknown"
    assert buy.limit_pct is None


def test_listing_and_delist_boundaries():
    universe = HistoricalUniverse.from_lifetimes([
        InstrumentLifetime(
            symbol="688999.SH",
            asset_type="stock",
            list_date=date(2021, 7, 22),
            delist_date=date(2024, 3, 1),
        ),
    ])
    engine = TradabilityEngine(universe)
    bar = _bar()
    before = engine.can_buy("688999.SH", date(2021, 7, 21), _ctx(bar))
    listed = engine.can_buy("688999.SH", date(2021, 7, 22), _ctx(bar))
    after = engine.can_sell(
        "688999.SH", date(2024, 3, 1), _ctx(bar, held_since=date(2024, 2, 1)),
    )
    assert before.reason == "not_listed"
    assert listed.allowed
    assert after.reason == "delisted"


def test_t_plus_one_blocks_same_day_sell_and_allows_next_session():
    engine = TradabilityEngine(t_plus_one=True)
    bar = _bar()
    same_day = engine.can_sell(
        "600000.SH", date(2024, 1, 3), _ctx(bar, held_since=date(2024, 1, 3)),
    )
    next_day = engine.can_sell(
        "600000.SH", date(2024, 1, 4), _ctx(bar, held_since=date(2024, 1, 3)),
    )
    assert not same_day.allowed
    assert same_day.reason == "t_plus_1"
    assert next_day.allowed


def test_failed_sell_keeps_position_until_tradable_day():
    engine = TradabilityEngine()
    open_position = True
    dates = [
        (date(2024, 1, 3), _bar(9.0, previous_close=10.0)),   # 跌停、卖不出
        (date(2024, 1, 4), _bar(9.2, previous_close=9.0)),    # 可卖
    ]
    sold_on: date | None = None
    for trade_date, bar in dates:
        decision = engine.can_sell(
            "600000.SH",
            trade_date,
            _ctx(bar, held_since=date(2024, 1, 2)),
        )
        if decision.allowed:
            open_position = False
            sold_on = trade_date
            break
        assert open_position
    assert sold_on == date(2024, 1, 4)
    assert not open_position


def test_unknown_previous_close_fails_closed():
    engine = TradabilityEngine()
    bar = _bar(previous_close=None)
    decision = engine.can_buy("600000.SH", date(2024, 1, 3), _ctx(bar))
    assert not decision.allowed
    assert decision.reason == "buy_unknown_previous_close"


def test_open_zero_high_zero_is_suspended():
    engine = TradabilityEngine()
    bar = MarketBar(
        open=0.0, high=0.0, low=10.0, close=10.0, volume=1000.0, previous_close=10.0,
        raw_open=0.0, raw_high=0.0, raw_low=10.0, raw_close=10.0,
    )
    decision = engine.can_buy("600000.SH", date(2024, 1, 3), _ctx(bar))
    assert decision.reason == "buy_suspended"

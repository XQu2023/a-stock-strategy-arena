"""Execution canonicalization audit. Does not change engine, Gate, or strategy."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from app.price_limits import MAIN_BOARD_ST_LIMIT_CHANGE_DATE, price_limit_pct
from app.research import gate as gate_mod
from app.research.gate import BLOCKING_REASONS, UNKNOWN_ST_STATUS
from app.research.tradability import MarketBar, TradabilityContext, TradabilityEngine
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.execution_canonical import (
    EXECUTION_AUDIT_NAME,
    SENTINEL_UP,
    classify_comparison,
    engine_limit_prices,
    execution_path_trace,
)
from app.research.tushare.limits import canonical_limit_prices, canonical_limit_source
from app.research.tushare.mapping import RESEARCH_START_DATE
from app.research.tushare.pit_validation import FROZEN_STAGE_B_END, PIT_AUDIT_NAME
from app.research.universe import HistoricalUniverse, InstrumentLifetime, RiskWarningInterval


def _universe(symbol: str, *, kind: str = "normal", known: bool = True) -> HistoricalUniverse:
    intervals: tuple[RiskWarningInterval, ...]
    if not known:
        intervals = (RiskWarningInterval("unknown", date(2010, 1, 1), None),)
    elif kind == "normal":
        intervals = ()
    else:
        intervals = (RiskWarningInterval(kind, date(2010, 1, 1), None),)  # type: ignore[arg-type]
    lifetime = InstrumentLifetime(
        symbol=symbol,
        asset_type="stock",
        list_date=date(2010, 1, 1),
        delist_date=None,
        list_date_known=True,
        delist_date_known=True,
        risk_warnings=intervals,
        risk_warnings_known=known,
        list_date_source="authoritative",
        delist_date_source="authoritative",
    )
    return HistoricalUniverse.from_lifetimes([lifetime])


def _bar(*, previous: float, close: float, volume: float = 1000.0) -> MarketBar:
    return MarketBar(
        open=close, high=close, low=close, close=close, volume=volume,
        previous_close=previous, raw_open=close, raw_high=close, raw_low=close, raw_close=close,
    )


def test_execution_path_trace_locked():
    trace = execution_path_trace()
    assert trace["simulate_portfolio_calls_matrix_tradability"] is True
    assert trace["matrix_tradability_constructs_tradability_engine"] is True
    assert trace["matrix_tradability_accepts_limit_lookup"] is True
    assert trace["tradability_engine_uses_price_limit_pct"] is True
    assert trace["tradability_engine_imports_canonical_limit_prices"] is True
    assert trace["tradability_engine_imports_stk_limit"] is True
    assert trace["canonical_prefers_stk_limit"] is True
    assert trace["fallback_requires_known_regime_and_pre_close"] is True
    assert trace["stage_c_runner_does_not_simulate_fills"] is True


def test_stk_limit_canonical_priority_unchanged():
    up, down, source = canonical_limit_prices(
        actual_up=11.0, actual_down=9.0, symbol="600000.SH",
        trade_date=date(2019, 1, 3), st_status="ST", pre_close=10.0,
    )
    assert source == "stk_limit"
    assert up == 11.0
    assert down == 9.0


def test_derived_fallback_not_relaxed():
    source = canonical_limit_source(
        actual_up=None, actual_down=None, symbol="600000.SH",
        trade_date=date(2019, 1, 3), st_known=False, pre_close=10.0,
    )
    assert source == "unknown"
    missing = canonical_limit_source(
        actual_up=None, actual_down=None, symbol="600000.SH",
        trade_date=date(2019, 1, 3), st_known=True, pre_close=None,
    )
    assert missing == "unknown"
    ok = canonical_limit_source(
        actual_up=None, actual_down=None, symbol="600000.SH",
        trade_date=date(2019, 1, 3), st_known=True, pre_close=10.0,
    )
    assert ok == "rule_fallback"


def test_unknown_st_fail_closed():
    engine = TradabilityEngine(_universe("600000.SH", known=False))
    decision = engine.can_buy(
        "600000.SH", date(2019, 1, 3),
        TradabilityContext(bar=_bar(previous=10.0, close=10.1), asset_type="stock"),
    )
    assert decision.allowed is False
    assert decision.reason == "unknown_st_status"


def test_normal_main_board_10pct():
    up, down, pct = engine_limit_prices(
        "600000.SH", date(2019, 1, 3), is_risk_warning=False, previous_close=10.0,
    )
    assert pct == 0.10
    assert up == 11.0
    assert down == 9.0


def test_historical_st_main_board_5pct():
    up, down, pct = engine_limit_prices(
        "600000.SH", date(2019, 1, 3), is_risk_warning=True, previous_close=10.0,
    )
    assert pct == 0.05
    assert up == 10.5
    assert down == 9.5


def test_post_2026_main_st_is_10pct():
    assert date(2026, 7, 6) == MAIN_BOARD_ST_LIMIT_CHANGE_DATE
    pct = price_limit_pct("600000.SH", date(2026, 7, 6), is_risk_warning=True)
    assert pct == 0.10
    up, down, engine_pct = engine_limit_prices(
        "600000.SH", date(2026, 7, 6), is_risk_warning=True, previous_close=10.0,
    )
    assert engine_pct == 0.10
    assert up == 11.0
    assert down == 9.0


def test_chinext_pre_and_post_reform():
    pre_n = price_limit_pct("300001.SZ", date(2020, 8, 21), is_risk_warning=False)
    pre_st = price_limit_pct("300001.SZ", date(2020, 8, 21), is_risk_warning=True)
    post = price_limit_pct("300001.SZ", date(2020, 8, 24), is_risk_warning=True)
    assert pre_n == 0.10
    assert pre_st == 0.05
    assert post == 0.20


def test_star_and_bj_bands():
    assert price_limit_pct("688001.SH", date(2021, 6, 1), is_risk_warning=True) == 0.20
    assert price_limit_pct("430047.BJ", date(2022, 6, 1), is_risk_warning=False) == 0.30


def test_frozen_anomaly_not_forward_filled():
    assert date(2020, 8, 24) in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
    engine = TradabilityEngine(_universe("600000.SH", known=False))
    decision = engine.can_buy(
        "600000.SH", date(2020, 8, 24),
        TradabilityContext(bar=_bar(previous=10.0, close=10.0), asset_type="stock"),
    )
    assert decision.reason == "unknown_st_status"
    assert decision.allowed is False


def test_zero_and_missing_pre_close_fail_closed():
    missing = canonical_limit_prices(
        actual_up=None, actual_down=None, symbol="600000.SH",
        trade_date=date(2019, 1, 3), st_status="normal", pre_close=None,
    )
    zero = canonical_limit_prices(
        actual_up=None, actual_down=None, symbol="600000.SH",
        trade_date=date(2019, 1, 3), st_status="normal", pre_close=0.0,
    )
    assert missing == (None, None, "unknown")
    assert zero[0] is None and zero[1] is None
    engine = TradabilityEngine(_universe("600000.SH"))
    decision = engine.can_buy(
        "600000.SH", date(2019, 1, 3),
        TradabilityContext(bar=_bar(previous=0.0, close=10.0), asset_type="stock"),
    )
    # previous 0 is invalid; engine fail-closes on unknown previous close.
    assert decision.allowed is False
    assert "previous_close" in decision.reason or "unknown_previous" in decision.reason


def test_sentinel_not_silently_overwritten_by_percentage():
    up, down, source = canonical_limit_prices(
        actual_up=999999.999, actual_down=0.01, symbol="000004.SZ",
        trade_date=date(2026, 6, 23), st_status="normal", pre_close=2.76,
    )
    assert source == "stk_limit"
    assert up == 999999.999
    derived_up, _, pct = engine_limit_prices(
        "000004.SZ", date(2026, 6, 23), is_risk_warning=False, previous_close=2.76,
    )
    assert pct == 0.10
    assert derived_up != up
    assert up >= SENTINEL_UP
    kind, relevant = classify_comparison(
        engine_allowed_buy=False, engine_allowed_sell=True,
        engine_reason="buy_limit_up", engine_up=derived_up, engine_down=2.48,
        canonical_up=up, canonical_down=down, canonical_source="stk_limit",
        canonical_buy_allowed=True, canonical_sell_allowed=True,
    )
    assert kind == "SPECIAL_SENTINEL"
    assert relevant is True


def test_600532_boundary_reproducible():
    engine_up, engine_down, pct = engine_limit_prices(
        "600532.SH", date(2023, 6, 1), is_risk_warning=True, previous_close=0.63,
    )
    canon_up, canon_down, source = canonical_limit_prices(
        actual_up=0.69, actual_down=0.57, symbol="600532.SH",
        trade_date=date(2023, 6, 1), st_status="*ST", pre_close=0.63,
    )
    assert pct == 0.05
    assert source == "stk_limit"
    assert engine_up == 0.66
    assert engine_down == 0.60
    assert canon_up == 0.69
    assert canon_down == 0.57
    kind, relevant = classify_comparison(
        engine_allowed_buy=False, engine_allowed_sell=True,
        engine_reason="buy_limit_up", engine_up=engine_up, engine_down=engine_down,
        canonical_up=canon_up, canonical_down=canon_down, canonical_source=source,
        canonical_buy_allowed=True, canonical_sell_allowed=True,
    )
    assert kind == "TRADABILITY_DIFFERENCE"
    assert relevant is True


def test_stk_limit_vs_derived_disagreement_is_price_or_tradability():
    kind, relevant = classify_comparison(
        engine_allowed_buy=True, engine_allowed_sell=True,
        engine_reason="tradable", engine_up=10.5, engine_down=9.5,
        canonical_up=11.0, canonical_down=9.0, canonical_source="stk_limit",
        canonical_buy_allowed=True, canonical_sell_allowed=True,
    )
    assert kind == "PRICE_DIFFERENCE"
    assert relevant is False


def test_canonical_missing_fail_closed():
    kind, relevant = classify_comparison(
        engine_allowed_buy=True, engine_allowed_sell=True,
        engine_reason="tradable", engine_up=11.0, engine_down=9.0,
        canonical_up=None, canonical_down=None, canonical_source="unknown",
        canonical_buy_allowed=False, canonical_sell_allowed=False,
    )
    assert kind == "CANONICAL_MISSING"
    assert relevant is True


def test_gate_unchanged_by_execution_audit():
    source = Path(gate_mod.__file__).read_text(encoding="utf-8")
    assert "execution_canonical" not in source
    assert "RESEARCH_START_DATE" not in source
    assert UNKNOWN_ST_STATUS in BLOCKING_REASONS


def test_strategy_unchanged_by_execution_audit():
    from app.backtest import strategy as backtest_strategy
    from app.strategy import engine as strategy_engine

    for module in (backtest_strategy, strategy_engine):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "execution_canonical" not in source
        assert "RESEARCH_START_DATE" not in source


def test_research_boundary_and_pit_untouched():
    assert date(2017, 1, 1) == RESEARCH_START_DATE
    assert date(2026, 8, 18) == FROZEN_STAGE_B_END
    assert EXECUTION_AUDIT_NAME != PIT_AUDIT_NAME
    root = Path(__file__).resolve().parents[3] / "data" / "research" / "tushare" / "audit"
    pit = root / "pit_validation_2017_boundary.json"
    if pit.exists():
        payload = json.loads(pit.read_text(encoding="utf-8"))
        assert payload.get("verdict") == "PASS"
        assert payload.get("tested") == 261
    audit = root / f"{EXECUTION_AUDIT_NAME}.json"
    if audit.exists():
        payload = json.loads(audit.read_text(encoding="utf-8"))
        assert payload["stage_c_entered"] is False
        assert payload["already_polluted_historical_fills"] is False
        assert payload["recommended_architecture"]["do_not_implement_this_round"] is True
        forensic_154 = payload["frozen_empty_anomaly_execution"]["forensic_154"]
        assert forensic_154["count"] == 154
        assert forensic_154["engine_reasons"] == {"unknown_st_status": 154}
        boundary = payload["boundary_600532_execution"]
        assert len(boundary) == 1
        assert boundary[0]["class"] == "PRICE_DIFFERENCE"
        assert len(payload["sentinel_execution"]) == 5

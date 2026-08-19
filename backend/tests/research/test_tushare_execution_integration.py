"""Architecture A: execution consumes canonical limits. Eligibility stays separate."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from app.backtest.engine import MatcherConfig
from app.price_limits import limit_depends_on_risk_warning
from app.research import gate as gate_mod
from app.research.gate import (
    BLOCKING_REASONS,
    UNKNOWN_ST_STATUS,
    DataReadinessGate,
    SymbolDaySnapshot,
)
from app.research.tradability import MarketBar, TradabilityContext, TradabilityEngine
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.execution_canonical import (
    AFTER_AUDIT_NAME,
    EXECUTION_AUDIT_NAME,
)
from app.research.tushare.limit_forensics import FORENSIC_AUDIT_NAME
from app.research.tushare.limits import canonical_limit_prices
from app.research.tushare.mapping import RESEARCH_START_DATE
from app.research.tushare.pit_validation import FROZEN_STAGE_B_END, PIT_AUDIT_NAME
from app.research.universe import HistoricalUniverse, InstrumentLifetime, RiskWarningInterval

AUDIT_ROOT = Path(__file__).resolve().parents[3] / "data" / "research" / "tushare" / "audit"


def _universe(symbol: str, *, kind: str = "normal", known: bool = True) -> HistoricalUniverse:
    if not known:
        intervals: tuple[RiskWarningInterval, ...] = (
            RiskWarningInterval("unknown", date(2010, 1, 1), None),
        )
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


def _bar(*, close: float, previous: float | None, volume: float = 1000.0) -> MarketBar:
    return MarketBar(
        open=close, high=close, low=close, close=close, volume=volume,
        previous_close=previous, raw_open=close, raw_high=close, raw_low=close, raw_close=close,
    )


def _ctx(
    bar: MarketBar,
    *,
    limit_up: float | None = None,
    limit_down: float | None = None,
    eligible: bool | None = None,
    fill: float | None = None,
) -> TradabilityContext:
    return TradabilityContext(
        bar=bar,
        asset_type="stock",
        fill_price=fill,
        limit_up=limit_up,
        limit_down=limit_down,
        limit_source="stk_limit" if limit_up is not None and limit_down is not None else "unknown",
        eligible=eligible,
    )


def test_valid_stk_limit_beats_derived_limit():
    engine = TradabilityEngine(_universe("600000.SH", kind="ST"))
    # Derived ST 5% from 10.00 is 10.50; canonical is 11.00 / 9.00.
    bar = _bar(close=10.50, previous=10.0)
    derived = engine.can_buy("600000.SH", date(2019, 1, 3), _ctx(bar))
    assert derived.allowed is False
    assert derived.reason == "buy_limit_up"
    assert derived.limit_source == "rule_fallback"
    canonical = engine.can_buy(
        "600000.SH", date(2019, 1, 3),
        _ctx(bar, limit_up=11.0, limit_down=9.0),
    )
    assert canonical.allowed is True
    assert canonical.limit_source == "stk_limit"
    assert canonical.limit_up == 11.0
    assert canonical.limit_down == 9.0


def test_unknown_st_plus_valid_stk_limit_still_fail_closed():
    engine = TradabilityEngine(_universe("600000.SH", known=False))
    decision = engine.can_buy(
        "600000.SH", date(2019, 1, 3),
        _ctx(_bar(close=10.1, previous=10.0), limit_up=11.0, limit_down=9.0),
    )
    assert decision.allowed is False
    assert decision.reason == "unknown_st_status"
    assert decision.limit_source == "unused"


def test_gate_ineligible_plus_valid_stk_limit_still_fail_closed():
    gate = DataReadinessGate()
    snapshot = SymbolDaySnapshot(
        symbol="600000.SH",
        trade_date=date(2019, 1, 3),
        raw_open=10.0, raw_high=10.2, raw_low=9.8, raw_close=10.1,
        volume=1000.0,
        list_date=date(2010, 1, 1),
        list_date_source="authoritative",
        delist_date_source="authoritative",
        st_status="unknown",
        st_known=False,
        adjustment="pit",
    )
    verdict = gate.evaluate(snapshot)
    assert verdict.eligibility == "ineligible"
    assert UNKNOWN_ST_STATUS in verdict.reasons
    engine = TradabilityEngine(_universe("600000.SH"))
    decision = engine.can_buy(
        "600000.SH", date(2019, 1, 3),
        _ctx(
            _bar(close=10.1, previous=10.0),
            limit_up=11.0, limit_down=9.0,
            eligible=False,
        ),
    )
    assert decision.allowed is False
    assert decision.reason == "ineligible"


def test_valid_stk_limit_does_not_require_previous_matrix_close():
    engine = TradabilityEngine(_universe("600000.SH"))
    decision = engine.can_buy(
        "600000.SH", date(2019, 1, 3),
        _ctx(_bar(close=10.1, previous=None), limit_up=11.0, limit_down=9.0),
    )
    assert decision.allowed is True
    assert decision.limit_source == "stk_limit"
    assert decision.reason == "tradable"


def test_fallback_requires_valid_pre_close():
    engine = TradabilityEngine(_universe("600000.SH"))
    decision = engine.can_buy(
        "600000.SH", date(2019, 1, 3),
        _ctx(_bar(close=10.1, previous=None)),
    )
    assert decision.allowed is False
    assert "previous_close" in decision.reason
    assert decision.limit_source == "unknown"


def test_fallback_requires_st_when_regime_depends():
    assert limit_depends_on_risk_warning("600000.SH", date(2019, 1, 3)) is True
    engine = TradabilityEngine(_universe("600000.SH", known=False))
    decision = engine.can_buy(
        "600000.SH", date(2019, 1, 3),
        _ctx(_bar(close=10.1, previous=10.0)),
    )
    assert decision.allowed is False
    assert decision.reason == "unknown_st_status"
    up, down, source = canonical_limit_prices(
        actual_up=None, actual_down=None, symbol="600000.SH",
        trade_date=date(2019, 1, 3), st_status="unknown", pre_close=10.0,
    )
    assert source == "unknown"
    assert up is None and down is None


def test_sentinel_preserved():
    engine = TradabilityEngine(_universe("000004.SZ"))
    decision = engine.can_buy(
        "000004.SZ", date(2026, 6, 23),
        _ctx(_bar(close=2.76, previous=None), limit_up=999999.999, limit_down=0.01),
    )
    assert decision.limit_source == "stk_limit"
    assert decision.limit_up == 999999.999
    assert decision.limit_down == 0.01
    assert decision.allowed is True


def test_600532_uses_canonical_prices_and_buy_at_limit_still_rejected():
    engine = TradabilityEngine(_universe("600532.SH", kind="*ST"))
    bar = _bar(close=0.69, previous=0.63)
    decision = engine.can_buy(
        "600532.SH", date(2023, 6, 1),
        _ctx(bar, limit_up=0.69, limit_down=0.57, fill=0.69),
    )
    assert decision.limit_source == "stk_limit"
    assert decision.limit_up == 0.69
    assert decision.limit_down == 0.57
    assert decision.allowed is False
    assert decision.reason == "buy_limit_up"


def test_all_154_frozen_forensic_cases_remain_fail_closed():
    path = AUDIT_ROOT / f"{FORENSIC_AUDIT_NAME}.json"
    if not path.exists():
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = [
        row for row in (payload.get("st_status_conflict_index") or [])
        if row.get("on_frozen_empty_anomaly_day")
    ]
    assert len(rows) == 154
    for row in rows:
        symbol = str(row["ts_code"])
        day = date.fromisoformat(str(row["trade_date"]))
        assert day in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
        engine = TradabilityEngine(_universe(symbol, known=False))
        close = float(row["pre_close"] or 10.0)
        decision = engine.can_buy(
            symbol, day,
            _ctx(
                _bar(close=close, previous=close),
                limit_up=row.get("actual_up_limit"),
                limit_down=row.get("actual_down_limit"),
            ),
        )
        assert decision.allowed is False, (symbol, day, decision.reason)
        assert decision.reason == "unknown_st_status", (symbol, day, decision.reason)


def test_original_59_replay_matches_canonical():
    before_path = AUDIT_ROOT / f"{EXECUTION_AUDIT_NAME}.json"
    after_path = AUDIT_ROOT / f"{AFTER_AUDIT_NAME}.json"
    if not before_path.exists():
        return
    before = json.loads(before_path.read_text(encoding="utf-8"))
    old_rows = before.get("tradability_difference_rows") or []
    assert len(old_rows) == 59
    if not after_path.exists():
        return
    after = json.loads(after_path.read_text(encoding="utf-8"))
    replay = after["original_59_replay"]
    assert replay["count"] == 59
    assert replay["unmatched"] == 0
    assert replay["matches_canonical"] == 59
    assert replay["still_divergent"] == 0
    for row in replay["rows"]:
        assert row["matches_canonical"] is True, row


def test_legacy_no_canonical_path_still_works():
    engine = TradabilityEngine(_universe("600000.SH"))
    decision = engine.can_buy(
        "600000.SH", date(2019, 1, 3),
        _ctx(_bar(close=10.1, previous=10.0)),
    )
    assert decision.allowed is True
    assert decision.limit_source == "rule_fallback"
    assert decision.limit_up == 11.0
    assert decision.limit_down == 9.0
    production = TradabilityEngine()
    no_universe = production.can_buy(
        "600000.SH", date(2019, 1, 3),
        _ctx(_bar(close=10.1, previous=10.0)),
    )
    assert no_universe.allowed is True
    assert no_universe.limit_source == "rule_fallback"
    config = MatcherConfig()
    assert config.limit_lookup is None
    assert config.eligible_lookup is None


def test_source_attribution_no_silent_fallback():
    engine = TradabilityEngine(_universe("600000.SH"))
    stk = engine.can_buy(
        "600000.SH", date(2019, 1, 3),
        _ctx(_bar(close=10.1, previous=None), limit_up=11.0, limit_down=9.0),
    )
    assert stk.limit_source == "stk_limit"
    derived = engine.can_buy(
        "600000.SH", date(2019, 1, 3),
        _ctx(_bar(close=10.1, previous=10.0)),
    )
    assert derived.limit_source == "rule_fallback"
    unknown = engine.can_buy(
        "600000.SH", date(2019, 1, 3),
        _ctx(_bar(close=10.1, previous=None)),
    )
    assert unknown.allowed is False
    assert unknown.limit_source == "unknown"
    assert unknown.reason != "tradable"


def test_gate_strategy_boundary_pit_unchanged():
    gate_src = Path(gate_mod.__file__).read_text(encoding="utf-8")
    assert "execution_canonical" not in gate_src
    assert "canonical_limit_prices" not in gate_src
    assert UNKNOWN_ST_STATUS in BLOCKING_REASONS
    from app.backtest import strategy as backtest_strategy
    from app.strategy import engine as strategy_engine

    for module in (backtest_strategy, strategy_engine):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "canonical_limit_prices" not in source
        assert "RESEARCH_START_DATE" not in source
    assert date(2017, 1, 1) == RESEARCH_START_DATE
    assert date(2026, 8, 18) == FROZEN_STAGE_B_END
    pit = AUDIT_ROOT / f"{PIT_AUDIT_NAME}.json"
    before = AUDIT_ROOT / f"{EXECUTION_AUDIT_NAME}.json"
    stage_b = AUDIT_ROOT / "stage_B_2017_boundary.json"
    after = AUDIT_ROOT / f"{AFTER_AUDIT_NAME}.json"
    if pit.exists():
        payload = json.loads(pit.read_text(encoding="utf-8"))
        assert payload.get("verdict") == "PASS"
        assert payload.get("tested") == 261
    if before.exists():
        payload = json.loads(before.read_text(encoding="utf-8"))
        assert payload["kind"] == "execution_canonical_audit"
        assert payload["recommended_architecture"]["do_not_implement_this_round"] is True
    if stage_b.exists():
        assert stage_b.stat().st_size > 0
    if after.exists():
        payload = json.loads(after.read_text(encoding="utf-8"))
        assert payload["kind"] == "execution_canonical_after_integration"
        assert payload["architecture"] == "A"
        assert payload["stage_c_entered"] is False
        assert payload["before_audit_preserved"] is True
        forensic_154 = payload["frozen_empty_anomaly_execution"]["forensic_154"]
        assert forensic_154["count"] == 154
        assert forensic_154["engine_reasons"] == {"unknown_st_status": 154}
        assert forensic_154["engine_buy_allowed"] == 0
        boundary = payload["boundary_600532_execution"]
        assert len(boundary) == 1
        assert boundary[0]["engine_up"] == 0.69
        assert boundary[0]["engine_down"] == 0.57
        assert boundary[0]["engine_buy_reason"] == "buy_limit_up"
        assert payload["valid_stk_limit_requires_previous_raw_close"] is False
        assert payload["price_differences"] == 0
        assert payload["original_59_replay"]["matches_canonical"] == 59
        for row in payload["tradability_difference_rows"]:
            assert row.get("stk_limit_incomplete_pair") or row["engine_buy_reason"] != "tradable"

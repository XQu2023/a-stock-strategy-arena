"""Sentinel canonical execution remediation tests. Does not change Gate or strategy."""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

from app.price_limits import limit_depends_on_risk_warning
from app.research.gate import BLOCKING_REASONS, UNKNOWN_ST_STATUS
from app.research.tradability import (
    MarketBar,
    TradabilityContext,
    TradabilityEngine,
)
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.execution_canonical import FOCUS_SENTINEL_KEYS
from app.research.tushare.full_tradability import full_tradability_side
from app.research.tushare.limits import (
    canonical_limit_prices,
    interpret_limit_pair,
    parse_limit_price,
    recognize_sentinel_kind,
)
from app.research.tushare.mapping import RESEARCH_START_DATE
from app.research.tushare.pit_validation import PIT_AUDIT_NAME
from app.research.tushare.sentinel_remediation import (
    EXECUTION_AFTER_SENTINEL_NAME,
    REMEDIATION_AUDIT_NAME,
    architecture_a_sentinel_path,
)
from app.research.tushare.stage_c import SAMPLE_C_AUDIT_NAME
from app.research.tushare.stage_c_full import FROZEN_SAMPLE_SHA256
from app.research.universe import HistoricalUniverse, InstrumentLifetime

AUDIT_ROOT = Path(__file__).resolve().parents[3] / "data" / "research" / "tushare" / "audit"
PIT_AFTER = "pit_validation_C_2017_boundary_after_cache_fill"


def _bar(*, close=10.0, volume=1000.0, open_=None, high=None, low=None, previous=None) -> MarketBar:
    open_ = close if open_ is None else open_
    high = close if high is None else high
    low = close if low is None else low
    return MarketBar(
        open=open_, high=high, low=low, close=close, volume=volume,
        previous_close=previous, raw_open=open_, raw_high=high, raw_low=low, raw_close=close,
    )


def _universe(symbol: str, *, listed: date = date(2010, 1, 1)) -> HistoricalUniverse:
    return HistoricalUniverse.from_lifetimes([
        InstrumentLifetime(
            symbol=symbol, asset_type="stock", list_date=listed,
            list_date_known=True, delist_date_known=True,
            risk_warnings_known=True, list_date_source="authoritative",
            delist_date_source="authoritative",
        ),
    ])


def _payload() -> dict:
    path = AUDIT_ROOT / f"{REMEDIATION_AUDIT_NAME}.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def test_recognized_99999_999_x_0_01_sentinel_pair():
    pair = interpret_limit_pair(99999.999, 0.01)
    assert pair.is_sentinel is True
    assert pair.kind == "TUSHARE_99999_999_X_0_01"
    assert pair.source == "stk_limit"


def test_recognized_99999_99_zero_sentinel_pair():
    pair = interpret_limit_pair(99999.99, 0.0)
    assert pair.is_sentinel is True
    assert pair.source == "stk_limit"
    assert pair.kind == "TUSHARE_99999_99_X_0"
    assert pair.buy_upper_absent is True
    assert pair.sell_lower_absent is True
    assert pair.raw_down == 0.0
    up, down, source = canonical_limit_prices(
        actual_up=99999.99, actual_down=0.0, symbol="920008.BJ",
        trade_date=date(2024, 8, 29), st_status="normal", pre_close=None,
    )
    assert source == "stk_limit"
    assert up == 99999.99
    assert down == 0.0


def test_recognized_100000_0_01_sentinel_pair():
    pair = interpret_limit_pair(100000.0, 0.01)
    assert pair.is_sentinel is True
    assert pair.kind == "TUSHARE_100000_X_0_01"
    up, down, source = canonical_limit_prices(
        actual_up=100000.0, actual_down=0.01, symbol="600532.SH",
        trade_date=date(2023, 5, 30), st_status="normal", pre_close=3.34,
    )
    assert source == "stk_limit"
    assert up == 100000.0
    assert down == 0.01


def test_ordinary_zero_not_treated_as_sentinel():
    assert parse_limit_price(0.0) is None
    pair = interpret_limit_pair(10.0, 0.0)
    assert pair.is_sentinel is False
    assert recognize_sentinel_kind(10.0, 0.0) is None
    up, down, source = canonical_limit_prices(
        actual_up=10.0, actual_down=0.0, symbol="600000.SH",
        trade_date=date(2019, 1, 3), st_status="normal", pre_close=None,
    )
    assert source == "unknown"
    assert up is None and down is None


def test_partial_invalid_pair_not_sentinel():
    assert recognize_sentinel_kind(99999.99, 5.0) is None
    assert recognize_sentinel_kind(0.0, 0.0) is None
    assert interpret_limit_pair(None, None).semantic == "unknown"
    missing = canonical_limit_prices(
        actual_up=None, actual_down=9.0, symbol="600000.SH",
        trade_date=date(2019, 1, 3), st_status="normal", pre_close=None,
    )
    assert missing[2] == "unknown"


def test_sentinel_source_stk_limit_no_previous_close():
    engine = TradabilityEngine(_universe("920008.BJ", listed=date(2024, 8, 29)))
    decision = engine.can_buy(
        "920008.BJ", date(2024, 8, 29),
        TradabilityContext(
            bar=_bar(close=20.1, previous=None), asset_type="stock", fill_price=20.1,
            limit_up=99999.99, limit_down=0.0, eligible=True,
        ),
    )
    assert decision.limit_source == "stk_limit"
    assert decision.allowed is True
    assert decision.reason != "buy_unknown_previous_close"


def test_sentinel_cannot_bypass_lifecycle():
    engine = TradabilityEngine(_universe("920008.BJ", listed=date(2024, 8, 29)))
    decision = engine.can_buy(
        "920008.BJ", date(2024, 8, 28),
        TradabilityContext(
            bar=_bar(close=20.1), asset_type="stock", fill_price=20.1,
            limit_up=99999.99, limit_down=0.0, eligible=True,
        ),
    )
    assert decision.allowed is False
    assert decision.reason == "not_listed"


def test_sentinel_cannot_bypass_gate():
    engine = TradabilityEngine(_universe("920008.BJ", listed=date(2024, 8, 29)))
    decision = engine.can_buy(
        "920008.BJ", date(2024, 8, 29),
        TradabilityContext(
            bar=_bar(close=20.1), asset_type="stock", fill_price=20.1,
            limit_up=99999.99, limit_down=0.0, eligible=False,
        ),
    )
    assert decision.allowed is False
    assert decision.reason == "ineligible"


def test_sentinel_cannot_bypass_unknown_st():
    day = date(2020, 8, 24)
    assert day in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
    assert limit_depends_on_risk_warning("600000.SH", day)
    engine = TradabilityEngine(HistoricalUniverse.from_lifetimes([
        InstrumentLifetime(
            symbol="600000.SH", asset_type="stock", list_date=date(2010, 1, 1),
            list_date_known=True, delist_date_known=True, risk_warnings_known=False,
            list_date_source="authoritative", delist_date_source="authoritative",
        ),
    ]))
    decision = engine.can_buy(
        "600000.SH", day,
        TradabilityContext(
            bar=_bar(close=10.0), asset_type="stock", fill_price=10.0,
            limit_up=99999.99, limit_down=0.0, eligible=True,
        ),
    )
    assert decision.allowed is False
    assert decision.reason == "unknown_st_status"


def test_sentinel_cannot_bypass_halt():
    engine = TradabilityEngine(_universe("920008.BJ", listed=date(2024, 8, 29)))
    decision = engine.can_buy(
        "920008.BJ", date(2024, 8, 29),
        TradabilityContext(
            bar=_bar(close=0.0, open_=0.0, high=0.0, low=0.0, volume=0.0),
            asset_type="stock", fill_price=20.1,
            limit_up=99999.99, limit_down=0.0, eligible=True,
        ),
    )
    assert decision.allowed is False
    assert decision.reason in {"buy_suspended", "buy_no_volume", "buy_no_bar"}


def test_architecture_a_sentinel_path_complete():
    proof = architecture_a_sentinel_path()
    assert proof["complete"] is True
    assert proof["verdict"] == "ARCHITECTURE_A_SENTINEL_PATH_COMPLETE"
    assert proof["parse_limit_price_still_rejects_ordinary_zero"] is True


def test_22_bj_ipo_and_920680_replay_when_artifact_exists():
    payload = _payload()
    if not payload:
        return
    assert payload["bj_ipo"]["total"] == 22
    assert payload["bj_ipo"]["new_source_stk_limit"] == 22
    assert payload["bj_ipo"]["previous_close_still_required"] == 0
    assert payload["bj_ipo"]["remaining_divergence"] == 0
    for item in payload["bj_ipo"]["rows"]:
        assert item["detected_kind"] == "TUSHARE_99999_99_X_0"
        assert item["new_canonical_source"] == "stk_limit"
        assert item["new_engine_buy_reason"] != "buy_unknown_previous_close"
    case = payload["case_920680"]
    assert case["new_canonical_source"] == "stk_limit"
    assert case["new_engine_buy_reason"] != "buy_unknown_previous_close"
    assert case["still_data_ambiguous"] is True


def test_five_delisting_sentinels_preserved_when_artifact_exists():
    payload = _payload()
    if not payload:
        return
    body = payload["delisting_sentinel"]
    assert body["total"] == 5
    assert body["source_stk_limit"] == 5
    assert body["not_compressed_to_pct"] is True
    assert len(FOCUS_SENTINEL_KEYS) == 5
    for item in body["rows"]:
        assert item["new_canonical_source"] == "stk_limit"
        assert item["detected_kind"] in {
            "TUSHARE_999999_999_X_0_01", "TUSHARE_100000_X_0_01",
        }


def test_94_float_divergences_remain_when_artifact_exists():
    payload = _payload()
    if not payload:
        return
    assert payload["float_remaining"] == 94
    assert payload["full_tradability_before"] == 117
    after = AUDIT_ROOT / f"{EXECUTION_AFTER_SENTINEL_NAME}.json"
    if after.exists():
        body = json.loads(after.read_text(encoding="utf-8"))
        assert body["full_tradability_differences"] == payload["full_tradability_after"]
        assert body["full_tradability_differences"] == 94


def test_strategy_boundary_pit_sample_unchanged():
    from app.backtest import strategy as backtest_strategy
    from app.strategy import engine as strategy_engine
    for module in (backtest_strategy, strategy_engine):
        text = Path(module.__file__).read_text(encoding="utf-8")
        assert "interpret_limit_pair" not in text
        assert "lookup_stk_limit_pair" not in text
    assert date(2017, 1, 1) == RESEARCH_START_DATE
    assert UNKNOWN_ST_STATUS in BLOCKING_REASONS
    sample = AUDIT_ROOT / f"{SAMPLE_C_AUDIT_NAME}.json"
    if sample.exists():
        assert hashlib.sha256(sample.read_bytes()).hexdigest() == FROZEN_SAMPLE_SHA256
    pit = AUDIT_ROOT / f"{PIT_AUDIT_NAME}.json"
    if pit.exists():
        assert json.loads(pit.read_text(encoding="utf-8")).get("verdict") == "PASS"
    pit_c = AUDIT_ROOT / f"{PIT_AFTER}.json"
    if pit_c.exists():
        body = json.loads(pit_c.read_text(encoding="utf-8"))
        assert body.get("verdict") == "PASS"
        assert body.get("tested") == 1384


def test_reference_uses_sentinel_not_percent_fallback():
    ref = full_tradability_side(
        symbol="920008.BJ", trade_date=date(2024, 8, 29), side="buy",
        bar=_bar(close=20.1, previous=None), fill=20.1,
        list_date=date(2024, 8, 29), delist_date=None, eligible=True, st_status="normal",
        actual_up=99999.99, actual_down=0.0, pre_close=10.0,
    )
    assert ref.limit_source == "stk_limit"
    assert ref.allowed is True
    assert ref.up_limit == 99999.99
    assert ref.down_limit == 0.0

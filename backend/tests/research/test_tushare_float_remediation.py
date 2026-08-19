"""Integer-fen quoted-price comparison tests. Does not change Gate or strategy."""
from __future__ import annotations

import hashlib
import inspect
import json
from datetime import date
from pathlib import Path

import numpy as np

from app.price_limits import limit_depends_on_risk_warning
from app.research.gate import BLOCKING_REASONS, UNKNOWN_ST_STATUS
from app.research.tradability import (
    MarketBar,
    TradabilityContext,
    TradabilityEngine,
    at_quoted_limit,
    quoted_prices_equal,
    yuan_to_fen,
)
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.execution_canonical import FOCUS_SENTINEL_KEYS, canonical_side_allowed
from app.research.tushare.float_remediation import (
    EXECUTION_AFTER_FLOAT_NAME,
    FLOAT_REMEDIATION_AUDIT_NAME,
    replay_float_keys,
    representation_trace,
)
from app.research.tushare.limits import interpret_limit_pair, parse_limit_price
from app.research.tushare.mapping import RESEARCH_START_DATE
from app.research.tushare.pit_validation import PIT_AUDIT_NAME
from app.research.tushare.sentinel_remediation import REMEDIATION_AUDIT_NAME
from app.research.tushare.stage_c import SAMPLE_C_AUDIT_NAME
from app.research.tushare.stage_c_full import FROZEN_SAMPLE_SHA256
from app.research.universe import HistoricalUniverse, InstrumentLifetime

AUDIT_ROOT = Path(__file__).resolve().parents[3] / "data" / "research" / "tushare" / "audit"
PIT_AFTER = "pit_validation_C_2017_boundary_after_cache_fill"
FORENSIC_NAME = "divergence_forensics_C_2017_boundary"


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
            list_date_known=True, delist_date_known=True, risk_warnings_known=True,
            list_date_source="authoritative", delist_date_source="authoritative",
        ),
    ])


def _payload() -> dict:
    path = AUDIT_ROOT / f"{FLOAT_REMEDIATION_AUDIT_NAME}.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def test_float32_94_089996_same_fen_as_quoted_94_09():
    fill = float(np.float32(94.09))
    assert fill == 94.08999633789062
    assert yuan_to_fen(fill) == 9409
    assert yuan_to_fen(94.09) == 9409
    assert quoted_prices_equal(fill, 94.09) is True
    assert int(fill * 100) == 9408


def test_exact_ordinary_price_equality():
    assert yuan_to_fen(10.01) == 1001
    assert quoted_prices_equal(10.01, 10.01) is True
    assert quoted_prices_equal(10.01, 10.02) is False


def test_one_fen_below_and_above_limit():
    assert at_quoted_limit(94.08, 94.09, up=True) is False
    assert at_quoted_limit(94.09, 94.09, up=True) is True
    assert at_quoted_limit(94.10, 94.09, up=True) is True
    assert at_quoted_limit(86.48, 86.47, up=False) is False
    assert at_quoted_limit(86.47, 86.47, up=False) is True
    assert at_quoted_limit(86.46, 86.47, up=False) is True


def test_binary_float_buy_and_sell_limit_comparison():
    fill_up = float(np.float32(94.09))
    fill_down = float(np.float32(86.47))
    engine = TradabilityEngine(_universe("603444.SH"))
    buy = engine.can_buy(
        "603444.SH", date(2017, 1, 6),
        TradabilityContext(
            bar=_bar(close=fill_up, open_=fill_up, high=fill_up, low=fill_up),
            asset_type="stock", fill_price=fill_up, limit_up=94.09, limit_down=76.99, eligible=True,
        ),
    )
    assert buy.allowed is False
    assert buy.reason == "buy_limit_up"
    sell = engine.can_sell(
        "603444.SH", date(2017, 1, 6),
        TradabilityContext(
            bar=_bar(close=fill_down, open_=fill_down, high=fill_down, low=fill_down),
            asset_type="stock", fill_price=fill_down, limit_up=105.69, limit_down=86.47, eligible=True,
        ),
    )
    assert sell.allowed is False
    assert sell.reason == "sell_limit_down"


def test_one_price_board_uses_fen():
    fill = float(np.float32(94.09))
    allowed, reason = canonical_side_allowed(
        bar=_bar(close=fill, open_=fill, high=fill, low=fill),
        fill=fill, limit_price=94.09, side="buy", unbounded=False,
    )
    assert allowed is False
    assert reason == "buy_limit_up"


def test_ordinary_zero_still_invalid():
    assert parse_limit_price(0.0) is None
    assert yuan_to_fen(0.0) is None
    assert yuan_to_fen(-1.0) is None
    pair = interpret_limit_pair(10.0, 0.0)
    assert pair.is_sentinel is False


def test_sentinel_patterns_not_ordinary_fen_limits():
    for up, down, kind in (
        (99999.999, 0.01, "TUSHARE_99999_999_X_0_01"),
        (99999.99, 0.0, "TUSHARE_99999_99_X_0"),
        (100000.0, 0.01, "TUSHARE_100000_X_0_01"),
    ):
        pair = interpret_limit_pair(up, down)
        assert pair.is_sentinel is True
        assert pair.kind == kind
        engine = TradabilityEngine(_universe("920008.BJ", listed=date(2024, 8, 29)))
        decision = engine.can_buy(
            "920008.BJ", date(2024, 8, 29),
            TradabilityContext(
                bar=_bar(close=20.1, previous=None), asset_type="stock", fill_price=20.1,
                limit_up=up, limit_down=down, eligible=True,
            ),
        )
        assert decision.allowed is True
        assert decision.limit_source == "stk_limit"
        assert decision.reason != "buy_unknown_previous_close"


def test_unknown_st_halt_not_listed_unchanged():
    day = date(2020, 8, 24)
    assert day in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
    assert limit_depends_on_risk_warning("600000.SH", day)
    unknown = TradabilityEngine(HistoricalUniverse.from_lifetimes([
        InstrumentLifetime(
            symbol="600000.SH", asset_type="stock", list_date=date(2010, 1, 1),
            list_date_known=True, delist_date_known=True, risk_warnings_known=False,
            list_date_source="authoritative", delist_date_source="authoritative",
        ),
    ]))
    st = unknown.can_buy(
        "600000.SH", day,
        TradabilityContext(
            bar=_bar(close=10.0), asset_type="stock", fill_price=10.0,
            limit_up=11.0, limit_down=9.0, eligible=True,
        ),
    )
    assert st.allowed is False
    assert st.reason == "unknown_st_status"
    engine = TradabilityEngine(_universe("600000.SH"))
    halt = engine.can_buy(
        "600000.SH", date(2019, 1, 3),
        TradabilityContext(
            bar=_bar(close=0.0, open_=0.0, high=0.0, low=0.0, volume=0.0),
            asset_type="stock", fill_price=10.0, limit_up=11.0, limit_down=9.0, eligible=True,
        ),
    )
    assert halt.allowed is False
    listed = engine.can_buy(
        "600000.SH", date(2009, 1, 3),
        TradabilityContext(
            bar=_bar(close=10.0), asset_type="stock", fill_price=10.0,
            limit_up=11.0, limit_down=9.0, eligible=True,
        ),
    )
    assert listed.reason == "not_listed"


def test_no_epsilon_in_quoted_price_equality():
    src = inspect.getsource(at_quoted_limit) + inspect.getsource(yuan_to_fen) + inspect.getsource(
        quoted_prices_equal,
    )
    assert "1e-5" not in src
    assert "1e-6" not in src
    assert "abs(" not in inspect.getsource(at_quoted_limit)
    trace = representation_trace()
    assert trace["no_epsilon_in_at_quoted_limit"] is True
    assert trace["matrix_fully_integerized"] is False


def test_exact_94_replay_when_forensic_exists():
    path = AUDIT_ROOT / f"{FORENSIC_NAME}.json"
    if not path.exists():
        return
    cases = [
        item for item in json.loads(path.read_text(encoding="utf-8")).get("cases") or []
        if item.get("primary") == "FLOAT_REPRESENTATION_ONLY"
    ]
    assert len(cases) == 94
    replay = replay_float_keys(cases)
    assert replay["replayed"] == 94
    assert replay["resolved"] == 94
    assert replay["remaining"] == 0
    assert replay["eligibility_changed"] == 0
    for item in replay["rows"]:
        assert item["fen_equal_to_blocking_limit"] is True
        assert item["matched"] is True


def test_after_float_artifact_gates_when_present():
    payload = _payload()
    if not payload:
        return
    assert payload["exact_94_replay"]["resolved"] == 94
    assert payload["exact_94_replay"]["remaining"] == 0
    assert payload["full_tradability_after"] == 0
    assert payload["price_differences_after"] == 0
    assert payload["float_remaining"] == 0
    assert payload["epsilon_introduced"] is False
    after = AUDIT_ROOT / f"{EXECUTION_AFTER_FLOAT_NAME}.json"
    if after.exists():
        body = json.loads(after.read_text(encoding="utf-8"))
        assert body["full_tradability_differences"] == 0
        assert body["price_differences"] == 0


def test_sentinel_and_boundary_artifacts_preserved():
    from app.backtest import strategy as backtest_strategy
    from app.strategy import engine as strategy_engine
    for module in (backtest_strategy, strategy_engine):
        text = Path(module.__file__).read_text(encoding="utf-8")
        assert "yuan_to_fen" not in text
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
    sentinel = AUDIT_ROOT / f"{REMEDIATION_AUDIT_NAME}.json"
    if sentinel.exists():
        body = json.loads(sentinel.read_text(encoding="utf-8"))
        assert body["bj_ipo"]["total"] == 22
        assert body["bj_ipo"]["remaining_divergence"] == 0
        assert len(FOCUS_SENTINEL_KEYS) == 5
        assert body["case_920680"]["still_data_ambiguous"] is True
        assert body["delisting_sentinel"]["source_stk_limit"] == 5

"""Full tradability reference regressions. Does not change engine, Gate, or strategy."""
from __future__ import annotations

import hashlib
import inspect
import json
from datetime import date
from pathlib import Path

from app.price_limits import limit_depends_on_risk_warning
from app.research import gate as gate_mod
from app.research.gate import BLOCKING_REASONS, UNKNOWN_ST_STATUS
from app.research.tradability import MarketBar, TradabilityContext, TradabilityEngine
from app.research.tushare.bj_suspend_forensics import FORENSIC_AUDIT_NAME
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.execution_canonical import canonical_side_allowed
from app.research.tushare.full_tradability import full_tradability_side, semantic_bucket
from app.research.tushare.mapping import RESEARCH_START_DATE
from app.research.tushare.pit_validation import PIT_AUDIT_NAME
from app.research.tushare.stage_c import SAMPLE_C_AUDIT_NAME
from app.research.tushare.stage_c_full import FROZEN_SAMPLE_SHA256, STAGE_C_FULL_AUDIT_NAME
from app.research.universe import HistoricalUniverse, InstrumentLifetime

AUDIT_ROOT = Path(__file__).resolve().parents[3] / "data" / "research" / "tushare" / "audit"
ENGINE_PATH = Path(__file__).resolve().parents[2] / "app" / "research" / "tradability.py"
BACKTEST_ENGINE_PATH = Path(__file__).resolve().parents[2] / "app" / "backtest" / "engine.py"


def _bar(*, close=10.0, volume=1000.0, open_=None, high=None, low=None, previous=10.0) -> MarketBar:
    open_ = close if open_ is None else open_
    high = close if high is None else high
    low = close if low is None else low
    return MarketBar(
        open=open_, high=high, low=low, close=close, volume=volume,
        previous_close=previous, raw_open=open_, raw_high=high, raw_low=low, raw_close=close,
    )


def test_price_comparator_is_not_full_tradability():
    src = inspect.getsource(canonical_side_allowed)
    from app.research.tushare import full_tradability as full_mod
    full_src = Path(full_mod.__file__).read_text(encoding="utf-8")
    assert "not_listed" not in src
    assert "not_listed" in full_src
    bar = _bar(volume=0.0)
    allowed, _reason = canonical_side_allowed(
        bar=bar, fill=10.0, limit_price=11.0, side="buy", unbounded=False,
    )
    assert allowed is True
    ref = full_tradability_side(
        symbol="600000.SH", trade_date=date(2019, 1, 3), side="buy", bar=bar, fill=10.0,
        list_date=date(2010, 1, 1), delist_date=None, eligible=True, st_status="normal",
        actual_up=11.0, actual_down=9.0, pre_close=10.0,
    )
    assert ref.allowed is False
    assert ref.reason == "no_volume"


def test_before_listing_bar_price_valid_full_rejects_not_listed():
    bar = _bar(close=20.0)
    price_ok, _ = canonical_side_allowed(
        bar=bar, fill=20.0, limit_price=26.0, side="buy", unbounded=False,
    )
    assert price_ok is True
    ref = full_tradability_side(
        symbol="920110.BJ", trade_date=date(2021, 11, 15), side="buy", bar=bar, fill=20.0,
        list_date=date(2022, 12, 6), delist_date=None, eligible=True, st_status="unknown",
        actual_up=26.0, actual_down=14.0, pre_close=20.0,
    )
    assert ref.allowed is False
    assert ref.reason == "not_listed"


def test_frozen_unknown_st_full_reference_fail_closed():
    day = date(2020, 8, 24)
    assert day in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
    assert limit_depends_on_risk_warning("600000.SH", day)
    ref = full_tradability_side(
        symbol="600000.SH", trade_date=day, side="buy", bar=_bar(), fill=10.0,
        list_date=date(2010, 1, 1), delist_date=None, eligible=True, st_status="unknown",
        actual_up=11.0, actual_down=9.0, pre_close=10.0,
    )
    assert ref.allowed is False
    assert ref.reason == "unknown_st_status"


def test_volume_le_zero_full_reference_rejects():
    ref = full_tradability_side(
        symbol="600000.SH", trade_date=date(2019, 1, 3), side="buy",
        bar=_bar(volume=0.0), fill=10.0,
        list_date=date(2010, 1, 1), delist_date=None, eligible=True, st_status="normal",
        actual_up=11.0, actual_down=9.0, pre_close=10.0,
    )
    assert ref.allowed is False
    assert ref.reason == "no_volume"


def test_missing_volume_fail_closed():
    bar = MarketBar(
        open=10, high=10, low=10, close=10, volume=None,
        previous_close=10, raw_open=10, raw_high=10, raw_low=10, raw_close=10,
    )
    ref = full_tradability_side(
        symbol="600000.SH", trade_date=date(2019, 1, 3), side="buy", bar=bar, fill=10.0,
        list_date=date(2010, 1, 1), delist_date=None, eligible=True, st_status="normal",
        actual_up=11.0, actual_down=9.0, pre_close=10.0,
    )
    assert ref.allowed is False
    assert ref.reason == "unknown_volume"


def test_valid_canonical_stk_limit_used_directly():
    ref = full_tradability_side(
        symbol="600000.SH", trade_date=date(2019, 1, 3), side="buy", bar=_bar(), fill=10.0,
        list_date=date(2010, 1, 1), delist_date=None, eligible=True, st_status="normal",
        actual_up=11.11, actual_down=8.89, pre_close=None,
    )
    assert ref.allowed is True
    assert ref.limit_source == "stk_limit"
    assert ref.up_limit == 11.11


def test_canonical_price_cannot_bypass_lifecycle_gate_or_unknown_st():
    listed = full_tradability_side(
        symbol="920110.BJ", trade_date=date(2021, 11, 15), side="buy", bar=_bar(close=20), fill=20.0,
        list_date=date(2022, 12, 6), delist_date=None, eligible=True, st_status="normal",
        actual_up=26.0, actual_down=14.0, pre_close=20.0,
    )
    assert listed.reason == "not_listed"
    gate = full_tradability_side(
        symbol="600000.SH", trade_date=date(2019, 1, 3), side="buy", bar=_bar(), fill=10.0,
        list_date=date(2010, 1, 1), delist_date=None, eligible=False, st_status="normal",
        actual_up=11.0, actual_down=9.0, pre_close=10.0,
    )
    assert gate.reason == "ineligible"
    unknown = full_tradability_side(
        symbol="600000.SH", trade_date=date(2020, 8, 24), side="buy", bar=_bar(), fill=10.0,
        list_date=date(2010, 1, 1), delist_date=None, eligible=True, st_status="unknown",
        actual_up=11.0, actual_down=9.0, pre_close=10.0,
    )
    assert unknown.reason == "unknown_st_status"


def _forensic_payload() -> dict:
    path = AUDIT_ROOT / f"{FORENSIC_AUDIT_NAME}.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def test_917_bj_prelist_cases_reconstructed():
    payload = _forensic_payload()
    if not payload:
        return
    pre = [item for item in payload["cases"] if item.get("before_listing")]
    assert len(pre) == 917
    for item in pre:
        listed = date.fromisoformat(item["list_date"])
        day = date.fromisoformat(item["trade_date"])
        bar = _bar(
            close=item.get("raw_close") or 10.0,
            volume=item.get("volume") if item.get("volume") is not None else 1000.0,
            open_=item.get("raw_open"), high=item.get("raw_high"), low=item.get("raw_low"),
        )
        ref = full_tradability_side(
            symbol=item["ts_code"], trade_date=day, side="buy", bar=bar,
            fill=item.get("raw_close"), list_date=listed, delist_date=None,
            eligible=True, st_status=str(item.get("st_status") or "unknown"),
            actual_up=item.get("canonical_up"), actual_down=item.get("canonical_down"),
            pre_close=item.get("raw_close"),
        )
        assert ref.allowed is False
        assert ref.reason == "not_listed"


def test_22_bj_ipo_first_session_reconstructed():
    payload = _forensic_payload()
    if not payload:
        return
    ipo = [
        item for item in payload["cases"]
        if item.get("ipo_first_session") and item.get("st_status") == "normal"
    ]
    assert len(ipo) == 22
    for item in ipo:
        assert item["trade_date"] == item["list_date"]
        listed = date.fromisoformat(item["list_date"])
        bar = _bar(
            close=item.get("raw_close") or 10.0,
            volume=item.get("volume") if item.get("volume") is not None else 1000.0,
            open_=item.get("raw_open"), high=item.get("raw_high"), low=item.get("raw_low"),
        )
        ref = full_tradability_side(
            symbol=item["ts_code"], trade_date=listed, side="buy", bar=bar,
            fill=item.get("raw_close"), list_date=listed, delist_date=None,
            eligible=bool(item.get("eligibility")), st_status="normal",
            actual_up=item.get("canonical_up"), actual_down=item.get("canonical_down"),
            pre_close=item.get("raw_close"),
        )
        assert ref.reason != "suspended"
        assert ref.reason != "not_listed"


def test_920680_2025_12_11_reconstructed():
    payload = _forensic_payload()
    if not payload:
        return
    rows = [
        item for item in payload["cases"]
        if item["ts_code"] == "920680.BJ" and item["trade_date"] == "2025-12-11"
    ]
    assert len(rows) == 1
    item = rows[0]
    assert item.get("suspend_d_present") is True
    assert "S" in (item.get("suspend_type") or [])
    bar = _bar(
        close=item.get("raw_close") or 2.75,
        volume=item.get("volume"),
        open_=item.get("raw_open"), high=item.get("raw_high"), low=item.get("raw_low"),
    )
    ref = full_tradability_side(
        symbol="920680.BJ", trade_date=date(2025, 12, 11), side="buy", bar=bar,
        fill=item.get("raw_close"), list_date=date(2021, 11, 15), delist_date=None,
        eligible=True, st_status="normal",
        actual_up=item.get("canonical_up"), actual_down=item.get("canonical_down"),
        pre_close=item.get("raw_close"),
    )
    assert ref.reason != "not_listed"


def test_940_old_false_positives_replayed():
    payload = _forensic_payload()
    if not payload:
        return
    assert payload["reconstructed_total"] == 940
    assert payload["primary_verdict_counts"].get("COMPARATOR_FALSE_POSITIVE") == 940
    for item in payload["cases"]:
        assert item.get("engine_can_buy") is False
        assert item.get("canonical_buy_allowed") or item.get("canonical_sell_allowed")


def test_engine_gate_strategy_boundary_pit_sample_unchanged():
    engine_src = ENGINE_PATH.read_text(encoding="utf-8")
    assert "bar_is_halted" in engine_src
    assert "full_tradability" not in engine_src
    assert "full_tradability" not in BACKTEST_ENGINE_PATH.read_text(encoding="utf-8")
    assert UNKNOWN_ST_STATUS in BLOCKING_REASONS
    assert "stage_c_full" not in Path(gate_mod.__file__).read_text(encoding="utf-8")
    from app.backtest import strategy as backtest_strategy
    from app.strategy import engine as strategy_engine
    for module in (backtest_strategy, strategy_engine):
        assert "full_tradability" not in Path(module.__file__).read_text(encoding="utf-8")
    assert date(2017, 1, 1) == RESEARCH_START_DATE
    pit = AUDIT_ROOT / f"{PIT_AUDIT_NAME}.json"
    if pit.exists():
        payload = json.loads(pit.read_text(encoding="utf-8"))
        assert payload.get("verdict") == "PASS"
        assert payload.get("tested") == 261
    sample = AUDIT_ROOT / f"{SAMPLE_C_AUDIT_NAME}.json"
    if sample.exists():
        assert hashlib.sha256(sample.read_bytes()).hexdigest() == FROZEN_SAMPLE_SHA256
    lifetime = InstrumentLifetime(
        symbol="600000.SH", asset_type="stock", list_date=date(2010, 1, 1),
        risk_warnings_known=False, list_date_known=True, delist_date_known=True,
        list_date_source="authoritative", delist_date_source="authoritative",
    )
    engine = TradabilityEngine(HistoricalUniverse.from_lifetimes([lifetime]))
    decision = engine.can_buy(
        "600000.SH", date(2020, 8, 24),
        TradabilityContext(bar=_bar(), asset_type="stock", limit_up=11.0, limit_down=9.0),
    )
    assert decision.reason == "unknown_st_status"


def test_semantic_bucket_maps_collapsed_engine_reasons():
    assert semantic_bucket("buy_suspended") == "suspended"
    assert semantic_bucket("not_listed") == "not_listed"
    assert semantic_bucket("tradable") == "allowed"


def test_full_artifact_preserves_lifecycle_and_sample():
    full = AUDIT_ROOT / f"{STAGE_C_FULL_AUDIT_NAME}.json"
    if not full.exists():
        return
    payload = json.loads(full.read_text(encoding="utf-8"))
    assert payload["kind"] == STAGE_C_FULL_AUDIT_NAME
    assert payload["sample_sha_unchanged"] is True
    assert payload["lifecycle"]["before_listing_expected"] == 0
    assert payload["lifecycle"]["after_delisting_expected"] == 0
    assert payload["original_940"]["total"] == 940
    assert payload["prelist_917"]["count"] == 917
    assert payload["prelist_917"]["full_reject"] == 917
    assert payload["bj_ipo_first_session_940"]["count"] == 22

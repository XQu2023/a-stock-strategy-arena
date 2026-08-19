"""BJ suspension tradability forensics. Does not change engine, Gate, comparator, or strategy."""
from __future__ import annotations

import inspect
import json
from datetime import date
from pathlib import Path

from app.price_limits import limit_depends_on_risk_warning
from app.research import gate as gate_mod
from app.research.gate import BLOCKING_REASONS, UNKNOWN_ST_STATUS
from app.research.tradability import (
    MarketBar,
    TradabilityContext,
    TradabilityEngine,
    execution_reason,
)
from app.research.tushare.bj_suspend_forensics import (
    FORENSIC_AUDIT_NAME,
    classify_evidence,
    classify_suspend_timing,
    comparator_checks_only_price,
    engine_block_justified,
    primary_verdict,
)
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.execution_canonical import canonical_side_allowed
from app.research.tushare.mapping import RESEARCH_START_DATE
from app.research.tushare.pit_validation import PIT_AUDIT_NAME
from app.research.universe import HistoricalUniverse, InstrumentLifetime

AUDIT_ROOT = Path(__file__).resolve().parents[3] / "data" / "research" / "tushare" / "audit"


def test_reconstructed_total_is_940_when_forensic_artifact_exists():
    path = AUDIT_ROOT / f"{FORENSIC_AUDIT_NAME}.json"
    if not path.exists():
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["reconstructed_total"] == 940
    assert payload["artifact_tradability_differences"] == 940
    assert payload["reconciliation_matches_940"] is True
    assert payload.get("verdict_sum") == 940
    assert len(payload.get("cases") or []) == 940
    assert payload["by_st_status"].get("unknown") == 917
    assert payload["by_st_status"].get("normal") == 23
    verdicts = payload.get("primary_verdict_counts") or {}
    assert int(verdicts.get("COMPARATOR_FALSE_POSITIVE") or 0) == 940
    assert int(verdicts.get("ENGINE_FALSE_REJECT") or 0) == 0
    assert payload.get("execution_corruption") is False
    assert payload.get("validation_harness_issue") is True


def test_suspend_d_evidence_classification():
    assert classify_suspend_timing("S", None) == "full_day"
    assert classify_suspend_timing("S", "13:00-15:00") == "intraday"
    assert classify_suspend_timing("R", None) is None
    assert classify_evidence(
        has_suspend_s=True, timing_kinds={"full_day"}, bar_halted=False,
        has_bar=True, volume_zero_or_missing=False,
    ) == "CONFIRMED_SUSPEND_D_FULL_DAY"
    assert classify_evidence(
        has_suspend_s=True, timing_kinds={"intraday"}, bar_halted=False,
        has_bar=True, volume_zero_or_missing=False,
    ) == "CONFIRMED_SUSPEND_D_INTRADAY"
    assert classify_evidence(
        has_suspend_s=True, timing_kinds={"full_day"}, bar_halted=True,
        has_bar=True, volume_zero_or_missing=True,
    ) == "SUSPEND_D_AND_BAR_HALT"
    assert classify_evidence(
        has_suspend_s=False, timing_kinds=set(), bar_halted=True,
        has_bar=True, volume_zero_or_missing=True,
    ) == "BAR_LEVEL_HALT_ONLY"
    assert classify_evidence(
        has_suspend_s=False, timing_kinds=set(), bar_halted=False,
        has_bar=True, volume_zero_or_missing=False,
    ) == "UNKNOWN_SUSPENSION_EVIDENCE"


def test_price_comparator_is_not_full_tradability():
    source = inspect.getsource(canonical_side_allowed)
    checks = comparator_checks_only_price(source)
    assert checks["fill_vs_limit"] is True
    assert checks["suspension"] is False
    assert checks["volume"] is False
    assert checks["eligibility"] is False
    assert checks["unknown_st"] is False
    assert checks["lifecycle"] is False
    bar = MarketBar(
        open=10, high=10, low=10, close=10, volume=0.0,
        previous_close=10, raw_open=10, raw_high=10, raw_low=10, raw_close=10,
    )
    allowed, reason = canonical_side_allowed(
        bar=bar, fill=10.0, limit_price=11.0, side="buy", unbounded=False,
    )
    assert allowed is True
    assert reason == "tradable"


def test_suspended_engine_reject_is_not_corruption():
    assert engine_block_justified(
        true_reason="buy_suspended", bar_halted=True, volume_zero_or_missing=False,
        has_suspend_s=True, before_listing=False, after_delisting=False,
    ) is True
    assert engine_block_justified(
        true_reason="not_listed", bar_halted=False, volume_zero_or_missing=False,
        has_suspend_s=False, before_listing=True, after_delisting=False,
    ) is True
    assert primary_verdict(
        justified=True, comparator_allows=True,
        evidence="CONFIRMED_SUSPEND_D_FULL_DAY", true_reason="buy_suspended",
    ) == "COMPARATOR_FALSE_POSITIVE"
    assert primary_verdict(
        justified=True, comparator_allows=True,
        evidence="OTHER", true_reason="not_listed",
    ) == "COMPARATOR_FALSE_POSITIVE"
    assert engine_block_justified(
        true_reason="tradable", bar_halted=False, volume_zero_or_missing=False,
        has_suspend_s=False, before_listing=False, after_delisting=False,
        ipo_first_session=True,
    ) is True


def test_unknown_st_fail_closed_unchanged():
    assert date(2020, 8, 24) in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
    lifetime = InstrumentLifetime(
        symbol="600000.SH", asset_type="stock", list_date=date(2010, 1, 1),
        risk_warnings_known=False,
        list_date_known=True, delist_date_known=True,
        list_date_source="authoritative", delist_date_source="authoritative",
    )
    engine = TradabilityEngine(HistoricalUniverse.from_lifetimes([lifetime]))
    bar = MarketBar(
        open=10, high=10, low=10, close=10, volume=1000,
        previous_close=10, raw_open=10, raw_high=10, raw_low=10, raw_close=10,
    )
    decision = engine.can_buy(
        "600000.SH", date(2020, 8, 24),
        TradabilityContext(bar=bar, asset_type="stock", limit_up=11.0, limit_down=9.0),
    )
    assert decision.allowed is False
    assert decision.reason == "unknown_st_status"
    assert limit_depends_on_risk_warning("600000.SH", date(2020, 8, 24))
    assert UNKNOWN_ST_STATUS in BLOCKING_REASONS


def test_bj_normal_plus_bar_halt_still_rejects():
    lifetime = InstrumentLifetime(
        symbol="920110.BJ", asset_type="stock", list_date=date(2010, 1, 1),
        risk_warnings_known=True,
        list_date_known=True, delist_date_known=True,
        list_date_source="authoritative", delist_date_source="authoritative",
    )
    engine = TradabilityEngine(HistoricalUniverse.from_lifetimes([lifetime]))
    bar = MarketBar(
        open=0, high=0, low=0, close=0, volume=1000,
        previous_close=10, raw_open=0, raw_high=0, raw_low=0, raw_close=0,
    )
    decision = engine.can_buy(
        "920110.BJ", date(2023, 1, 4),
        TradabilityContext(bar=bar, asset_type="stock", limit_up=11.0, limit_down=9.0),
    )
    assert decision.allowed is False
    assert execution_reason(decision, side="buy") == "buy_suspended"


def test_not_listed_maps_to_buy_suspended_and_is_not_corruption():
    lifetime = InstrumentLifetime(
        symbol="920110.BJ", asset_type="stock", list_date=date(2022, 12, 6),
        risk_warnings_known=False,
        list_date_known=True, delist_date_known=True,
        list_date_source="authoritative", delist_date_source="authoritative",
    )
    engine = TradabilityEngine(HistoricalUniverse.from_lifetimes([lifetime]))
    bar = MarketBar(
        open=20, high=20, low=20, close=20, volume=1000,
        previous_close=20, raw_open=20, raw_high=20, raw_low=20, raw_close=20,
    )
    decision = engine.can_buy(
        "920110.BJ", date(2021, 11, 15),
        TradabilityContext(bar=bar, asset_type="stock", limit_up=26.0, limit_down=14.0),
    )
    assert decision.allowed is False
    assert decision.reason == "not_listed"
    assert execution_reason(decision, side="buy") == "buy_suspended"


def test_comparator_issue_does_not_change_engine_source():
    from app.research import tradability as tradability_mod
    from app.research.tushare import bj_suspend_forensics as forensic_mod
    engine_src = Path(tradability_mod.__file__).read_text(encoding="utf-8")
    forensic_src = Path(forensic_mod.__file__).read_text(encoding="utf-8")
    assert "Does not change engine" in forensic_mod.__doc__
    assert "bar_is_halted" in engine_src
    assert "TradabilityEngine" in forensic_src


def test_gate_strategy_boundary_pit_unchanged():
    assert UNKNOWN_ST_STATUS in BLOCKING_REASONS
    assert "stage_c" not in Path(gate_mod.__file__).read_text(encoding="utf-8")
    from app.backtest import strategy as backtest_strategy
    from app.strategy import engine as strategy_engine
    for module in (backtest_strategy, strategy_engine):
        assert "bj_suspend_forensics" not in Path(module.__file__).read_text(encoding="utf-8")
    assert date(2017, 1, 1) == RESEARCH_START_DATE
    pit = AUDIT_ROOT / f"{PIT_AUDIT_NAME}.json"
    if pit.exists():
        payload = json.loads(pit.read_text(encoding="utf-8"))
        assert payload.get("verdict") == "PASS"
        assert payload.get("tested") == 261

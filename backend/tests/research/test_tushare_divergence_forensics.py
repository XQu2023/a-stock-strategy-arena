"""Phase 2.2.4 117-divergence forensics. Does not change engine, comparator, Gate, or strategy."""
from __future__ import annotations

import hashlib
import inspect
import json
from datetime import date
from pathlib import Path

import numpy as np

from app.price_limits import limit_depends_on_risk_warning
from app.research import gate as gate_mod
from app.research.gate import BLOCKING_REASONS, UNKNOWN_ST_STATUS
from app.research.tradability import (
    MarketBar,
    TradabilityContext,
    TradabilityEngine,
    _at_limit,
    _is_one_price_limit,
    execution_reason,
)
from app.research.tushare.divergence_forensics import (
    FORENSIC_AUDIT_NAME,
    PRIMARY_CAUSES,
    classify_row,
    freeze_117_rows,
    path_trace,
)
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.execution_canonical import canonical_side_allowed
from app.research.tushare.full_tradability import full_tradability_side
from app.research.tushare.limits import parse_limit_price
from app.research.tushare.mapping import RESEARCH_START_DATE
from app.research.tushare.pit_validation import PIT_AUDIT_NAME
from app.research.tushare.stage_c import SAMPLE_C_AUDIT_NAME
from app.research.tushare.stage_c_full import (
    EXECUTION_FULL_AUDIT_NAME,
    FROZEN_SAMPLE_SHA256,
)

AUDIT_ROOT = Path(__file__).resolve().parents[3] / "data" / "research" / "tushare" / "audit"
ENGINE_PATH = Path(__file__).resolve().parents[2] / "app" / "research" / "tradability.py"
BACKTEST_ENGINE_PATH = Path(__file__).resolve().parents[2] / "app" / "backtest" / "engine.py"
FULL_REF_PATH = Path(__file__).resolve().parents[2] / "app" / "research" / "tushare" / "full_tradability.py"
STAGE_C_FULL_PATH = Path(__file__).resolve().parents[2] / "app" / "research" / "tushare" / "stage_c_full.py"
PIT_AFTER = "pit_validation_C_2017_boundary_after_cache_fill"


def _payload() -> dict:
    path = AUDIT_ROOT / f"{FORENSIC_AUDIT_NAME}.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _bar(*, close=10.0, volume=1000.0, open_=None, high=None, low=None, previous=10.0) -> MarketBar:
    open_ = close if open_ is None else open_
    high = close if high is None else high
    low = close if low is None else low
    return MarketBar(
        open=open_, high=high, low=low, close=close, volume=volume,
        previous_close=previous, raw_open=open_, raw_high=high, raw_low=low, raw_close=close,
    )


def test_117_rows_fully_reconstructed():
    execution_path = AUDIT_ROOT / f"{EXECUTION_FULL_AUDIT_NAME}.json"
    if not execution_path.exists():
        return
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    rows = freeze_117_rows(execution)
    assert len(rows) == 117
    assert execution["full_tradability_differences"] == 117
    payload = _payload()
    if not payload:
        return
    assert payload["reconstructed_total"] == 117
    assert len(payload["cases"]) == 117
    required = {
        "ts_code", "trade_date", "side", "board", "list_date", "st_status",
        "gate_eligibility", "raw_open", "raw_close", "fill_price", "engine_buy_allowed",
        "reference_buy_allowed", "canonical_up_limit", "primary",
    }
    for item in payload["cases"]:
        assert required <= set(item)


def test_float_boundary_example_exact_replay():
    fill = 94.08999633789062
    raw = 94.09
    up = 94.09
    assert fill == float(np.float32(raw))
    assert round(fill * 100) == round(raw * 100) == round(up * 100)
    # After fen canonicalization both representations are the same quoted price.
    assert _at_limit(fill, up, up=True) is True
    assert _at_limit(raw, up, up=True) is True
    cache_bar = _bar(close=raw, open_=raw, high=raw, low=raw)
    f32 = float(np.float32(raw))
    f32_bar = _bar(close=f32, open_=f32, high=f32, low=f32)
    assert _is_one_price_limit(cache_bar, up, up=True) is True
    assert _is_one_price_limit(f32_bar, up, up=True) is True
    payload = _payload()
    if not payload:
        return
    example = payload.get("example_float_boundary") or {}
    assert example.get("ts_code") == "603444.SH"
    assert example.get("trade_date") == "2017-01-06"
    assert example.get("primary") == "FLOAT_REPRESENTATION_ONLY"
    assert example.get("engine_buy_allowed") is True
    assert example.get("reference_buy_reason") == "buy_limit_up"


def test_no_tolerance_added():
    forensic_src = Path(
        inspect.getfile(__import__("app.research.tushare.divergence_forensics", fromlist=["x"])),
    ).read_text(encoding="utf-8")
    assert "Does not change" in forensic_src
    assert "canonical_side_allowed(" not in forensic_src.split("def classify_row")[1]
    tradability_src = ENGINE_PATH.read_text(encoding="utf-8")
    at_limit_src = inspect.getsource(_at_limit)
    assert "1e-5" not in at_limit_src
    assert "1e-6" not in at_limit_src
    assert "yuan_to_fen" in tradability_src
    assert "at_quoted_limit" in tradability_src
    assert "_PRICE_EPS" not in tradability_src


def test_bj_ipo_first_session_path_trace():
    trace = path_trace()
    assert trace["limit_lookup_invoked_in_matrix_tradability"] is True
    assert trace["parse_limit_price_rejects_zero"] is True
    assert trace["engine_previous_close_guard"] is True
    assert trace["execution_reason_collapses_unknown_previous_close"] is True
    payload = _payload()
    if not payload:
        return
    assert payload["bj_ipo_first_session_total"] == 22
    assert payload["bj_ipo_path_root_cause"] == "IPO_SPECIAL_SEMANTICS"
    assert payload["same_day_stk_limit_entered_engine"] is False
    reasons = payload.get("bj_ipo_true_engine_reasons") or {}
    assert "buy_unknown_previous_close" in reasons


def test_canonical_lookup_invocation_proof():
    trace = path_trace()
    assert trace["limit_lookup_invoked_in_matrix_tradability"] is True
    assert "canonical_limit_prices" in trace["stage_c_to_engine"]
    src = inspect.getsource(
        __import__("app.backtest.engine", fromlist=["_matrix_tradability"])._matrix_tradability,
    )
    assert "config.limit_lookup" in src
    assert "canonical_limit_prices" in ENGINE_PATH.read_text(encoding="utf-8")


def test_previous_close_guard_path_proof():
    trace = path_trace()
    assert trace["matrix_previous_close_from_prior_row"] is True
    assert trace["engine_previous_close_guard"] is True
    collapsed = execution_reason(
        type("D", (), {"reason": "buy_unknown_previous_close", "allowed": False})(),
        side="buy",
    )
    assert collapsed == "buy_suspended"
    assert parse_limit_price(0.0) is None
    assert parse_limit_price(99999.99) == 99999.99


def test_920680_case():
    payload = _payload()
    if not payload:
        return
    rows = payload.get("case_920680") or []
    assert len(rows) == 1
    item = rows[0]
    assert item["primary"] == "DATA_AMBIGUITY"
    assert item["engine_buy_allowed"] is False
    assert item["reference_buy_allowed"] is True
    assert item["stk_limit_sentinel"] is True
    assert item["bar_halted"] is False
    assert item["limit_lookup_both_actuals"] is False
    assert any(ev.get("suspend_type") == "S" for ev in item.get("suspend_evidence") or [])


def test_sell_side_reconciliation():
    payload = _payload()
    if not payload:
        return
    sell = [item for item in payload["cases"] if item["side"] in {"sell", "both"}]
    assert payload["sell_side_mismatch_total"] == len(sell)
    assert sum(payload["sell_side_breakdown"].values()) == len(sell)
    float_sell = [
        item for item in sell
        if item["primary"] == "FLOAT_REPRESENTATION_ONLY" and item["side"] == "sell"
    ]
    ipo_sell = [
        item for item in sell
        if item["primary"] == "IPO_SPECIAL_SEMANTICS"
    ]
    assert len(float_sell) == 12
    assert len(ipo_sell) == 22


def test_root_cause_sum_is_117():
    payload = _payload()
    if not payload:
        return
    counts = payload["root_cause_counts"]
    assert sum(counts[name] for name in PRIMARY_CAUSES) == 117
    assert counts["FLOAT_REPRESENTATION_ONLY"] == 94
    assert counts["IPO_SPECIAL_SEMANTICS"] == 22
    assert counts["DATA_AMBIGUITY"] == 1
    assert counts["OTHER"] == 0
    assert classify_row({
        "ts_code": "920680.BJ", "trade_date": "2025-12-11",
        "engine_buy_allowed": False, "reference_buy_allowed": True,
        "engine_sell_allowed": False, "reference_sell_allowed": False,
    }) == "DATA_AMBIGUITY"


def test_engine_comparator_gate_strategy_boundary_pit_sample_unchanged():
    assert "divergence_forensics" not in ENGINE_PATH.read_text(encoding="utf-8")
    assert "divergence_forensics" not in BACKTEST_ENGINE_PATH.read_text(encoding="utf-8")
    assert "PHASE_2_2_4" not in FULL_REF_PATH.read_text(encoding="utf-8")
    assert "classify_row" not in STAGE_C_FULL_PATH.read_text(encoding="utf-8")
    assert UNKNOWN_ST_STATUS in BLOCKING_REASONS
    assert "divergence_forensics" not in Path(gate_mod.__file__).read_text(encoding="utf-8")
    from app.backtest import strategy as backtest_strategy
    from app.strategy import engine as strategy_engine
    for module in (backtest_strategy, strategy_engine):
        assert "divergence_forensics" not in Path(module.__file__).read_text(encoding="utf-8")
    assert date(2017, 1, 1) == RESEARCH_START_DATE
    day = date(2020, 8, 24)
    assert day in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
    assert limit_depends_on_risk_warning("600000.SH", day)
    sample = AUDIT_ROOT / f"{SAMPLE_C_AUDIT_NAME}.json"
    if sample.exists():
        assert hashlib.sha256(sample.read_bytes()).hexdigest() == FROZEN_SAMPLE_SHA256
    pit = AUDIT_ROOT / f"{PIT_AUDIT_NAME}.json"
    if pit.exists():
        body = json.loads(pit.read_text(encoding="utf-8"))
        assert body.get("verdict") == "PASS"
    pit_c = AUDIT_ROOT / f"{PIT_AFTER}.json"
    if pit_c.exists():
        body = json.loads(pit_c.read_text(encoding="utf-8"))
        assert body.get("verdict") == "PASS"
        assert body.get("tested") == 1384
        assert int(body.get("mismatches") or body.get("mismatch_count") or 0) == 0


def test_price_comparator_and_full_reference_untouched_contract():
    src = inspect.getsource(canonical_side_allowed)
    assert "not_listed" not in src
    ref = full_tradability_side(
        symbol="600000.SH", trade_date=date(2019, 1, 3), side="buy",
        bar=_bar(volume=0.0), fill=10.0,
        list_date=date(2010, 1, 1), delist_date=None, eligible=True, st_status="normal",
        actual_up=11.0, actual_down=9.0, pre_close=10.0,
    )
    assert ref.allowed is False
    assert ref.reason == "no_volume"
    engine = TradabilityEngine()
    decision = engine.can_buy(
        "600000.SH", date(2019, 1, 3),
        TradabilityContext(bar=_bar(close=10.0), fill_price=10.0, limit_up=11.0, limit_down=9.0),
    )
    assert decision.allowed is True

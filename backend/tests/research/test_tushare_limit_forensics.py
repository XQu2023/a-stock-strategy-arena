"""Limit-blocker forensics. Does not change rules, Gate, strategy, or canonical prices."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from app.research import gate as gate_mod
from app.research.gate import (
    BLOCKING_REASONS,
    UNKNOWN_ST_STATUS,
    DataReadinessGate,
    SymbolDaySnapshot,
)
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.limit_forensics import (
    FORENSIC_AUDIT_NAME,
    attribute_st_conflict,
    canonical_hierarchy_proof,
    cluster_conflicts,
    cluster_kind_for_day,
    load_blocker_rows_from_audit,
    session_neighbors,
)
from app.research.tushare.limits import canonical_limit_prices, classify_limit_row
from app.research.tushare.mapping import RESEARCH_START_DATE
from app.research.tushare.pit_validation import (
    FROZEN_STAGE_B_END,
    FROZEN_STAGE_B_START,
    PIT_AUDIT_NAME,
)
from app.research.tushare.runner import study_window


def test_blocker_rows_can_be_rebuilt_from_audit_payload():
    payload = {
        "limit_mismatches": [
            {"symbol": "600000.SH", "classification": "ST_STATUS_CONFLICT"},
            {"symbol": "000001.SZ", "classification": "UNKNOWN_RULE"},
            {"symbol": "300001.SZ", "classification": "ROUNDING_ONLY"},
        ]
        + [{"symbol": f"A{i}.SH", "classification": "ST_STATUS_CONFLICT"} for i in range(154)]
        + [{"symbol": f"U{i}.SZ", "classification": "UNKNOWN_RULE"} for i in range(4)],
    }
    rows = load_blocker_rows_from_audit(payload)
    assert sum(1 for row in rows if row["classification"] == "ST_STATUS_CONFLICT") == 155
    assert sum(1 for row in rows if row["classification"] == "UNKNOWN_RULE") == 5
    assert len(rows) == 160


def test_attribution_counts_reconcile():
    causes = [
        attribute_st_conflict(
            st_status="ST", inferred=0.10, regime_st_depends=True, st_known=True,
            canonical_source="stk_limit", status_transition_nearby=False, inferred_unique=True,
        )[0],
        attribute_st_conflict(
            st_status="normal", inferred=0.05, regime_st_depends=True, st_known=True,
            canonical_source="stk_limit", status_transition_nearby=True, inferred_unique=True,
        )[0],
        attribute_st_conflict(
            st_status="ST", inferred=0.10, regime_st_depends=False, st_known=True,
            canonical_source="stk_limit", status_transition_nearby=False, inferred_unique=True,
        )[0],
        attribute_st_conflict(
            st_status="ST", inferred=None, regime_st_depends=True, st_known=True,
            canonical_source="stk_limit", status_transition_nearby=False, inferred_unique=False,
        )[0],
        attribute_st_conflict(
            st_status="unknown", inferred=0.05, regime_st_depends=True, st_known=False,
            canonical_source="stk_limit", status_transition_nearby=False, inferred_unique=True,
            frozen_empty_anomaly_day=True, neighbor_risk_warning=True,
        )[0],
    ]
    assert causes.count("TUSHARE_SOURCE_INCONSISTENCY") == 1
    assert causes.count("ST_EFFECTIVE_DATE_BOUNDARY") == 1
    assert causes.count("BOARD_REGIME_INTERACTION") == 1
    assert causes.count("PRICE_LIMIT_INFERENCE_AMBIGUOUS") == 1
    assert causes.count("OTHER") == 1
    assert len(causes) == 5


def test_unknown_rule_five_do_not_silently_disappear():
    check = classify_limit_row(
        symbol="600000.SH",
        trade_date=date(2019, 6, 3),
        board="main",
        st_status="normal",
        pre_close_raw=10.0,
        actual_up_raw=14.40,
        actual_down_raw=5.60,
        list_date=date(2010, 1, 4),
    )
    assert check.classification == "UNKNOWN_RULE"
    root = Path(__file__).resolve().parents[3] / "data" / "research" / "tushare" / "audit"
    stage_b = root / "stage_B_2017_boundary.json"
    if stage_b.exists():
        payload = json.loads(stage_b.read_text(encoding="utf-8"))
        assert payload["limit_classification"]["UNKNOWN_RULE"] == 5
        assert payload["limit_classification"]["ST_STATUS_CONFLICT"] == 155


def test_actual_stk_limit_priority_unchanged():
    up, down, source = canonical_limit_prices(
        actual_up=11.01,
        actual_down=8.99,
        symbol="600000.SH",
        trade_date=date(2019, 1, 3),
        st_status="ST",
        pre_close=10.0,
    )
    assert source == "stk_limit"
    assert up == 11.01
    assert down == 8.99
    proof = canonical_hierarchy_proof()
    assert proof["canonical_limit_prices_prefers_stk_limit"] is True
    assert proof["canonical_limit_prices_called_by_tradability_engine"] is True
    assert proof["tradability_engine_uses_price_limit_pct_from_st"] is False


def test_validation_conflict_does_not_change_canonical():
    up, down, source = canonical_limit_prices(
        actual_up=11.0,
        actual_down=9.0,
        symbol="600000.SH",
        trade_date=date(2019, 1, 3),
        st_status="ST",
        pre_close=10.0,
    )
    check = classify_limit_row(
        symbol="600000.SH",
        trade_date=date(2019, 1, 3),
        board="main",
        st_status="ST",
        pre_close_raw=10.0,
        actual_up_raw=11.0,
        actual_down_raw=9.0,
    )
    assert check.classification == "ST_STATUS_CONFLICT"
    assert source == "stk_limit"
    assert up == 11.0
    assert down == 9.0
    assert check.canonical_source == "stk_limit"


def test_temporal_neighborhood_does_not_forward_fill_st():
    sessions = [date(2019, 1, 2), date(2019, 1, 3), date(2019, 1, 4), date(2019, 1, 7)]
    neighbors = session_neighbors(sessions, date(2019, 1, 4))
    assert neighbors["d-1"] == date(2019, 1, 3)
    assert neighbors["d+1"] == date(2019, 1, 7)
    assert neighbors["d+2"] is None
    missing = session_neighbors(sessions, date(2019, 1, 5))
    assert missing["d-1"] is None
    assert missing["d+1"] is None
    assert cluster_conflicts([date(2019, 1, 3)], sessions) == "isolated"
    assert cluster_conflicts([date(2019, 1, 2), date(2019, 1, 3)], sessions) == "2-day_cluster"
    assert cluster_conflicts(
        [date(2019, 1, 2), date(2019, 1, 3), date(2019, 1, 4)], sessions,
    ) == "multi-day_cluster"
    assert cluster_kind_for_day(date(2019, 1, 2), [date(2019, 1, 2), date(2019, 1, 7)], sessions) == "isolated"
    assert cluster_kind_for_day(
        date(2019, 1, 2), [date(2019, 1, 2), date(2019, 1, 3)], sessions,
    ) == "2-day_cluster"
    assert cluster_kind_for_day(
        date(2019, 1, 3),
        [date(2019, 1, 2), date(2019, 1, 3), date(2019, 1, 4)],
        sessions,
    ) == "multi-day_cluster"


def test_frozen_anomaly_still_unknown():
    assert date(2020, 8, 24) in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
    verdict = DataReadinessGate().evaluate(SymbolDaySnapshot(
        symbol="600000.SH",
        trade_date=date(2020, 8, 24),
        raw_open=10.0, raw_high=10.0, raw_low=10.0, raw_close=10.0, volume=100.0,
        list_date=date(1999, 11, 10),
        list_date_source="authoritative",
        delist_date_source="authoritative",
        st_status="unknown",
        st_known=False,
        adjustment="pit",
    ))
    assert UNKNOWN_ST_STATUS in verdict.reasons


def test_gate_unchanged_by_limit_forensics():
    source = Path(gate_mod.__file__).read_text(encoding="utf-8")
    assert "limit_forensics" not in source
    assert "RESEARCH_START_DATE" not in source
    assert UNKNOWN_ST_STATUS in BLOCKING_REASONS


def test_strategy_unchanged_by_limit_forensics():
    from app.backtest import strategy as backtest_strategy
    from app.strategy import engine as strategy_engine

    for module in (backtest_strategy, strategy_engine):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "limit_forensics" not in source
        assert "RESEARCH_START_DATE" not in source


def test_research_boundary_unchanged():
    assert date(2017, 1, 1) == RESEARCH_START_DATE
    assert date(2017, 1, 1) == FROZEN_STAGE_B_START
    assert date(2026, 8, 18) == FROZEN_STAGE_B_END
    start, end = study_window("B", [date(2017, 1, 3), date(2026, 8, 18)])
    assert start == date(2017, 1, 1)
    assert end == date(2026, 8, 18)


def test_pit_pass_artifact_is_not_the_forensic_filename():
    assert FORENSIC_AUDIT_NAME != PIT_AUDIT_NAME
    assert FORENSIC_AUDIT_NAME == "limit_forensics_2017_boundary"
    root = Path(__file__).resolve().parents[3] / "data" / "research" / "tushare" / "audit"
    pit = root / "pit_validation_2017_boundary.json"
    if pit.exists():
        payload = json.loads(pit.read_text(encoding="utf-8"))
        assert payload.get("verdict") == "PASS"
        assert payload.get("tested") == 261
    forensic = root / f"{FORENSIC_AUDIT_NAME}.json"
    if forensic.exists():
        payload = json.loads(forensic.read_text(encoding="utf-8"))
        assert payload["st_status_conflict_total"] == 155
        assert payload["unknown_rule_total"] == 5
        assert len(payload["st_status_conflict_index"]) == 155
        assert len(payload["unknown_rule_rows"]) == 5
        assert payload["reconciliation"]["sum_root_causes_equals_conflict_total"] is True
        assert payload["canonical_hierarchy"]["validation_conflict_changes_canonical_prices"] is False
        assert payload["canonical_hierarchy"]["canonical_limit_prices_prefers_stk_limit"] is True
        assert payload["strategy_action_overlap"] == "NOT_TESTED"
        assert payload["found_our_rule_or_mapping_bug"] is False
        assert payload["root_cause_counts"]["OTHER"] + payload["root_cause_counts"]["ST_EFFECTIVE_DATE_BOUNDARY"] == 155
        assert all(row["unknown_rule_class"] == 2 for row in payload["unknown_rule_rows"])

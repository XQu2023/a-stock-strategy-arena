"""Attribution diagnostics for Stage B UNKNOWN_ST_STATUS. Does not change Gate."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from app.research.gate import (
    BLOCKING_REASONS,
    UNKNOWN_ST_STATUS,
    DataReadinessGate,
    SymbolDaySnapshot,
)
from app.research.tushare.attribution import (
    SampleMemberView,
    assign_primary_reason,
    attribute_missing_ohlc,
    attribute_unknown_verdicts,
    coverage_start_for_symbol,
    diff_samples,
    is_unknown_st_status,
    member_from_audit,
    nature_for,
    pit_not_tested_reason,
    reconcile_expected,
    summarize_unknown_records,
)
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.mapping import STOCK_ST_HISTORY_START
from app.research.tushare.normalize import build_snapshots, lifetime_from_stock_basic


def _snap(**kwargs) -> SymbolDaySnapshot:
    base = dict(
        symbol="600000.SH",
        trade_date=date(2016, 6, 1),
        raw_open=10.0, raw_high=10.0, raw_low=10.0, raw_close=10.0, volume=100.0,
        list_date=date(1999, 11, 10),
        list_date_source="authoritative",
        delist_date_source="authoritative",
        st_status="unknown",
        st_known=False,
        adjustment="pit",
    )
    base.update(kwargs)
    return SymbolDaySnapshot(**base)


def test_primary_reasons_are_mutually_exclusive():
    day = date(2016, 6, 1)
    kwargs = dict(
        coverage_start=STOCK_ST_HISTORY_START,
        successful_days={day},
        failed_days=set(),
        cap_hit_days=set(),
        suspicious_zero_days=set(),
        frozen_days=set(),
    )
    assert assign_primary_reason(day, **kwargs) == "BEFORE_ST_COVERAGE_START"
    kwargs["failed_days"] = {day}
    assert assign_primary_reason(day, **kwargs) == "STOCK_ST_DAY_FAILED"
    kwargs["failed_days"] = set()
    kwargs["cap_hit_days"] = {day}
    assert assign_primary_reason(day, **kwargs) == "STOCK_ST_CAP_HIT"
    kwargs["cap_hit_days"] = set()
    kwargs["successful_days"] = set()
    assert assign_primary_reason(day, **kwargs) == "STOCK_ST_CACHE_MISSING"
    frozen = date(2020, 8, 24)
    assert assign_primary_reason(
        frozen,
        coverage_start=STOCK_ST_HISTORY_START,
        successful_days={frozen},
        failed_days=set(),
        cap_hit_days=set(),
        suspicious_zero_days={frozen},
        frozen_days=set(FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS),
    ) == "ST_EMPTY_DAY_ANOMALY"


def test_attribution_counts_reconcile_to_unknown_st():
    day_a = date(2016, 6, 1)
    day_b = date(2020, 8, 24)
    snaps = [_snap(trade_date=day_a), _snap(trade_date=day_b)]
    gate = DataReadinessGate()
    verdicts = [gate.evaluate(item) for item in snaps]
    assert all(UNKNOWN_ST_STATUS in item.reasons for item in verdicts)
    records = attribute_unknown_verdicts(
        snaps, verdicts,
        boards={"600000.SH": "main"},
        listing={"600000.SH": "listed"},
        observed_st_dates={"600000.SH": [date(2017, 1, 3)]},
        successful_days={day_a, day_b},
        failed_days=set(),
        cap_hit_days=set(),
        suspicious_zero_days={day_b},
        day_row_counts={day_a: 10, day_b: 0},
        present_dates={(snaps[0].symbol, day_a), (snaps[1].symbol, day_b)},
        suspend_dates=set(),
    )
    summary = summarize_unknown_records(records)
    assert summary["unknown_st_attribution_total"] == 2
    assert summary["sum_primary_equals_total"] is True
    counts = summary["primary_reason_counts"]
    assert sum(counts.values()) == 2
    assert counts["BEFORE_ST_COVERAGE_START"] == 1
    assert counts["ST_EMPTY_DAY_ANOMALY"] == 1


def test_frozen_anomaly_is_classified_anomaly_frozen():
    day = date(2020, 8, 24)
    assert day in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
    reason = assign_primary_reason(
        day,
        coverage_start=STOCK_ST_HISTORY_START,
        successful_days={day},
        failed_days=set(),
        cap_hit_days=set(),
        suspicious_zero_days={day},
    )
    assert reason == "ST_EMPTY_DAY_ANOMALY"
    assert nature_for(reason) == "ANOMALY_FROZEN"


def test_normal_stock_st_success_day_is_not_unknown():
    snap = _snap(
        trade_date=date(2019, 1, 3),
        st_status="normal",
        st_known=True,
    )
    assert is_unknown_st_status(snap) is False
    assert DataReadinessGate().evaluate(snap).st_status == "normal"


def test_failed_cap_missing_are_not_normal():
    failed = assign_primary_reason(
        date(2019, 1, 3),
        coverage_start=STOCK_ST_HISTORY_START,
        successful_days=set(),
        failed_days={date(2019, 1, 3)},
        cap_hit_days=set(),
        suspicious_zero_days=set(),
        frozen_days=set(),
    )
    cap = assign_primary_reason(
        date(2019, 1, 3),
        coverage_start=STOCK_ST_HISTORY_START,
        successful_days=set(),
        failed_days=set(),
        cap_hit_days={date(2019, 1, 3)},
        suspicious_zero_days=set(),
        frozen_days=set(),
    )
    missing = assign_primary_reason(
        date(2019, 1, 3),
        coverage_start=STOCK_ST_HISTORY_START,
        successful_days=set(),
        failed_days=set(),
        cap_hit_days=set(),
        suspicious_zero_days=set(),
        frozen_days=set(),
    )
    assert failed == "STOCK_ST_DAY_FAILED"
    assert cap == "STOCK_ST_CAP_HIT"
    assert missing == "STOCK_ST_CACHE_MISSING"
    unknown_snap = _snap(trade_date=date(2019, 1, 3), st_status="unknown", st_known=False)
    assert DataReadinessGate().evaluate(unknown_snap).st_status == "unknown"
    assert DataReadinessGate().evaluate(unknown_snap).st_status != "normal"


def test_denominator_reconciliation_is_exact():
    old = [
        SampleMemberView("AAA", "main", "L", date(2010, 1, 1), None, "A_main_listed", 100),
        SampleMemberView("BBB", "main", "L", date(2010, 1, 1), None, "L_old_listed", 50),
    ]
    new = [
        SampleMemberView("AAA", "main", "L", date(2010, 1, 1), None, "A_main_listed", 100),
        SampleMemberView("CCC", "main", "L", date(2010, 1, 1), None, "B_hist_st", 80),
        SampleMemberView("DDD", "star", "L", date(2019, 7, 22), None, "C_hist_star_st", 20),
    ]
    result = reconcile_expected(old, new, old_expected=150, new_expected=200)
    assert result["additions_new_symbols"] == 100
    assert result["removals_old_symbols"] == 50
    assert result["lifecycle_window_adjustments"] == 0
    assert result["reconstructed"] == 200
    assert result["residual"] == 0
    assert result["exact"] is True


def test_sample_membership_diff_is_deterministic():
    old = [member_from_audit({
        "symbol": "600000.SH", "board": "main", "list_status": "L",
        "list_date": "1999-11-10", "primary": "A_main_listed",
        "expected_days_in_window": 10,
    })]
    extra = member_from_audit({
        "symbol": "000001.SZ", "board": "main", "list_status": "L",
        "list_date": "1991-04-03", "primary": "B_hist_st",
        "expected_days_in_window": 12,
    })
    new = [*old, extra]
    first = diff_samples(old, new)
    second = diff_samples(old, new)
    assert first == second
    assert first["old_sample_count"] == 1
    assert first["new_sample_count"] == 2
    assert first["old_only"] == []
    assert [row["symbol"] for row in first["new_only"]] == ["000001.SZ"]
    assert first["common"] == ["600000.SH"]


def test_diagnostics_do_not_change_gate():
    before = frozenset(BLOCKING_REASONS)
    snap = _snap()
    first = DataReadinessGate().evaluate(snap)
    assign_primary_reason(
        snap.trade_date,
        coverage_start=STOCK_ST_HISTORY_START,
        successful_days={snap.trade_date},
        failed_days=set(),
        cap_hit_days=set(),
        suspicious_zero_days=set(),
        frozen_days=set(),
    )
    second = DataReadinessGate().evaluate(snap)
    assert before == BLOCKING_REASONS
    assert first == second
    assert UNKNOWN_ST_STATUS in first.reasons


def test_diagnostics_do_not_import_strategy():
    import app.research.tushare.attribution as mod
    source = Path(mod.__file__).read_text(encoding="utf-8")
    assert "app.strategy" not in source
    assert "app.backtest.strategy" not in source


def test_diagnostics_do_not_write_stage_b_verdict(tmp_path: Path):
    stage_b = tmp_path / "stage_B.json"
    stage_b.write_text('{"verdict":"PARTIAL","expected_symbol_days":192453}', encoding="utf-8")
    original = stage_b.read_text(encoding="utf-8")
    reconcile_expected(
        [SampleMemberView("AAA", "main", "L", None, None, "A_main_listed", 1)],
        [SampleMemberView("AAA", "main", "L", None, None, "A_main_listed", 1)],
        old_expected=1, new_expected=1,
    )
    pit_not_tested_reason(stage_end=date(2026, 8, 18), adj_horizon=date(2026, 8, 18), changed_symbols=8)
    assert stage_b.read_text(encoding="utf-8") == original


def test_missing_ohlc_splits_suspend_and_gap():
    expected = [
        ("AAA", date(2019, 1, 2)),
        ("AAA", date(2019, 1, 3)),
        ("BBB", date(2019, 1, 2)),
    ]
    stats = attribute_missing_ohlc(
        expected,
        present_dates={("BBB", date(2019, 1, 2))},
        suspend_dates={("AAA", date(2019, 1, 2))},
        list_dates={"AAA": date(2010, 1, 1), "BBB": date(2010, 1, 1)},
        delist_dates={"AAA": None, "BBB": None},
        daily_cache_missing_symbols=set(),
    )
    assert stats["missing_raw_ohlc_total"] == 2
    assert stats["confirmed_suspend_d"] == 1
    assert stats["not_in_suspend_d"] == 1
    assert stats["before_listing"] == 0
    assert stats["after_delisting"] == 0
    assert stats["other"] == 1


def test_coverage_start_matches_mapping_policy():
    assert coverage_start_for_symbol([]) == STOCK_ST_HISTORY_START
    assert coverage_start_for_symbol([date(2018, 1, 2)]) == STOCK_ST_HISTORY_START
    assert coverage_start_for_symbol([date(2016, 3, 1), date(2018, 1, 2)]) == date(2016, 3, 1)


def test_build_snapshots_unknown_before_coverage_still_unknown():
    lifetime = lifetime_from_stock_basic({
        "ts_code": "600000.SH", "list_status": "L", "list_date": "19991110", "market": "主板",
    })
    snaps = build_snapshots(
        symbol="600000.SH",
        lifetime=lifetime,
        expected=[date(2016, 6, 1), date(2019, 1, 3)],
        daily=pl.DataFrame({
            "ts_code": ["600000.SH", "600000.SH"],
            "trade_date": ["20160601", "20190103"],
            "open": [10.0, 10.0], "high": [10.0, 10.0], "low": [10.0, 10.0], "close": [10.0, 10.0],
            "vol": [100.0, 100.0], "amount": [1.0, 1.0],
        }),
        st_rows=pl.DataFrame({
            "ts_code": ["600000.SH"],
            "name": ["ST浦发"],
            "trade_date": ["20190103"],
            "type": ["ST"],
            "type_name": ["ST"],
        }),
        st_query_ok=True,
        st_coverage_complete=True,
        study_end=date(2019, 1, 3),
        adj_by_date={date(2016, 6, 1): 1.0, date(2019, 1, 3): 1.0},
        st_complete_days={date(2016, 6, 1), date(2019, 1, 3)},
    )
    by_day = {item.trade_date: item for item in snaps}
    assert by_day[date(2016, 6, 1)].st_known is False
    assert by_day[date(2019, 1, 3)].st_status == "ST"
    assert is_unknown_st_status(by_day[date(2016, 6, 1)]) is True
    assert is_unknown_st_status(by_day[date(2019, 1, 3)]) is False

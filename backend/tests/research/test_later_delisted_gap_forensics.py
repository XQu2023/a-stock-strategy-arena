"""Phase 3.2.4 Gate C forensic unit tests. No live token, no 5886 scan."""
from __future__ import annotations

from datetime import date

import polars as pl

from app.research.tushare.later_delisted_gap_forensics import (
    GATE_C_LISTED_MIN,
    classify_missing_day,
    compress_blocks,
    gate_c_fails,
    halt_days_from_suspend,
)


def test_gate_c_rule_is_unchanged():
    assert GATE_C_LISTED_MIN == 60
    assert gate_c_fails({
        "listed_days": 61, "unexplained_missing": 61, "non_halt_coverage_pct": 49.9,
    }) is True
    assert gate_c_fails({
        "listed_days": 61, "unexplained_missing": 61, "non_halt_coverage_pct": 50.0,
    }) is False
    assert gate_c_fails({
        "listed_days": 60, "unexplained_missing": 61, "non_halt_coverage_pct": 10.0,
    }) is False


def test_compress_blocks_merges_contiguous_sessions():
    days = [
        date(2017, 1, 3), date(2017, 1, 4), date(2017, 1, 5),
        date(2017, 1, 6), date(2017, 1, 9),
    ]
    missing = [date(2017, 1, 4), date(2017, 1, 5), date(2017, 1, 9)]
    blocks = compress_blocks(missing, days)
    assert len(blocks) == 2
    assert blocks[0]["start"] == "2017-01-04"
    assert blocks[0]["end"] == "2017-01-05"
    assert blocks[0]["length"] == 2
    assert blocks[0]["previous_available_daily"] == "2017-01-03"
    assert blocks[0]["next_available_daily"] == "2017-01-06"
    assert blocks[1]["length"] == 1
    assert blocks[1]["start"] == "2017-01-09"


def test_halt_interval_uses_s_to_r_half_open():
    listed = [
        date(2017, 1, 3), date(2017, 1, 4), date(2017, 1, 5), date(2017, 1, 6),
    ]
    frame = pl.DataFrame({
        "ts_code": ["002260.SZ", "002260.SZ"],
        "trade_date": ["20170103", "20170106"],
        "suspend_type": ["S", "R"],
        "suspend_timing": [None, None],
    })
    halt = halt_days_from_suspend(frame, listed)
    assert date(2017, 1, 3) in halt
    assert date(2017, 1, 4) in halt
    assert date(2017, 1, 5) in halt
    assert date(2017, 1, 6) not in halt


def test_unpaired_s_halts_through_delist_window():
    listed = [date(2017, 1, 3), date(2017, 1, 4), date(2017, 1, 5)]
    frame = pl.DataFrame({
        "trade_date": ["20170104"],
        "suspend_type": ["S"],
    })
    halt = halt_days_from_suspend(frame, listed)
    assert halt == {date(2017, 1, 4), date(2017, 1, 5)}


def test_classify_does_not_treat_missing_daily_as_halt():
    unknown = classify_missing_day(
        date(2017, 1, 4),
        listed=True,
        same_day_s=False,
        in_halt_interval=False,
        st_kind=None,
        basic_present=False,
        daily_live_present=None,
        near_delist=False,
    )
    assert unknown == "UNKNOWN"
    halt = classify_missing_day(
        date(2017, 1, 4),
        listed=True,
        same_day_s=False,
        in_halt_interval=True,
        st_kind=None,
        basic_present=False,
        daily_live_present=False,
        near_delist=False,
    )
    assert halt == "CONFIRMED_FULL_HALT"
    conflict = classify_missing_day(
        date(2017, 1, 4),
        listed=True,
        same_day_s=False,
        in_halt_interval=False,
        st_kind=None,
        basic_present=False,
        daily_live_present=True,
        near_delist=False,
    )
    assert conflict == "DATA_CONFLICT"
    gap = classify_missing_day(
        date(2017, 1, 4),
        listed=True,
        same_day_s=False,
        in_halt_interval=False,
        st_kind=None,
        basic_present=True,
        daily_live_present=False,
        near_delist=False,
    )
    assert gap == "PROVIDER_DAILY_GAP"


def test_reconciliation_categories_are_mutually_exclusive():
    labels = [
        classify_missing_day(
            date(2017, 1, 3), listed=False, same_day_s=False, in_halt_interval=False,
            st_kind=None, basic_present=False, daily_live_present=None, near_delist=False,
        ),
        classify_missing_day(
            date(2017, 1, 4), listed=True, same_day_s=True, in_halt_interval=False,
            st_kind="ST", basic_present=True, daily_live_present=False, near_delist=True,
        ),
    ]
    assert labels == ["LIFECYCLE_NOT_APPLICABLE", "CONFIRMED_FULL_HALT"]

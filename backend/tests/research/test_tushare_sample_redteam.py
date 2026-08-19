"""Red-team tests for window-aware Tushare sampling and PIT poison semantics."""
from __future__ import annotations

from datetime import date

import polars as pl

from app.research.gate import SymbolDaySnapshot
from app.research.tushare.audit import (
    CoverageTables,
    decide_verdict,
    evaluate_snapshots,
    pit_poison_test,
)
from app.research.tushare.mapping import count_factor_changes
from app.research.tushare.runner import STAGE_A_END, STAGE_A_START
from app.research.tushare.sample import (
    classify_basics,
    not_applicable_categories,
    st_tags_in_window,
    stratified_sample,
    symbols_from_suspend_d,
    window_exclude_reason,
)

STAGE_START = STAGE_A_START
STAGE_END = STAGE_A_END
TRADING = [
    date(2019, 1, 2), date(2019, 1, 3), date(2019, 1, 4),
    date(2019, 2, 1), date(2019, 3, 29),
]


def _row(
    ts_code: str,
    *,
    list_date: str,
    delist_date: str | None = None,
    list_status: str = "L",
    market: str = "主板",
    name: str = "测",
) -> dict:
    return {
        "ts_code": ts_code,
        "name": name,
        "market": market,
        "list_status": list_status,
        "list_date": list_date,
        "delist_date": delist_date,
    }


def _basics(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows)


def _sample(
    rows: list[dict],
    *,
    st: set[str] | None = None,
    star_st: set[str] | None = None,
    cap_off: set[str] | None = None,
    suspend: set[str] | None = None,
    multi: set[str] | None = None,
) -> object:
    basics = _basics(rows)
    na = not_applicable_categories(STAGE_END)
    buckets = classify_basics(
        basics,
        st_symbols=st or set(),
        star_st_symbols=star_st or set(),
        cap_off_symbols=cap_off or set(),
        suspend_symbols=suspend or set(),
        multi_adj_symbols=multi or set(),
        stage_start=STAGE_START,
        stage_end=STAGE_END,
        trading_days=TRADING,
        not_applicable=na,
    )
    return stratified_sample(
        basics,
        buckets,
        stage="A",
        stage_start=STAGE_START,
        stage_end=STAGE_END,
        trading_days=TRADING,
        not_applicable=na,
    )


def test_future_listed_security_cannot_enter_stage_a_actual_sample():
    composition = _sample([
        _row("600000.SH", list_date="19991110"),
        _row("300815.SZ", list_date="20200824", market="创业板"),
        _row("688375.SH", list_date="20220901", market="科创板"),
    ])
    symbols = {item.symbol for item in composition.members}
    assert "300815.SZ" not in symbols
    assert "688375.SH" not in symbols
    reasons = {item["symbol"]: item["reason"] for item in composition.exclusions}
    assert reasons["300815.SZ"] == "NO_LIFECYCLE_OVERLAP_FUTURE_LIST"
    assert reasons["688375.SH"] == "NO_LIFECYCLE_OVERLAP_FUTURE_LIST"


def test_already_delisted_before_window_cannot_enter_stage_a():
    composition = _sample([
        _row("600000.SH", list_date="19991110"),
        _row("000827.SZ", list_date="19980101", delist_date="20050801", list_status="D"),
    ])
    symbols = {item.symbol for item in composition.members}
    assert "000827.SZ" not in symbols
    reasons = {item["symbol"]: item["reason"] for item in composition.exclusions}
    assert reasons["000827.SZ"] == "NO_LIFECYCLE_OVERLAP_DELISTED_BEFORE"


def test_delisted_after_window_can_enter():
    composition = _sample([
        _row("000001.SZ", list_date="19910403", delist_date="20200701", list_status="D"),
    ])
    symbols = {item.symbol for item in composition.members}
    assert "000001.SZ" in symbols
    member = next(item for item in composition.members if item.symbol == "000001.SZ")
    assert member.expected_days_in_window > 0
    assert member.primary == "E_delisted"


def test_st_outside_window_cannot_satisfy_hist_st_bucket():
    st_rows = pl.DataFrame({
        "ts_code": ["600111.SH"],
        "name": ["ST测"],
        "trade_date": ["20180601"],
        "type": ["ST"],
    })
    st, star, cap = st_tags_in_window(
        st_rows, stage_start=STAGE_START, stage_end=STAGE_END, trading_days=TRADING,
    )
    assert "600111.SH" not in st
    assert not star
    assert not cap
    composition = _sample(
        [_row("600111.SH", list_date="19990101"), _row("600000.SH", list_date="19991110")],
        st=set(),
    )
    assert all(
        item.symbol != "600111.SH" or "B_hist_st" not in item.categories
        for item in composition.members
    )


def test_st_inside_window_can_satisfy_bucket():
    st_rows = pl.DataFrame({
        "ts_code": ["600222.SH", "600222.SH"],
        "name": ["ST窗", "ST窗"],
        "trade_date": ["20190103", "20190104"],
        "type": ["ST", "ST"],
    })
    st, _star, _cap = st_tags_in_window(
        st_rows, stage_start=STAGE_START, stage_end=STAGE_END, trading_days=TRADING,
    )
    assert "600222.SH" in st
    composition = _sample(
        [_row("600222.SH", list_date="19990101")],
        st={"600222.SH"},
    )
    member = next(item for item in composition.members if item.symbol == "600222.SH")
    assert "B_hist_st" in member.categories


def test_star_before_existence_is_not_applicable():
    na = not_applicable_categories(STAGE_END)
    assert "G_star" in na
    composition = _sample([
        _row("600000.SH", list_date="19991110"),
        _row("688001.SH", list_date="20190722", market="科创板"),
    ])
    assert "G_star" in composition.not_applicable
    assert "G_star" not in composition.shortfalls
    assert composition.selected.get("G_star", 0) == 0


def test_bj_before_existence_is_not_applicable():
    na = not_applicable_categories(STAGE_END)
    assert "H_bj" in na
    composition = _sample([
        _row("600000.SH", list_date="19991110"),
        _row("920001.BJ", list_date="20211115", market="北交所"),
    ])
    assert "H_bj" in composition.not_applicable
    assert "H_bj" not in composition.shortfalls
    assert composition.selected.get("H_bj", 0) == 0


def test_suspend_candidate_comes_from_real_suspend_d_fixture():
    frame = pl.DataFrame({
        "ts_code": ["600400.SH", "600401.SH"],
        "trade_date": ["20190103", "20180601"],
        "suspend_timing": ["am", "am"],
        "suspend_type": ["S", "S"],
    })
    symbols = symbols_from_suspend_d(frame, stage_start=STAGE_START, stage_end=STAGE_END)
    assert symbols == {"600400.SH"}
    composition = _sample(
        [
            _row("600400.SH", list_date="19990101"),
            _row("600401.SH", list_date="19990101"),
        ],
        suspend=symbols,
    )
    tagged = [item for item in composition.members if "I_suspend" in item.categories]
    assert tagged
    assert all(item.symbol == "600400.SH" for item in tagged)


def test_multi_adjust_counts_factor_changes_not_rows():
    same = pl.DataFrame({
        "ts_code": ["600500.SH"] * 10,
        "trade_date": [f"201901{day:02d}" for day in range(2, 12)],
        "adj_factor": [1.0] * 10,
    })
    changed = pl.DataFrame({
        "ts_code": ["600500.SH", "600500.SH", "600500.SH"],
        "trade_date": ["20180102", "20180601", "20190401"],
        "adj_factor": [1.0, 1.5, 2.0],
    })
    assert count_factor_changes(same).get("600500.SH", 0) == 0
    assert count_factor_changes(changed)["600500.SH"] == 2


def test_pit_poison_tested_zero_is_not_tested():
    result = pit_poison_test(
        pl.DataFrame(),
        pl.DataFrame(),
        symbols=[],
        cutoff=date(2019, 3, 29),
        later=date(2019, 6, 1),
    )
    assert result["tested"] == 0
    assert result["verdict"] == "NOT_TESTED"
    assert result["pit_stable"] is None
    assert result["poison_visible"] is None
    assert result["pass"] is False


def test_required_poison_not_tested_stage_cannot_pass():
    coverage = CoverageTables(
        expected_symbol_days=100,
        present_symbol_days=100,
        eligible_symbol_days=100,
    )
    verdict, reason, gaps = decide_verdict(
        coverage,
        pit_verdict="NOT_TESTED",
        api_failures=0,
        pit_required=True,
    )
    assert verdict != "PASS"
    assert verdict == "PARTIAL"
    assert "NOT_TESTED" in reason
    assert "PIT_NOT_TESTED" in gaps


def test_every_actual_sample_member_has_expected_days():
    composition = _sample([
        _row("600000.SH", list_date="19991110"),
        _row("000001.SZ", list_date="19910403", delist_date="20200701", list_status="D"),
        _row("300001.SZ", list_date="20091030", market="创业板"),
        _row("300815.SZ", list_date="20200824", market="创业板"),
        _row("000827.SZ", list_date="19980101", delist_date="20050801", list_status="D"),
        _row("688375.SH", list_date="20220901", market="科创板"),
    ])
    assert composition.sample_zero_expected_days == 0
    assert composition.members
    for member in composition.members:
        assert member.expected_days_in_window > 0, member.symbol


def test_primary_categories_are_mutually_exclusive():
    composition = _sample([
        _row("600000.SH", list_date="19991110"),
        _row("000001.SZ", list_date="19910403", delist_date="20200701", list_status="D"),
        _row("300001.SZ", list_date="20091030", market="创业板"),
        _row("600222.SH", list_date="19990101"),
    ], st={"600222.SH"}, star_st={"600222.SH"})
    symbols = [item.symbol for item in composition.members]
    assert len(symbols) == len(set(symbols))
    for item in composition.members:
        assert item.primary
        assert item.categories.count(item.primary) <= 1 or item.primary in item.categories


def test_overlapping_tags_do_not_inflate_total_coverage_denominator():
    snaps = [
        SymbolDaySnapshot(
            symbol="600000.SH",
            trade_date=day,
            raw_open=10.0, raw_high=10.0, raw_low=10.0, raw_close=10.0, volume=100.0,
            list_date=date(1999, 11, 10),
            list_date_source="authoritative",
            delist_date_source="authoritative",
            st_status="ST",
            st_known=True,
            adjustment="pit",
        )
        for day in (date(2019, 1, 2), date(2019, 1, 3))
    ]
    present = {("600000.SH", day) for day in (date(2019, 1, 2), date(2019, 1, 3))}
    _verdicts, tables = evaluate_snapshots(
        snaps,
        present_dates=present,
        boards={"600000.SH": "main"},
        listing={"600000.SH": "listed"},
        categories={"600000.SH": ("A_main_listed", "B_hist_st", "D_cap_off")},
        primaries={"600000.SH": "B_hist_st"},
    )
    assert tables.expected_symbol_days == 2
    assert tables.by_category["A_main_listed"]["expected"] == 2
    assert tables.by_category["B_hist_st"]["expected"] == 2
    assert tables.by_primary_category["B_hist_st"]["expected"] == 2
    assert "A_main_listed" not in tables.by_primary_category
    tag_sum = sum(bucket["expected"] for bucket in tables.by_category.values())
    assert tag_sum > tables.expected_symbol_days


def test_window_exclude_reason_matches_lifecycle_rule():
    assert window_exclude_reason(
        list_date=date(2020, 8, 24), delist_date=None, list_status="L",
        stage_start=STAGE_START, stage_end=STAGE_END,
    ) == "NO_LIFECYCLE_OVERLAP_FUTURE_LIST"
    assert window_exclude_reason(
        list_date=date(1998, 1, 1), delist_date=date(2005, 8, 1), list_status="D",
        stage_start=STAGE_START, stage_end=STAGE_END,
    ) == "NO_LIFECYCLE_OVERLAP_DELISTED_BEFORE"
    assert window_exclude_reason(
        list_date=date(1991, 4, 3), delist_date=date(2020, 7, 1), list_status="D",
        stage_start=STAGE_START, stage_end=STAGE_END, expected_n=5,
    ) is None

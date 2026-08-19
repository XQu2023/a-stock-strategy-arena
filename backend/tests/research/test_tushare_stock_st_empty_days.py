"""stock_st empty-day scan: success+0 rows is not automatically NORMAL."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from app.research.gate import UNKNOWN_ST_STATUS, DataReadinessGate, SymbolDaySnapshot
from app.research.tushare.audit import empty_anomaly_impact, evaluate_snapshots
from app.research.tushare.cache import ResearchCache, cache_key
from app.research.tushare.empty_days import (
    DATA_INCONSISTENT_RETRY,
    FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS,
    ST_EMPTY_DAY_ANOMALY,
    classify_zero_days,
)
from app.research.tushare.fetch import ST_FIELDS, TushareFetcher
from app.research.tushare.normalize import build_snapshots, lifetime_from_stock_basic
from tests.research.test_tushare_stock_st_range import (
    CAL,
    END,
    ST,
    START,
    SpyClient,
    _cal_items,
    _fetcher,
    _ok,
    _st_row,
)

ISOLATED = {
    "20190102": [_st_row("000001.SZ", date(2019, 1, 2), "ST平安")],
    "20190103": [],
    "20190107": [_st_row("000001.SZ", date(2019, 1, 7), "ST平安")],
    "20190108": [_st_row("000001.SZ", date(2019, 1, 8), "ST平安")],
}


def test_nonzero_day_absent_symbol_stays_normal(tmp_path: Path):
    rows = {
        "20190102": [_st_row("000001.SZ", date(2019, 1, 2), "ST平安")],
        "20190103": [_st_row("000001.SZ", date(2019, 1, 3), "ST平安")],
        "20190107": [_st_row("000001.SZ", date(2019, 1, 7), "ST平安")],
        "20190108": [_st_row("000001.SZ", date(2019, 1, 8), "ST平安")],
    }
    result = _fetcher(tmp_path, rows)[0].stock_st_range(START, END)
    assert result.transport_complete is True
    assert result.content_complete is True
    assert result.complete is True
    assert result.status_for("600000.SH", date(2019, 1, 2)) == "normal"
    assert result.status_for("000001.SZ", date(2019, 1, 2)) == "ST"


def test_isolated_zero_between_nonzero_is_unknown(tmp_path: Path):
    result = _fetcher(tmp_path, ISOLATED)[0].stock_st_range(START, END)
    assert date(2019, 1, 3) in result.suspicious_zero_days
    assert result.status_for("000001.SZ", date(2019, 1, 3)) == "unknown"
    assert result.status_for("000001.SZ", date(2019, 1, 2)) == "ST"
    assert ST_EMPTY_DAY_ANOMALY in result.reasons_for(date(2019, 1, 3))
    assert result.empty_scan is not None
    classes = {item.trade_date: item.classification for item in result.empty_scan.diagnostics}
    assert classes[date(2019, 1, 3)] == "ISOLATED_ZERO_BETWEEN_NONZERO"


def test_zero_block_is_unknown(tmp_path: Path):
    rows = {
        "20190102": [_st_row("000001.SZ", date(2019, 1, 2), "ST平安")],
        "20190103": [],
        "20190107": [],
        "20190108": [_st_row("000001.SZ", date(2019, 1, 8), "ST平安")],
    }
    result = _fetcher(tmp_path, rows)[0].stock_st_range(START, END)
    assert result.status_for("000001.SZ", date(2019, 1, 3)) == "unknown"
    assert result.status_for("000001.SZ", date(2019, 1, 7)) == "unknown"
    assert result.empty_scan is not None
    assert result.empty_scan.zero_blocks
    classes = {item.trade_date: item.classification for item in result.empty_scan.diagnostics}
    assert classes[date(2019, 1, 3)] == "ZERO_BLOCK"
    assert classes[date(2019, 1, 7)] == "ZERO_BLOCK"


def test_zero_day_is_not_automatically_normal(tmp_path: Path):
    result = _fetcher(tmp_path, ISOLATED)[0].stock_st_range(START, END)
    assert result.status_for("600000.SH", date(2019, 1, 3)) != "normal"
    assert result.status_for("000001.SZ", date(2019, 1, 3)) != "normal"


def test_transport_complete_content_anomaly_is_incomplete(tmp_path: Path):
    result = _fetcher(tmp_path, ISOLATED)[0].stock_st_range(START, END)
    assert result.transport_complete is True
    assert result.content_complete is False
    assert result.complete is False
    assert result.reason == ST_EMPTY_DAY_ANOMALY


def test_suspicious_zero_day_reason_recorded(tmp_path: Path):
    result = _fetcher(tmp_path, ISOLATED)[0].stock_st_range(START, END)
    assert result.reasons_for(date(2019, 1, 3)) == (ST_EMPTY_DAY_ANOMALY,)
    assert result.reason == ST_EMPTY_DAY_ANOMALY


def test_cache_scan_finds_zero_day_and_missing_cache(tmp_path: Path):
    fetcher, _client = _fetcher(tmp_path, ISOLATED)
    fetcher.stock_st_range(START, END)
    gone = cache_key("stock_st", {"trade_date": "20190108"}, ST_FIELDS)
    fetcher.cache.raw_path(gone).unlink()
    fetcher.cache.meta_path(gone).unlink()
    scan = fetcher.scan_stock_st_cache([
        date(2019, 1, 2), date(2019, 1, 3), date(2019, 1, 7), date(2019, 1, 8),
    ])
    assert date(2019, 1, 3) in scan.zero_days
    assert date(2019, 1, 8) in scan.missing_cache_days
    assert date(2019, 1, 8) not in scan.zero_days
    assert scan.zero_days != scan.missing_cache_days


def test_repeated_live_zero_remains_anomaly(tmp_path: Path):
    fetcher, _client = _fetcher(tmp_path, ISOLATED)
    result = fetcher.stock_st_range(START, END)
    empty_key = cache_key("stock_st", {"trade_date": "20190103"}, ST_FIELDS)
    assert fetcher.cache.load_raw(empty_key) is not None
    assert fetcher.cache.load_raw(empty_key).height == 0
    rechecks = fetcher.recheck_stock_st_zero_days([date(2019, 1, 3)])
    assert rechecks[0].live_count == 0
    assert rechecks[0].inconsistent is False
    assert rechecks[0].reason == ST_EMPTY_DAY_ANOMALY
    assert fetcher.cache.load_raw(empty_key).height == 0
    assert result.status_for("000001.SZ", date(2019, 1, 3)) == "unknown"


def test_repeated_live_nonzero_flags_inconsistency(tmp_path: Path):
    calls = {"n": 0}

    def transport(payload: dict) -> dict:
        api = payload.get("api_name")
        params = dict(payload.get("params") or {})
        if api == "trade_cal":
            return _ok(CAL, _cal_items())
        trade_date = str(params.get("trade_date") or "")
        calls["n"] += 1
        if trade_date == "20190103" and calls["n"] <= 4:
            return _ok(ST, [])
        day = date(int(trade_date[:4]), int(trade_date[4:6]), int(trade_date[6:8]))
        return _ok(ST, [_st_row("000001.SZ", day, "ST平安")])

    cache = ResearchCache(tmp_path)
    fetcher = TushareFetcher(
        SpyClient(transport=transport, min_interval=0, max_attempts=1),
        cache,
    )
    result = fetcher.stock_st_range(START, END)
    assert date(2019, 1, 3) in result.suspicious_zero_days
    empty_key = cache_key("stock_st", {"trade_date": "20190103"}, ST_FIELDS)
    rechecks = fetcher.recheck_stock_st_zero_days([date(2019, 1, 3)])
    assert rechecks[0].inconsistent is True
    assert rechecks[0].reason == DATA_INCONSISTENT_RETRY
    assert rechecks[0].live_count > 0
    assert cache.load_raw(empty_key).height == 0
    assert result.status_for("000001.SZ", date(2019, 1, 3)) == "unknown"


def test_no_forward_or_back_fill_from_neighbor_st(tmp_path: Path):
    result = _fetcher(
        tmp_path,
        {
            "20190102": [_st_row("600000.SH", date(2019, 1, 2), "*ST浦发")],
            "20190103": [],
            "20190107": [_st_row("600000.SH", date(2019, 1, 7), "*ST浦发")],
            "20190108": [_st_row("600000.SH", date(2019, 1, 8), "*ST浦发")],
        },
    )[0].stock_st_range(START, END)
    assert result.status_for("600000.SH", date(2019, 1, 2)) == "*ST"
    assert result.status_for("600000.SH", date(2019, 1, 3)) == "unknown"
    assert result.status_for("600000.SH", date(2019, 1, 7)) == "*ST"


def test_gate_unknown_behavior_unchanged_on_empty_anomaly(tmp_path: Path):
    result = _fetcher(tmp_path, ISOLATED)[0].stock_st_range(START, END)
    assert result.status_for("600000.SH", date(2019, 1, 3)) == "unknown"
    verdict = DataReadinessGate().evaluate(SymbolDaySnapshot(
        symbol="600000.SH",
        trade_date=date(2019, 1, 3),
        raw_open=10.0, raw_high=10.0, raw_low=10.0, raw_close=10.0, volume=100.0,
        list_date=date(1999, 11, 10),
        list_date_source="authoritative",
        delist_date_source="authoritative",
        st_status="unknown",
        st_known=False,
        adjustment="pit",
    ))
    assert UNKNOWN_ST_STATUS in verdict.reasons
    assert verdict.eligibility == "ineligible"


def test_classify_does_not_invent_legitimate_zero():
    ordered = [date(2020, 8, 21), date(2020, 8, 24), date(2020, 8, 25)]
    scan = classify_zero_days(ordered, {
        date(2020, 8, 21): 212,
        date(2020, 8, 24): 0,
        date(2020, 8, 25): 214,
    })
    assert scan.diagnostics[0].classification == "ISOLATED_ZERO_BETWEEN_NONZERO"
    assert scan.legitimate_zero_days == []
    assert scan.diagnostics[0].near_regime_change is True


def test_frozen_anomaly_dates_are_locked():
    assert len(FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS) == 20
    assert date(2020, 8, 24) in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
    assert date(2020, 8, 3) in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
    assert date(2020, 8, 4) in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS


def test_frozen_day_stays_unknown_even_if_rows_present(tmp_path: Path):
    open_days = [date(2020, 8, 21), date(2020, 8, 24), date(2020, 8, 25)]

    def transport(payload: dict) -> dict:
        api = payload.get("api_name")
        params = dict(payload.get("params") or {})
        if api == "trade_cal":
            return _ok(CAL, [
                ["SSE", day.strftime("%Y%m%d"), 1, None] for day in open_days
            ])
        trade_date = str(params["trade_date"])
        day = date(int(trade_date[:4]), int(trade_date[4:6]), int(trade_date[6:8]))
        return _ok(ST, [_st_row("000001.SZ", day, "ST平安")])

    result = TushareFetcher(
        SpyClient(transport=transport, min_interval=0, max_attempts=1),
        ResearchCache(tmp_path),
    ).stock_st_range(date(2020, 8, 21), date(2020, 8, 25))
    assert result.transport_complete is True
    assert date(2020, 8, 24) in result.suspicious_zero_days
    assert result.status_for("000001.SZ", date(2020, 8, 24)) == "unknown"
    assert result.status_for("000001.SZ", date(2020, 8, 21)) == "ST"
    assert result.content_complete is False
    assert result.content_ok_days() == {date(2020, 8, 21), date(2020, 8, 25)}


def test_stage_b_snapshot_path_keeps_empty_day_unknown(tmp_path: Path):
    result = _fetcher(tmp_path, ISOLATED)[0].stock_st_range(START, END)
    assert result.transport_complete is True
    lifetime = lifetime_from_stock_basic({
        "ts_code": "000001.SZ",
        "list_status": "L",
        "list_date": "19910403",
        "market": "主板",
    })
    expected = [date(2019, 1, 2), date(2019, 1, 3), date(2019, 1, 7), date(2019, 1, 8)]
    daily = pl.DataFrame({
        "ts_code": ["000001.SZ"] * 4,
        "trade_date": ["20190102", "20190103", "20190107", "20190108"],
        "open": [10.0] * 4, "high": [10.0] * 4, "low": [10.0] * 4, "close": [10.0] * 4,
        "vol": [100.0] * 4, "amount": [1.0] * 4,
    })
    snaps = build_snapshots(
        symbol="000001.SZ",
        lifetime=lifetime,
        expected=expected,
        daily=daily,
        st_rows=result.frame,
        st_query_ok=True,
        st_coverage_complete=result.transport_complete,
        study_end=END,
        adj_by_date={day: 1.0 for day in expected},
        st_complete_days=result.content_ok_days(),
    )
    by_day = {item.trade_date: item for item in snaps}
    assert by_day[date(2019, 1, 2)].st_status == "ST"
    assert by_day[date(2019, 1, 3)].st_status == "unknown"
    assert by_day[date(2019, 1, 3)].st_known is False
    assert by_day[date(2019, 1, 3)].st_status != "normal"
    verdict = DataReadinessGate().evaluate(by_day[date(2019, 1, 3)])
    assert UNKNOWN_ST_STATUS in verdict.reasons
    assert ST_EMPTY_DAY_ANOMALY not in verdict.reasons
    present = {(item.symbol, item.trade_date) for item in snaps}
    _verdicts, tables = evaluate_snapshots(
        snaps,
        present_dates=present,
        boards={"000001.SZ": "main"},
        listing={"000001.SZ": "listed"},
        categories={"000001.SZ": ("A_main_listed",)},
        empty_anomaly_days=set(result.suspicious_zero_days),
    )
    assert tables.reason_counts.get(ST_EMPTY_DAY_ANOMALY) == 1
    assert tables.reason_counts.get(UNKNOWN_ST_STATUS, 0) >= 1
    impact = empty_anomaly_impact(
        snaps, _verdicts, present_dates=present, anomaly_days=set(result.suspicious_zero_days),
    )
    assert impact["expected_symbol_days"] == 1
    assert impact["unknown_status_days"] == 1
    assert impact["normal_status_days"] == 0
    assert impact["st_dependent_regime_days"] == 1

"""Tushare research adapter/audit. Mock the API; CI must not need a token."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import httpx
import polars as pl
import pytest

from app.research.gate import (
    DELISTED,
    DUPLICATE_BAR,
    MISSING_RAW_OHLC,
    NOT_LISTED,
    UNKNOWN_ST_STATUS,
    DataReadinessGate,
    SymbolDaySnapshot,
)
from app.research.tushare.audit import (
    compare_limits,
    evaluate_snapshots,
    pit_poison_test,
    suspension_stats,
)
from app.research.tushare.cache import ResearchCache, cache_key
from app.research.tushare.client import (
    TokenMissingError,
    TushareClient,
    TushareRequestError,
    require_token,
)
from app.research.tushare.mapping import (
    adj_factor_events,
    daily_to_raw_ohlcv,
    resolve_st_status,
    st_kind_from_row,
)
from app.research.tushare.normalize import (
    build_snapshots,
    expected_days,
    lifetime_from_stock_basic,
)
from app.research.tushare.runner import main
from app.research.universe import HistoricalUniverse


def _ok(fields: list[str], items: list[list] | None = None) -> dict:
    return {"code": 0, "msg": "", "data": {"fields": fields, "items": items or []}}


def test_token_missing_fails_immediately(monkeypatch):
    monkeypatch.delenv("TUSHARE_TOKEN", raising=False)
    with pytest.raises(TokenMissingError, match="TUSHARE_TOKEN"):
        require_token()
    with pytest.raises(TokenMissingError):
        TushareClient()
    assert main(["--stage", "A"]) == 2


def test_st_empty_successful_response_is_normal():
    status, known, provenance = resolve_st_status(
        trade_date=date(2019, 1, 3),
        query_ok=True,
        coverage_complete=True,
        coverage_start=date(2017, 1, 1),
        coverage_end=date(2019, 3, 29),
        row_kind=None,
    )
    assert status == "normal"
    assert known is True
    assert provenance == "normal"


def test_st_request_failure_is_unknown():
    status, known, provenance = resolve_st_status(
        trade_date=date(2019, 1, 3),
        query_ok=False,
        coverage_complete=False,
        coverage_start=date(2017, 1, 1),
        coverage_end=date(2019, 3, 29),
        row_kind=None,
    )
    assert status == "unknown"
    assert known is False
    assert provenance == "unknown"


def test_st_before_coverage_is_unknown_not_normal():
    status, known, _ = resolve_st_status(
        trade_date=date(2016, 6, 1),
        query_ok=True,
        coverage_complete=True,
        coverage_start=date(2017, 1, 1),
        coverage_end=date(2024, 1, 2),
        row_kind=None,
    )
    assert status == "unknown"
    assert known is False


def test_st_row_maps_star_st_from_name():
    assert st_kind_from_row("*ST康美", "ST") == "*ST"
    assert st_kind_from_row("ST康美", "ST") == "ST"


def test_delisted_lifecycle_from_stock_basic():
    lifetime = lifetime_from_stock_basic({
        "ts_code": "000666.SZ",
        "name": "退市某股",
        "list_status": "D",
        "list_date": "19990104",
        "delist_date": "20200701",
        "market": "主板",
    })
    assert lifetime.list_date == date(1999, 1, 4)
    assert lifetime.delist_date == date(2020, 7, 1)
    assert lifetime.list_date_source == "authoritative"
    assert lifetime.delist_date_source == "authoritative"
    gate = DataReadinessGate()
    after = gate.evaluate(SymbolDaySnapshot(
        symbol="000666.SZ",
        trade_date=date(2020, 7, 1),
        raw_open=1.0, raw_high=1.0, raw_low=1.0, raw_close=1.0, volume=1.0,
        list_date=lifetime.list_date,
        delist_date=lifetime.delist_date,
        list_date_source="authoritative",
        delist_date_source="authoritative",
        st_status="normal",
        st_known=True,
        adjustment="pit",
    ))
    assert after.eligibility == "ineligible"
    assert DELISTED in after.reasons
    before = gate.evaluate(SymbolDaySnapshot(
        symbol="000666.SZ",
        trade_date=date(1998, 12, 1),
        raw_open=1.0, raw_high=1.0, raw_low=1.0, raw_close=1.0, volume=1.0,
        list_date=lifetime.list_date,
        delist_date=lifetime.delist_date,
        list_date_source="authoritative",
        delist_date_source="authoritative",
        st_status="normal",
        st_known=True,
        adjustment="pit",
    ))
    assert NOT_LISTED in before.reasons


def test_raw_ohlc_mapping_from_daily_not_qfq():
    daily = pl.DataFrame({
        "ts_code": ["600000.SH"],
        "trade_date": ["20190103"],
        "open": [10.0],
        "high": [10.5],
        "low": [9.9],
        "close": [10.2],
        "vol": [12345.0],
        "amount": [1.0],
    })
    raw = daily_to_raw_ohlcv(daily)
    assert raw["raw_close"][0] == 10.2
    assert raw["close"][0] == 10.2
    assert raw["volume"][0] == 12345.0
    assert raw["date"][0] == date(2019, 1, 3)


def test_missing_raw_does_not_fallback_to_adj():
    lifetime = lifetime_from_stock_basic({
        "ts_code": "600000.SH",
        "list_status": "L",
        "list_date": "19991110",
        "market": "主板",
    })
    daily = pl.DataFrame({
        "ts_code": ["600000.SH"],
        "trade_date": ["20190103"],
        "open": [None],
        "high": [None],
        "low": [None],
        "close": [None],
        "vol": [1000.0],
        "amount": [1.0],
    })
    snaps = build_snapshots(
        symbol="600000.SH",
        lifetime=lifetime,
        expected=[date(2019, 1, 3)],
        daily=daily,
        st_rows=pl.DataFrame(),
        st_query_ok=True,
        st_coverage_complete=True,
        study_end=date(2019, 3, 29),
        adj_by_date={date(2019, 1, 3): 1.5},
    )
    assert snaps[0].raw_close is None
    verdict = DataReadinessGate().evaluate(snaps[0])
    assert MISSING_RAW_OHLC in verdict.reasons
    assert verdict.eligibility == "ineligible"


def test_stk_limit_mapping_prefers_actual_over_derived():
    matched, mismatch = compare_limits(
        symbol="600000.SH",
        trade_date=date(2019, 1, 3),
        board="main",
        st_status="normal",
        pre_close=10.0,
        actual_up=11.0,
        actual_down=9.0,
    )
    assert matched is True
    assert mismatch is None
    matched, mismatch = compare_limits(
        symbol="600000.SH",
        trade_date=date(2019, 1, 3),
        board="main",
        st_status="ST",
        pre_close=10.0,
        actual_up=11.0,
        actual_down=9.0,
    )
    assert matched is False
    assert mismatch is not None
    assert mismatch.expected_up == 10.5
    assert mismatch.actual_up == 11.0
    assert mismatch.classification == "ST_STATUS_CONFLICT"


def test_suspension_mapping_does_not_treat_missing_bar_as_delist():
    expected = [("600000.SH", date(2019, 1, 3)), ("600000.SH", date(2019, 1, 4))]
    stats = suspension_stats(
        expected=expected,
        bars={("600000.SH", date(2019, 1, 4)): {"volume": 0.0}},
        suspend_dates={("600000.SH", date(2019, 1, 3))},
    )
    assert stats.daily_missing == 1
    assert stats.volume_zero == 1
    assert stats.suspend_d == 1
    assert stats.missing_and_suspend == 1
    lifetime = lifetime_from_stock_basic({
        "ts_code": "600000.SH",
        "list_status": "L",
        "list_date": "19991110",
    })
    assert lifetime.delist_date is None
    assert lifetime.status != "delisted"


def test_adj_factor_pit_poison_future_event_does_not_change_cutoff():
    ohlcv = pl.DataFrame({
        "symbol": ["600000.SH"] * 3,
        "date": [date(2019, 1, 2), date(2019, 1, 3), date(2019, 1, 4)],
        "open": [10.0, 10.0, 10.0],
        "high": [10.0, 10.0, 10.0],
        "low": [10.0, 10.0, 10.0],
        "close": [10.0, 10.0, 10.0],
        "raw_close": [10.0, 10.0, 10.0],
        "volume": [1000.0] * 3,
    })
    cumulative = pl.DataFrame({
        "ts_code": ["600000.SH", "600000.SH"],
        "trade_date": ["20190102", "20190104"],
        "adj_factor": [1.0, 2.0],
    })
    events = adj_factor_events(cumulative)
    result = pit_poison_test(
        ohlcv,
        events,
        symbols=["600000.SH"],
        cutoff=date(2019, 1, 3),
        later=date(2019, 1, 4),
    )
    assert result["pit_stable"] is True
    assert result["poison_visible"] is True
    assert result["verdict"] == "PASS"
    assert result["pass"] is True


def test_duplicate_bars_are_ineligible():
    lifetime = lifetime_from_stock_basic({
        "ts_code": "600000.SH",
        "list_status": "L",
        "list_date": "19991110",
    })
    daily = pl.DataFrame({
        "ts_code": ["600000.SH", "600000.SH"],
        "trade_date": ["20190103", "20190103"],
        "open": [10.0, 10.1],
        "high": [10.2, 10.3],
        "low": [9.9, 9.8],
        "close": [10.0, 10.1],
        "vol": [100.0, 100.0],
        "amount": [1.0, 1.0],
    })
    snaps = build_snapshots(
        symbol="600000.SH",
        lifetime=lifetime,
        expected=[date(2019, 1, 3)],
        daily=daily,
        st_rows=pl.DataFrame(),
        st_query_ok=True,
        st_coverage_complete=True,
        study_end=date(2019, 1, 3),
        adj_by_date={date(2019, 1, 3): 1.0},
    )
    assert snaps[0].duplicate is True
    verdict = DataReadinessGate().evaluate(snaps[0])
    assert DUPLICATE_BAR in verdict.reasons


def test_api_retry_then_failure():
    calls = {"n": 0}

    def transport(_payload: dict) -> dict:
        calls["n"] += 1
        raise httpx.TimeoutException("timeout")

    client = TushareClient(transport=transport, min_interval=0, max_attempts=3)
    with pytest.raises(TushareRequestError, match="TimeoutException"):
        client.query("daily", {"ts_code": "600000.SH"})
    assert calls["n"] == 3
    assert client.failure_counts()["timeouts"] == 1
    assert client.records[-1].ok is False


def test_cache_reuse_does_not_recall_api(tmp_path: Path):
    calls = {"n": 0}

    def transport(payload: dict) -> dict:
        calls["n"] += 1
        return _ok(
            ["ts_code", "trade_date", "close"],
            [["600000.SH", "20190103", 10.2]],
        )

    cache = ResearchCache(tmp_path)
    client = TushareClient(transport=transport, min_interval=0)
    params = {"ts_code": "600000.SH", "start_date": "20190101"}
    first = cache.load_or_query(client.query, "daily", params, "ts_code,trade_date,close")
    second = cache.load_or_query(client.query, "daily", params, "ts_code,trade_date,close")
    assert first.height == 1
    assert second.height == 1
    assert calls["n"] == 1
    key = cache_key("daily", params, "ts_code,trade_date,close")
    assert cache.raw_path(key).exists()
    meta = cache.meta_path(key).read_text(encoding="utf-8")
    assert "token" not in meta.lower()


def test_expected_day_denominator_keeps_missing_bars():
    lifetime = lifetime_from_stock_basic({
        "ts_code": "600000.SH",
        "list_status": "L",
        "list_date": "19991110",
    })
    trading = [date(2019, 1, 2), date(2019, 1, 3), date(2019, 1, 4)]
    expected = expected_days(
        trading,
        list_date=lifetime.list_date,
        delist_date=None,
        study_start=date(2019, 1, 2),
        study_end=date(2019, 1, 4),
    )
    daily = pl.DataFrame({
        "ts_code": ["600000.SH"],
        "trade_date": ["20190103"],
        "open": [10.0],
        "high": [10.0],
        "low": [10.0],
        "close": [10.0],
        "vol": [100.0],
        "amount": [1.0],
    })
    snaps = build_snapshots(
        symbol="600000.SH",
        lifetime=lifetime,
        expected=expected,
        daily=daily,
        st_rows=pl.DataFrame(),
        st_query_ok=True,
        st_coverage_complete=True,
        study_end=date(2019, 1, 4),
        adj_by_date={day: 1.0 for day in expected},
    )
    present = {("600000.SH", date(2019, 1, 3))}
    _verdicts, tables = evaluate_snapshots(
        snaps,
        present_dates=present,
        boards={"600000.SH": "main"},
        listing={"600000.SH": "listed"},
        categories={"600000.SH": ("A_main_listed",)},
    )
    assert tables.expected_symbol_days == 3
    assert tables.present_symbol_days == 1
    assert tables.eligible_symbol_days == 1
    assert tables.expected_eligible_pct < tables.observed_eligible_pct


def test_main_board_unknown_st_blocks_gate():
    snap = SymbolDaySnapshot(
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
    verdict = DataReadinessGate().evaluate(snap)
    assert UNKNOWN_ST_STATUS in verdict.reasons
    assert verdict.eligibility == "ineligible"


def test_cache_key_does_not_include_token():
    with_token = cache_key("daily", {"ts_code": "600000.SH", "token": "SECRET"}, "")
    without = cache_key("daily", {"ts_code": "600000.SH"}, "")
    assert with_token == without


def test_universe_from_tushare_lifetime_includes_delisted():
    lifetime = lifetime_from_stock_basic({
        "ts_code": "000666.SZ",
        "list_status": "D",
        "list_date": "19990104",
        "delist_date": "20200701",
    })
    universe = HistoricalUniverse.from_lifetimes([lifetime], includes_delisted=True)
    assert universe.contains("000666.SZ", date(2020, 6, 30))
    assert not universe.contains("000666.SZ", date(2020, 7, 1))

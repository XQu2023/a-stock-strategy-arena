"""Formal research start 2017-01-01. Scope change, not denominator laundering."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from app.research import gate as gate_mod
from app.research.gate import (
    BLOCKING_REASONS,
    UNKNOWN_ST_STATUS,
    DataReadinessGate,
    SymbolDaySnapshot,
)
from app.research.tushare import runner as runner_mod
from app.research.tushare.cache import ResearchCache, cache_key, default_cache_root
from app.research.tushare.client import TushareClient, TushareRequestError
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.fetch import CAL_FIELDS, DAILY_FIELDS, ST_FIELDS, TushareFetcher
from app.research.tushare.mapping import (
    RESEARCH_START_DATE,
    STOCK_ST_HISTORY_START,
    STUDY_START,
    UNSUPPORTED_LIMITED_HISTORICAL_ZONE,
    UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START,
    archive_fetch_start,
    research_boundary,
    resolve_st_status,
    sample_audit_stem,
    stage_audit_stem,
    summary_audit_stem,
)
from app.research.tushare.normalize import expected_days
from app.research.tushare.runner import STAGE_A_START, study_window
from app.research.tushare.sample import STAGE_QUOTAS

# Phase 2.1.8 Fresh Stage B denominator. Do not rewrite that audit.
OLD_SCOPE_START = date(2016, 1, 1)
OLD_SCOPE_END = date(2026, 8, 18)
NEW_SCOPE_END = date(2026, 8, 18)

FROZEN_STAGE_B_QUOTAS = {
    "E_delisted": 10, "C_hist_star_st": 8, "B_hist_st": 8, "D_cap_off": 6,
    "H_bj": 6, "I_suspend": 6, "J_multi_adj": 8, "G_star": 8, "F_chinext": 10,
    "K_ipo_after_2016": 10, "L_old_listed": 10, "A_main_listed": 10,
}

FROZEN_ANOMALY_DAYS = frozenset({
    date(2017, 1, 17),
    date(2017, 6, 23),
    date(2019, 4, 1),
    date(2019, 10, 24),
    date(2019, 11, 4),
    date(2019, 11, 28),
    date(2020, 1, 2),
    date(2020, 2, 20),
    date(2020, 2, 25),
    date(2020, 3, 16),
    date(2020, 4, 23),
    date(2020, 6, 18),
    date(2020, 7, 8),
    date(2020, 7, 20),
    date(2020, 8, 3),
    date(2020, 8, 4),
    date(2020, 8, 24),
    date(2020, 11, 20),
    date(2021, 1, 29),
    date(2021, 3, 16),
})


def _deny(_payload: dict) -> dict:
    raise TushareRequestError("cache-only: live API denied")


def test_formal_research_start_is_2017_01_01():
    assert date(2017, 1, 1) == RESEARCH_START_DATE
    assert STUDY_START == RESEARCH_START_DATE
    assert STOCK_ST_HISTORY_START == RESEARCH_START_DATE
    assert date(2016, 1, 1) == UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START
    assert UNSUPPORTED_LIMITED_HISTORICAL_ZONE == "UNSUPPORTED_LIMITED_HISTORICAL_ZONE"


def test_stage_b_and_c_share_formal_research_start():
    trading = [date(2016, 1, 4), date(2017, 1, 3), date(2026, 8, 18)]
    start_b, end_b = study_window("B", trading)
    start_c, end_c = study_window("C", trading)
    start_a, _end_a = study_window("A", trading)
    assert start_b == RESEARCH_START_DATE
    assert start_c == RESEARCH_START_DATE
    assert start_a == STAGE_A_START
    assert end_b == date(2026, 8, 18)
    assert end_c == date(2026, 8, 18)


def test_stage_b_expected_days_exclude_2016():
    days = expected_days(
        [date(2016, 12, 30), date(2017, 1, 3), date(2017, 1, 4)],
        list_date=date(2000, 1, 1),
        delist_date=None,
        study_start=RESEARCH_START_DATE,
        study_end=date(2017, 1, 4),
    )
    assert date(2016, 12, 30) not in days
    assert all(day >= RESEARCH_START_DATE for day in days)
    assert days == [date(2017, 1, 3), date(2017, 1, 4)]


def test_denominator_scope_change_is_explicit_not_laundering():
    old_scope = (OLD_SCOPE_START, OLD_SCOPE_END)
    new_scope = (RESEARCH_START_DATE, NEW_SCOPE_END)
    assert old_scope == (date(2016, 1, 1), date(2026, 8, 18))
    assert new_scope == (date(2017, 1, 1), date(2026, 8, 18))
    assert old_scope[0] < new_scope[0]
    assert old_scope[1] == new_scope[1]
    meta = research_boundary(window_start=RESEARCH_START_DATE, window_end=NEW_SCOPE_END)
    assert meta["year_2016_is_unsupported_limited_historical_zone"] is True
    assert meta["year_2016_not_deleted"] is True
    assert meta["year_2016_not_filled_normal"] is True
    legacy = default_cache_root() / "audit" / "stage_B.json"
    if legacy.exists():
        payload = json.loads(legacy.read_text(encoding="utf-8"))
        assert payload["start"] == "2016-01-01"
        assert payload["end"] == "2026-08-18"
        assert payload["reason_counts"]["UNKNOWN_ST_STATUS"] == 15089


def test_boundary_audit_names_do_not_clobber_legacy_stage_b():
    assert stage_audit_stem("B", RESEARCH_START_DATE) == "stage_B_2017_boundary"
    assert stage_audit_stem("C", RESEARCH_START_DATE) == "stage_C_2017_boundary"
    assert stage_audit_stem("A", STAGE_A_START) == "stage_A"
    assert sample_audit_stem("B", RESEARCH_START_DATE) == "sample_B_2017_boundary"
    assert summary_audit_stem("B", RESEARCH_START_DATE) == "summary_B_2017_boundary"
    runner_src = Path(runner_mod.__file__).read_text(encoding="utf-8")
    assert "stage_audit_stem" in runner_src
    assert 'write_audit(f"stage_{stage}"' not in runner_src


def test_2016_is_not_reinterpreted_as_normal():
    status, known, provenance = resolve_st_status(
        trade_date=date(2016, 6, 1),
        query_ok=True,
        coverage_complete=True,
        coverage_start=RESEARCH_START_DATE,
        coverage_end=date(2026, 8, 18),
        row_kind=None,
    )
    assert status == "unknown"
    assert known is False
    assert provenance == "unknown"


def test_2016_cache_span_is_still_readable(tmp_path: Path):
    cache = ResearchCache(tmp_path)
    params = {
        "ts_code": "600000.SH",
        "start_date": "20160101",
        "end_date": "20260818",
    }
    frame = pl.DataFrame({
        "ts_code": ["600000.SH"],
        "trade_date": ["20160104"],
        "open": [10.0],
        "high": [10.1],
        "low": [9.9],
        "close": [10.0],
        "vol": [100.0],
        "amount": [1.0],
    })
    key = cache_key("daily", params, DAILY_FIELDS)
    cache.store_raw(key, frame, api_name="daily", params=params, fields=DAILY_FIELDS)
    loaded = cache.load_raw(key)
    assert loaded is not None
    assert loaded.height == 1
    assert archive_fetch_start("B", RESEARCH_START_DATE) == UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START
    assert archive_fetch_start("C", RESEARCH_START_DATE) == UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START
    assert archive_fetch_start("A", STAGE_A_START) == STAGE_A_START


def test_local_2016_stock_st_cache_still_readable():
    root = default_cache_root()
    key = cache_key("stock_st", {"trade_date": "20160104"}, ST_FIELDS)
    path = root / "raw" / f"{key}.parquet"
    if not path.exists():
        pytest.skip("local 2016 stock_st cache not present")
    frame = pl.read_parquet(path)
    assert frame.height >= 0


def test_open_trading_days_reuse_2016_archive_calendar(tmp_path: Path):
    cache = ResearchCache(tmp_path)
    archive = {
        "exchange": "SSE",
        "start_date": "20160101",
        "end_date": "20170104",
    }
    frame = pl.DataFrame({
        "exchange": ["SSE", "SSE"],
        "cal_date": ["20160104", "20170103"],
        "is_open": [1, 1],
        "pretrade_date": ["20151231", "20161230"],
    })
    cache.store_raw(
        cache_key("trade_cal", archive, CAL_FIELDS),
        frame,
        api_name="trade_cal",
        params=archive,
        fields=CAL_FIELDS,
    )
    client = TushareClient(transport=_deny, min_interval=0, max_attempts=1)
    fetcher = TushareFetcher(client, cache)
    days, ok = fetcher._open_trading_days(date(2017, 1, 1), date(2017, 1, 4))
    assert ok is True
    assert days == [date(2017, 1, 3)]


def test_frozen_anomaly_days_still_unknown():
    assert FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS == FROZEN_ANOMALY_DAYS
    assert len(FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS) == 20
    gate = DataReadinessGate()
    for day in sorted(FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS):
        verdict = gate.evaluate(SymbolDaySnapshot(
            symbol="600000.SH",
            trade_date=day,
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


def test_sample_quota_was_not_relaxed():
    assert STAGE_QUOTAS["B"] == FROZEN_STAGE_B_QUOTAS
    assert sum(STAGE_QUOTAS["B"].values()) == 100
    assert STAGE_QUOTAS["C"]["B_hist_st"] == 45
    assert STAGE_QUOTAS["C"]["A_main_listed"] == 70


def test_gate_rules_were_not_changed_for_research_boundary():
    source = Path(gate_mod.__file__).read_text(encoding="utf-8")
    assert "RESEARCH_START_DATE" not in source
    assert "STUDY_START" not in source
    assert UNKNOWN_ST_STATUS in BLOCKING_REASONS
    assert frozenset({
        "MISSING_RAW_OHLC",
        "MISSING_VOLUME",
        "UNKNOWN_LIFECYCLE",
        "UNKNOWN_ST_STATUS",
        "FUTURE_ADJUSTMENT_RISK",
        "MISSING_ADJUSTMENT",
        "INVALID_OHLC",
        "DUPLICATE_BAR",
        "NOT_LISTED",
        "DELISTED",
    }) == BLOCKING_REASONS


def test_strategy_was_not_changed_for_research_boundary():
    from app.backtest import strategy as backtest_strategy
    from app.strategy import engine as strategy_engine

    for module in (backtest_strategy, strategy_engine):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "RESEARCH_START_DATE" not in source
        assert "STUDY_START" not in source
        assert "UNSUPPORTED_LIMITED_HISTORICAL_ZONE" not in source

"""Streaming full-fill audit tests. No live token, no 5886 download."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from app.research.tushare.cache import ResearchCache
from app.research.tushare.dynamic_universe import members_from_stock_basic
from app.research.tushare.full_market_fill import FullMarketCacheFillPlan
from app.research.tushare.full_market_fill_audit import (
    gap_attribution,
    inventory_from_plan,
    pick_pressure_sample,
    stream_daily_basic_market_cap,
    stream_daily_coverage,
)


def _members():
    frame = pl.DataFrame([
        {
            "ts_code": "600000.SH", "symbol": "600000", "name": "浦发", "market": "主板",
            "exchange": "", "list_status": "L", "list_date": "19991110", "delist_date": None,
        },
        {
            "ts_code": "002018.SZ", "symbol": "002018", "name": "华信退", "market": "主板",
            "exchange": "", "list_status": "D", "list_date": "20040713", "delist_date": "20191101",
        },
    ])
    return members_from_stock_basic(frame)


def _days():
    return [date(2017, 1, 3), date(2018, 5, 2), date(2019, 10, 31)]


def test_inventory_counts_complete_without_concat(tmp_path: Path):
    cache = ResearchCache(tmp_path)
    plan = FullMarketCacheFillPlan.build(_members(), _days(), cache, apis=("daily",))

    def query(_api, params, _fields):
        return pl.DataFrame({"ts_code": [params["ts_code"]], "trade_date": ["20170103"], "close": [10.0], "amount": [1.0]})

    plan.run_until_interrupt(query)
    inv = inventory_from_plan(plan)
    assert inv["by_api"]["daily"]["complete_symbols"] == 2
    assert inv["by_api"]["daily"]["missing_symbols"] == 0


def test_coverage_streams_one_symbol_and_tracks_later_delisted(tmp_path: Path):
    cache = ResearchCache(tmp_path)
    plan = FullMarketCacheFillPlan.build(_members(), _days(), cache, apis=("daily",))

    def query(_api, params, _fields):
        return pl.DataFrame({
            "ts_code": [params["ts_code"], params["ts_code"]],
            "trade_date": ["20170103", "20180502"],
            "close": [10.0, 11.0],
            "amount": [100.0, 110.0],
        })

    plan.run_until_interrupt(query)
    cov = stream_daily_coverage(plan)
    assert cov["present_symbol_days"] > 0
    assert cov["later_delisted"]["present"] > 0
    assert cov["cache_missing_symbols"] == 0


def test_market_cap_uses_same_day_fields(tmp_path: Path):
    cache = ResearchCache(tmp_path)
    plan = FullMarketCacheFillPlan.build(_members()[:1], _days(), cache, apis=("daily_basic",))

    def query(_api, params, _fields):
        return pl.DataFrame({
            "ts_code": [params["ts_code"]],
            "trade_date": ["20170103"],
            "close": [10.0],
            "total_share": [100.0],
            "float_share": [80.0],
            "total_mv": [1000.0],
            "circ_mv": [800.0],
        })

    plan.run_until_interrupt(query)
    caps = stream_daily_basic_market_cap(plan)
    assert caps["use_today_shares_times_history_price"] is False
    assert caps["mv_non_null"] == 1
    assert caps["halt_semantics"] == "NO_ROW"


def test_pressure_sample_includes_later_delisted():
    sample = pick_pressure_sample(_members(), limit=8)
    assert "002018.SZ" in sample


def test_gap_attribution_does_not_normalize_unknown():
    gaps = gap_attribution(
        {"cache_missing_symbols": 3, "lifecycle_not_applicable_symbols": 1},
        {"by_api": {"daily": {"failed_symbols": 2, "incomplete_symbols": 4}}},
    )
    assert gaps["CACHE_MISSING"] == 3
    assert gaps["UNKNOWN"] == 4
    assert "NORMAL" not in str(gaps["UNKNOWN"])

"""Phase 3.2.3 final-validation unit tests. Cache-only fixtures. No 5886 scan."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from app.research.tushare.cache import ResearchCache, cache_key
from app.research.tushare.dynamic_universe import members_from_stock_basic
from app.research.tushare.fetch import DAILY_FIELDS
from app.research.tushare.full_market_fill import (
    FETCH_END,
    FETCH_START,
    FullMarketCacheFillPlan,
    universe_fingerprint,
)
from app.research.tushare.full_market_final_validation import (
    FROZEN_UNIVERSE_SHA,
    GATE_C_LISTED_MIN,
    GATE_C_NINE,
    GATE_C_NON_HALT_MAX,
    GATE_C_UNEXPLAINED_MIN,
    _dates_from_frame,
    apply_forensic_attribution,
    crosscheck_tasks_on_disk,
    gate_c_material_hole,
    look_ahead_audit,
    pick_final_pressure,
    replay_limit_row,
)
from app.research.tushare.mapping import yyyymmdd


def test_look_ahead_audit_finds_no_future_shift():
    payload = look_ahead_audit()
    assert payload["count"] == 0
    assert payload["lagged_return_uses_past_only"] is True


def test_replay_limit_row_preserves_sentinel_pair():
    out = replay_limit_row(99999.99, 0.0)
    assert out["is_sentinel"] is True
    assert out["semantic"] == "unbounded"
    ordinary = replay_limit_row(11.0, 9.0)
    assert ordinary["is_sentinel"] is False
    assert ordinary["semantic"] == "ordinary"


def test_dates_from_frame_parses_tushare_and_iso():
    frame = pl.DataFrame({"trade_date": ["20170103", "2017-01-04"]})
    days = _dates_from_frame(frame)
    assert date(2017, 1, 3) in days
    assert date(2017, 1, 4) in days


def test_frozen_universe_sha_constant():
    assert len(FROZEN_UNIVERSE_SHA) == 64


def test_cache_key_for_fill_task_is_stable(tmp_path: Path):
    params = {
        "ts_code": "600000.SH",
        "start_date": yyyymmdd(FETCH_START),
        "end_date": yyyymmdd(FETCH_END),
    }
    first = cache_key("daily", params, DAILY_FIELDS)
    second = cache_key("daily", params, DAILY_FIELDS)
    assert first == second
    cache = ResearchCache(tmp_path)
    assert not cache.raw_path(first).exists()


def test_universe_fingerprint_changes_if_delist_changes():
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
    members = members_from_stock_basic(frame)
    sha = universe_fingerprint(members)
    mutated = pl.DataFrame([
        {
            "ts_code": "600000.SH", "symbol": "600000", "name": "浦发", "market": "主板",
            "exchange": "", "list_status": "L", "list_date": "19991110", "delist_date": None,
        },
    ])
    assert universe_fingerprint(members_from_stock_basic(mutated)) != sha


def test_crosscheck_ignores_not_applicable_missing_parquet(tmp_path: Path):
    frame = pl.DataFrame([{
        "ts_code": "600001.SH", "symbol": "600001", "name": "退市早", "market": "主板",
        "exchange": "", "list_status": "D", "list_date": "19990101", "delist_date": "20160101",
    }])
    members = members_from_stock_basic(frame)
    cache = ResearchCache(tmp_path)
    plan = FullMarketCacheFillPlan.build(members, [date(2017, 1, 3)], cache)
    plan.state["complete"] = {
        task.task_id: {"rows": 0, "complete": True} for task in plan.tasks
    }
    out = crosscheck_tasks_on_disk(plan)
    assert out["planned_tasks"] >= 1
    assert out["cache_missing_tasks"] == 0
    assert all(task.expected_days == 0 or cache.raw_path(task.cache_id).exists() for task in plan.tasks)


def test_pick_final_pressure_excludes_stage_c_sample():
    frame = pl.DataFrame([
        {
            "ts_code": f"{i:06d}.SZ", "symbol": f"{i:06d}", "name": "ST测" if i == 2 else "测",
            "market": "主板", "exchange": "", "list_status": "L",
            "list_date": "19990101", "delist_date": None,
        }
        for i in range(1, 40)
    ])
    members = members_from_stock_basic(frame)
    old = {members[0].symbol, members[1].symbol}
    picked = pick_final_pressure(members, old, limit=10)
    assert picked
    assert set(picked).isdisjoint(old)
    assert len(picked) == 10


def test_gate_c_thresholds_unchanged_and_unknown_stays_fail_closed():
    assert GATE_C_LISTED_MIN == 60
    assert GATE_C_UNEXPLAINED_MIN == 60
    assert GATE_C_NON_HALT_MAX == 50.0
    nine = [
        {
            "symbol": symbol,
            "listed_days": 61,
            "unexplained_missing": 61,
            "non_halt_coverage_pct": 10.0,
        }
        for symbol in GATE_C_NINE
    ]
    nine[GATE_C_NINE.index("002260.SZ")].update({
        "listed_days": 1324,
        "unexplained_missing": 721,
        "non_halt_coverage_pct": 20.32,
    })
    assert gate_c_material_hole(nine) is True
    forensic = {
        "live_recheck_executed": True,
        "symbols": [
            {"symbol": symbol, "remaining_unexplained_after": 0, "non_halt_coverage_after": 100.0}
            for symbol in GATE_C_NINE
        ],
        "reconciliation": {
            "CONFIRMED_FULL_HALT": 3175,
            "SPECIAL_SUSPENSION": 82,
            "DELISTING_PROCESS": 10,
            "PROVIDER_DAILY_GAP": 0,
            "LIFECYCLE": 0,
            "DATA_CONFLICT": 0,
            "UNKNOWN": 1,
        },
        "survivorship_risk": "SURVIVORSHIP_RISK_ACCEPTABLE",
        "adjusted_legitimate_status_coverage": 92.1631,
    }
    forensic["symbols"][GATE_C_NINE.index("000033.SZ")] = {
        "symbol": "000033.SZ",
        "remaining_unexplained_after": 1,
        "non_halt_coverage_after": 96.77,
    }
    out = apply_forensic_attribution(nine, forensic)
    assert out["applied"] is True
    assert out["nine_retained_in_rows"] is True
    assert out["unknown_remaining"] == 1
    assert out["unknown_fail_closed"] is True
    assert out["unknown_mapped_to_normal"] is False
    assert out["provider_daily_gap"] == 0
    assert out["data_conflict"] == 0
    assert out["material_unexplained_hole"] is False
    remaining_033 = next(row for row in out["adjusted_rows"] if row["symbol"] == "000033.SZ")
    assert remaining_033["unexplained_missing"] == 1
    closed = apply_forensic_attribution(nine, None)
    assert closed["applied"] is False
    assert closed["material_unexplained_hole"] is True
    assert closed["unknown_fail_closed"] is True
"""Phase 3.2.1 full-market fill pipeline tests. No live token, no 5886 download."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from app.research.tushare.cache import ResearchCache
from app.research.tushare.client import TushareRequestError, sanitize
from app.research.tushare.dynamic_universe import members_from_stock_basic
from app.research.tushare.fetch import DAILY_BASIC_FIELDS, DAILY_FIELDS, TushareFetcher
from app.research.tushare.full_market_fill import (
    MEMORY_GROWTH_LEAK,
    DailyBasicExpectedSemantics,
    FillRunConfig,
    FullMarketCacheFillPlan,
    build_tasks,
    classify_failure,
    classify_fetch_result,
    fill_confirmed,
    looks_like_cap_hit,
    market_cap_from_daily_basic_row,
    pagination_actually_supported,
    pit_daily_basic_row,
    reject_current_share_backfill,
    token_payload_is_redacted,
    universe_fingerprint,
)
from app.research.tushare.full_market_probe import main as probe_main
from app.research.tushare.mapping import NumericFieldError, typed_daily_basic_frame


def _members() -> list:
    frame = pl.DataFrame([
        {
            "ts_code": "600000.SH", "symbol": "600000", "name": "浦发", "market": "主板",
            "exchange": "", "list_status": "L", "list_date": "19991110", "delist_date": None,
        },
        {
            "ts_code": "002018.SZ", "symbol": "002018", "name": "华信退", "market": "主板",
            "exchange": "", "list_status": "D", "list_date": "20040713", "delist_date": "20191101",
        },
        {
            "ts_code": "002878.SZ", "symbol": "002878", "name": "元隆雅图", "market": "主板",
            "exchange": "", "list_status": "L", "list_date": "20170606", "delist_date": None,
        },
    ])
    return members_from_stock_basic(frame)


def _days() -> list[date]:
    return [
        date(2017, 1, 3), date(2017, 6, 6), date(2018, 5, 2),
        date(2019, 10, 31), date(2019, 11, 1), date(2024, 1, 3),
    ]


def test_api_specific_cap_semantics_are_not_copied():
    assert looks_like_cap_hit(5000, api="suspend_d") is True
    assert looks_like_cap_hit(1000, api="stock_st") is True
    assert looks_like_cap_hit(5000, api="daily") is False
    assert looks_like_cap_hit(2581, api="adj_factor") is False
    assert looks_like_cap_hit(5000, api="daily", proven_cap=5000) is True
    assert looks_like_cap_hit(4999, api="stk_limit", proven_cap=5000) is False
    assert looks_like_cap_hit(8000, api="daily_basic") is False


def test_daily_empty_success_is_not_complete_when_expected():
    status, code = classify_fetch_result(api="daily", row_count=0, expected_days=10)
    assert status == "failed"
    assert code == "EMPTY_SUCCESS"


def test_adj_completeness_cap_hit_is_incomplete():
    status, code = classify_fetch_result(
        api="adj_factor", row_count=4000, expected_days=200, proven_cap=4000,
    )
    assert status == "cap_hit"
    assert code == "ROW_CAP_INCOMPLETE"


def test_stk_limit_success_with_rows_is_complete():
    status, code = classify_fetch_result(api="stk_limit", row_count=200, expected_days=200)
    assert status == "complete"
    assert code is None


def test_daily_basic_typing_rejects_non_numeric_mv():
    frame = pl.DataFrame({"ts_code": ["600000.SH"], "trade_date": ["20240103"], "circ_mv": ["bad"]})
    with pytest.raises(NumericFieldError):
        typed_daily_basic_frame(frame)


def test_daily_basic_typing_casts_share_and_mv():
    frame = pl.DataFrame({
        "ts_code": ["600000.SH"],
        "trade_date": ["20240103"],
        "total_share": ["10.5"],
        "float_share": [8],
        "total_mv": [100.0],
        "circ_mv": [80.0],
    })
    typed = typed_daily_basic_frame(frame)
    assert typed["circ_mv"].dtype == pl.Float64
    assert typed["total_share"][0] == 10.5


def test_daily_basic_pit_date_uses_same_day_row():
    frame = pl.DataFrame({
        "ts_code": ["600000.SH", "600000.SH"],
        "trade_date": ["20240103", "20240104"],
        "total_share": [10.0, 20.0],
        "circ_mv": [100.0, 999.0],
    })
    row = pit_daily_basic_row(frame, "600000.SH", date(2024, 1, 3))
    cap = market_cap_from_daily_basic_row(row or {})
    assert cap["total_share"] == 10.0
    assert cap["circ_mv"] == 100.0
    later = pit_daily_basic_row(frame, "600000.SH", date(2024, 1, 4))
    assert (later or {})["total_share"] == 20.0


def test_daily_basic_later_delisted_has_no_expected_after_delist():
    members = _members()
    delisted = next(item for item in members if item.symbol == "002018.SZ")
    tasks = build_tasks([delisted], _days(), apis=("daily_basic",))
    assert tasks
    assert tasks[0].expected_days > 0
    status, _code = classify_fetch_result(
        api="daily_basic", row_count=5, expected_days=tasks[0].expected_days,
    )
    assert status == "complete"
    after = classify_fetch_result(api="daily_basic", row_count=0, expected_days=0)
    assert after == ("not_applicable", "NOT_APPLICABLE")


def test_no_current_share_backfill():
    with pytest.raises(ValueError, match="forbids today share"):
        reject_current_share_backfill()


def test_cache_success_only_when_complete(tmp_path: Path):
    cache = ResearchCache(tmp_path)
    members = _members()[:1]
    plan = FullMarketCacheFillPlan.build(members, _days(), cache, apis=("daily",))
    task = plan.remaining()[0]

    def query(_api, _params, _fields):
        return pl.DataFrame({"ts_code": [task.symbol], "trade_date": ["20170103"], "close": [10.0]})

    assert plan.run_one(task, query) == "complete"
    assert cache.raw_path(task.cache_id).exists()
    meta = (tmp_path / "raw" / f"{task.cache_id}.meta.json").read_text()
    assert "complete" in meta


def test_resume_skips_complete(tmp_path: Path):
    cache = ResearchCache(tmp_path)
    members = _members()[:1]
    plan = FullMarketCacheFillPlan.build(members, _days(), cache, apis=("daily", "adj_factor"))
    calls = {"n": 0}

    def query(_api, params, _fields):
        calls["n"] += 1
        return pl.DataFrame({"ts_code": [params["ts_code"]], "trade_date": ["20170103"], "x": [1.0]})

    first = plan.run_until_interrupt(query, max_tasks=1)
    assert first["complete"] == 1
    before = calls["n"]
    plan.run_until_interrupt(query)
    assert calls["n"] == before + (len(plan.tasks) - 1)


def test_failed_remains_incomplete(tmp_path: Path):
    cache = ResearchCache(tmp_path)
    members = _members()[:1]
    plan = FullMarketCacheFillPlan.build(members, _days(), cache, apis=("daily",))
    task = plan.remaining()[0]

    def query(_api, _params, _fields):
        raise TushareRequestError("daily failed after 1 attempts: boom")

    assert plan.run_one(task, query) == "failed"
    assert not cache.raw_path(task.cache_id).exists()
    assert task.task_id not in (plan.state.get("complete") or {})
    assert task.task_id in (plan.state.get("failed") or {})


def test_cap_hit_remains_incomplete(tmp_path: Path):
    cache = ResearchCache(tmp_path)
    members = _members()[:1]
    plan = FullMarketCacheFillPlan.build(members, _days(), cache, apis=("daily",))
    task = plan.remaining()[0]
    rows = [["600000.SH", "20170103"]] * 100

    def query(_api, _params, _fields):
        return pl.DataFrame({"ts_code": [row[0] for row in rows], "trade_date": [row[1] for row in rows]})

    status = plan.run_one(task, query, proven_caps={"daily": 100})
    assert status == "cap_hit"
    assert not cache.raw_path(task.cache_id).exists()
    assert task.task_id in (plan.state.get("cap_hit") or {})
    assert task not in plan.remaining()


def test_token_redaction_in_fill_metadata():
    payload = {"token": "secret-value", "TUSHARE_TOKEN": "secret-value", "api_name": "daily"}
    assert token_payload_is_redacted(payload)
    cleaned = sanitize(payload)
    assert "token" not in cleaned
    assert "TUSHARE_TOKEN" not in cleaned


def test_interruption_resume(tmp_path: Path):
    cache = ResearchCache(tmp_path)
    plan = FullMarketCacheFillPlan.build(_members()[:2], _days(), cache, apis=("daily",))

    def query(_api, params, _fields):
        return pl.DataFrame({"ts_code": [params["ts_code"]], "trade_date": ["20170103"]})

    plan.run_until_interrupt(query, interrupt_after=1)
    assert plan.state.get("interrupted") is True
    assert len(plan.state.get("complete") or {}) == 1
    plan2 = FullMarketCacheFillPlan.build(_members()[:2], _days(), cache, apis=("daily",))
    assert len(plan2.remaining()) == 1
    plan2.run_until_interrupt(query)
    assert plan2.counts()["complete"] == 2


def test_plan_is_deterministic():
    first = [task.task_id for task in build_tasks(_members(), _days())]
    second = [task.task_id for task in build_tasks(_members(), _days())]
    assert first == second
    assert first[0].startswith("daily:")


def test_pagination_not_assumed_when_offset_ignored():
    page = [["600000.SH", "20240102"]] * 100
    assert pagination_actually_supported(page, page, limit=100) is False
    page2 = [["600000.SH", "20240603"]] * 100
    assert pagination_actually_supported(page, page2, limit=100) is True


def test_failure_codes():
    assert classify_failure("no privilege", http_status=403) == "API_DENIED"
    assert classify_failure("tushare_code_40203: limit", http_status=None) == "RATE_LIMIT"
    assert classify_failure("http_502: HTTPStatusError", http_status=502) == "HTTP_RETRY_EXHAUSTED"


def test_full_fill_guard(tmp_path: Path):
    plan = FullMarketCacheFillPlan.build(_members()[:1], _days(), ResearchCache(tmp_path), apis=("daily",))
    with pytest.raises(RuntimeError, match="FULL_MARKET_FILL_CONFIRM"):
        plan.execute_full_fill()


def test_execute_full_fill_with_confirm_is_sequential(tmp_path: Path):
    cache = ResearchCache(tmp_path)
    plan = FullMarketCacheFillPlan.build(_members()[:2], _days(), cache, apis=("daily",))
    order: list[str] = []

    def query(_api, params, _fields):
        order.append(params["ts_code"])
        return pl.DataFrame({"ts_code": [params["ts_code"]], "trade_date": ["20170103"], "close": [10.0]})

    counts = plan.execute_full_fill(query, confirm="YES")
    assert counts["complete"] == 2
    assert order[0] == "002018.SZ"
    assert len(order) == 2


def test_later_delisted_tasks_sort_before_listed():
    ids = [task.task_id for task in build_tasks(_members(), _days(), apis=("daily",))]
    delisted = [tid for tid in ids if "002018.SZ" in tid]
    listed = [tid for tid in ids if "600000.SH" in tid]
    assert delisted
    assert listed
    assert ids.index(delisted[0]) < ids.index(listed[0])


def test_universe_fingerprint_is_deterministic():
    first = universe_fingerprint(_members())
    second = universe_fingerprint(_members())
    assert first == second
    assert len(first) == 64


def test_daily_basic_halt_semantics_are_no_row_not_ohlc():
    spec = DailyBasicExpectedSemantics()
    assert spec.independent_of_daily_ohlc is True
    assert spec.suspend_day_has_row == "NO"
    assert spec.halt_day_semantics == "NO_ROW"
    assert spec.use_today_shares_times_history_price is False


def test_not_applicable_skips_live_query(tmp_path: Path):
    cache = ResearchCache(tmp_path)
    ipo = [item for item in _members() if item.symbol == "002878.SZ"]
    plan = FullMarketCacheFillPlan.build(ipo, [date(2017, 1, 3)], cache, apis=("daily_basic",))
    calls = {"n": 0}

    def query(_api, _params, _fields):
        calls["n"] += 1
        return pl.DataFrame()

    task = plan.remaining()[0]
    assert task.expected_days == 0
    assert plan.run_one(task, query) == "not_applicable"
    assert calls["n"] == 0


def test_memory_growth_leak_stops(tmp_path: Path):
    rss = {"n": 80.0}

    def fake_rss() -> float:
        rss["n"] += 8.0
        return rss["n"]

    cache = ResearchCache(tmp_path)
    plan = FullMarketCacheFillPlan.build(_members(), _days(), cache, apis=("daily", "adj_factor"))

    def query(_api, params, _fields):
        return pl.DataFrame({"ts_code": [params["ts_code"]], "trade_date": ["20170103"], "x": [1.0]})

    cfg = FillRunConfig(
        rss_check_every=1,
        leak_mb_per_100_live=10.0,
        gc_every=1,
        summary_every_symbols=10_000,
        checkpoint_every_symbols=10_000,
    )
    plan.execute_full_fill(query, confirm="YES", config=cfg, rss_fn=fake_rss)
    assert plan.run_stats["verdict"] == MEMORY_GROWTH_LEAK
    assert plan.state.get("memory_growth_leak") is True


def test_progress_payload_is_counts_only(tmp_path: Path):
    plan = FullMarketCacheFillPlan.build(_members()[:1], _days(), ResearchCache(tmp_path), apis=("daily",))
    payload = plan.progress_payload(elapsed_s=1.0, rss_mb=100.0)
    blob = str(payload)
    assert "DataFrame" not in blob
    assert payload["kind"] == "full_market_fill_progress"
    assert "later_delisted_total" in payload


def test_fill_confirmed_reads_yes_only(monkeypatch):
    monkeypatch.delenv("FULL_MARKET_FILL_CONFIRM", raising=False)
    assert fill_confirmed() is False
    assert fill_confirmed("YES") is True
    monkeypatch.setenv("FULL_MARKET_FILL_CONFIRM", "YES")
    assert fill_confirmed() is True


def test_probe_without_token_is_token_missing(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("TUSHARE_TOKEN", raising=False)
    monkeypatch.setattr(
        "app.research.tushare.full_market_probe.ResearchCache.default",
        lambda: ResearchCache(tmp_path),
    )
    assert probe_main() == 2
    audit = (tmp_path / "audit" / "full_market_fill_probe.json").read_text()
    assert "TOKEN_MISSING" in audit


def test_fetcher_exposes_daily_basic_without_using_it_as_ohlc_denominator():
    assert "circ_mv" in DAILY_BASIC_FIELDS
    assert "total_mv" in DAILY_BASIC_FIELDS
    assert "total_share" in DAILY_BASIC_FIELDS
    assert hasattr(TushareFetcher, "daily_basic")
    assert "vol" in DAILY_FIELDS

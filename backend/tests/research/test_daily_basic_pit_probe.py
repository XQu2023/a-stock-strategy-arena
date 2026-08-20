"""Phase 3.2.1b daily_basic PIT probe unit tests. No live token required."""
from __future__ import annotations

from datetime import date

import polars as pl

from app.research.tushare.client import TushareClient
from app.research.tushare.daily_basic_pit_probe import (
    current_share_backfill_detected,
    event_window_table,
    halt_semantics,
    mv_matches_same_day_price_share,
    paginate_trade_date,
    share_change_events,
)


def _ok(fields: list[str], items: list[list] | None = None) -> dict:
    return {"code": 0, "msg": "", "data": {"fields": fields, "items": items or []}}


def test_share_change_events_from_history_not_guessed():
    frame = pl.DataFrame({
        "trade_date": ["20180102", "20180103", "20180104", "20180105"],
        "close": [10.0, 10.2, 10.1, 10.3],
        "total_share": [100.0, 100.0, 150.0, 150.0],
        "float_share": [80.0, 80.0, 120.0, 120.0],
        "free_share": [50.0, 50.0, 70.0, 70.0],
        "total_mv": [1000.0, 1020.0, 1515.0, 1545.0],
        "circ_mv": [800.0, 816.0, 1212.0, 1236.0],
    })
    events = share_change_events(frame)
    assert len(events) == 1
    assert events[0]["event_date"] == "2018-01-04"
    assert "total_share" in events[0]["changed_fields"]
    table = event_window_table(frame, date(2018, 1, 4))
    assert [row["offset"] for row in table] == [-2, -1, 0, 1]
    assert current_share_backfill_detected(frame) is False


def test_same_day_mv_matches_close_times_float_share():
    row = {"close": 10.0, "float_share": 80.0, "circ_mv": 800.0}
    assert mv_matches_same_day_price_share(row) is True
    assert mv_matches_same_day_price_share({"close": 10.0, "float_share": 80.0, "circ_mv": 999.0}) is False


def test_halt_semantics_no_row_when_suspend_and_empty_basic():
    assert halt_semantics(daily_rows=0, daily_basic_rows=0, suspend_rows=1) == "NO_ROW"
    assert halt_semantics(daily_rows=0, daily_basic_rows=1, suspend_rows=1) == "HAS_ROW"
    assert halt_semantics(daily_rows=0, daily_basic_rows=0, suspend_rows=0) == "NOT_A_CONFIRMED_HALT"


def test_pagination_stops_on_short_final_page_not_cap():
    fields = ["ts_code", "trade_date"]
    pages = {
        0: _ok(fields, [[f"s{i}.SZ", "20170103"] for i in range(1000)]),
        1000: _ok(fields, [[f"t{i}.SZ", "20170103"] for i in range(36)]),
    }

    def transport(payload: dict) -> dict:
        offset = int((payload.get("params") or {}).get("offset") or 0)
        return pages[offset]

    client = TushareClient(transport=transport, min_interval=0)
    result = paginate_trade_date(
        client, api="daily_basic", trade_date="20170103",
        fields="ts_code,trade_date", limit=1000,
    )
    assert result["complete"] is True
    assert result["page_count"] == 2
    assert result["offset_sequence"] == [0, 1000]
    assert result["final_page_rows"] == 36
    assert result["total_rows"] == 1036
    assert result["unique_ts_code"] == 1036
    assert result["duplicate_rows"] == 0
    result.pop("frame")


def test_pagination_equal_limit_without_short_page_is_incomplete():
    fields = ["ts_code", "trade_date"]

    def transport(payload: dict) -> dict:
        return _ok(fields, [[f"s{i}.SZ", "20170103"] for i in range(1000)])

    client = TushareClient(transport=transport, min_interval=0, max_attempts=1)
    result = paginate_trade_date(
        client, api="daily_basic", trade_date="20170103",
        fields="ts_code,trade_date", limit=1000, max_pages=2,
    )
    assert result["complete"] is False
    assert result["reason"] == "ROW_CAP_OR_PAGE_LIMIT"

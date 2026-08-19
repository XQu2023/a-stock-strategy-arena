"""Raw Tushare frames must survive mixed-type fields without dropping rows."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from app.research.tushare.client import (
    TushareClient,
    _items_to_frame,
    concat_api_frames,
)
from app.research.tushare.mapping import (
    DATE_FIELDS,
    NumericFieldError,
    adj_factor_events,
    daily_to_raw_ohlcv,
    typed_stk_limit_frame,
)

FIXTURE = Path(__file__).parent / "fixtures" / "tushare_suspend_d_mixed_schema.json"
SUSPEND_FIELDS = ["ts_code", "trade_date", "suspend_timing", "suspend_type"]


def _ok(fields: list[str], items: list[list] | None = None) -> dict:
    return {"code": 0, "msg": "", "data": {"fields": fields, "items": items or []}}


def test_mixed_int_null_string_does_not_crash():
    items = [["000001.SZ", "20160104", None, "S"] for _ in range(120)]
    items.append(["300001.SZ", "20160301", "13:00-15:00", "S"])
    items.append(["600000.SH", "20160301", 0, "S"])
    frame = _items_to_frame({"fields": SUSPEND_FIELDS, "items": items})
    assert frame.height == 122
    assert frame.schema["suspend_timing"] == pl.Utf8


def test_intraday_window_value_preserved():
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    frame = _items_to_frame(payload)
    assert "13:00-15:00" in frame["suspend_timing"].to_list()
    assert frame.filter(pl.col("suspend_timing") == "13:00-15:00").height == 1


def test_paginated_mixed_schema_pages_concatenate():
    pages = {
        0: _ok(
            SUSPEND_FIELDS,
            [["000001.SZ", "20160104", None, "S"], ["000002.SZ", "20160104", None, "S"]],
        ),
        2: _ok(
            SUSPEND_FIELDS,
            [["300001.SZ", "20160301", "13:00-15:00", "S"]],
        ),
    }

    def transport(payload: dict) -> dict:
        offset = int((payload.get("params") or {}).get("offset") or 0)
        return pages.get(offset, _ok(SUSPEND_FIELDS, []))

    client = TushareClient(transport=transport, min_interval=0)
    frame = client.query_paginated(
        "suspend_d",
        {"start_date": "20160101", "end_date": "20160331"},
        "ts_code,trade_date,suspend_timing,suspend_type",
        limit=2,
    )
    assert frame.height == 3
    assert "13:00-15:00" in frame["suspend_timing"].to_list()
    assert frame["suspend_timing"].null_count() == 2

    page1 = _items_to_frame(pages[0]["data"])
    page2 = _items_to_frame(pages[2]["data"])
    merged = concat_api_frames([page1, page2])
    assert merged.height == 3
    assert merged["suspend_timing"].dtype == pl.Utf8


def test_numeric_daily_fields_remain_numeric_after_mapping():
    raw = _items_to_frame({
        "fields": ["ts_code", "trade_date", "open", "high", "low", "close", "vol", "amount"],
        "items": [["600000.SH", "20190103", 10, 10.5, 9.9, "10.2", 12345, 1.0]],
    })
    assert raw.schema["trade_date"] == pl.Utf8
    mapped = daily_to_raw_ohlcv(raw)
    for name in ("raw_open", "raw_high", "raw_low", "raw_close", "volume", "amount"):
        assert mapped.schema[name] == pl.Float64, name
    assert mapped["raw_close"][0] == pytest.approx(10.2)
    assert mapped["date"][0] == date(2019, 1, 3)


def test_stk_limit_numeric_fields_remain_numeric():
    raw = _items_to_frame({
        "fields": ["trade_date", "ts_code", "pre_close", "up_limit", "down_limit"],
        "items": [["20190103", "600000.SH", 10.0, 11.0, 9.0]],
    })
    typed = typed_stk_limit_frame(raw)
    for name in ("pre_close", "up_limit", "down_limit"):
        assert typed.schema[name] == pl.Float64, name
    assert typed.schema["trade_date"] == pl.Utf8
    assert typed["up_limit"][0] == pytest.approx(11.0)


def test_invalid_numeric_string_in_critical_field_is_flagged():
    daily = _items_to_frame({
        "fields": ["ts_code", "trade_date", "open", "high", "low", "close", "vol", "amount"],
        "items": [["600000.SH", "20190103", 10.0, 10.0, 9.9, "13:00-15:00", 100, 1.0]],
    })
    with pytest.raises(NumericFieldError, match="close"):
        daily_to_raw_ohlcv(daily)
    limits = _items_to_frame({
        "fields": ["trade_date", "ts_code", "pre_close", "up_limit", "down_limit"],
        "items": [["20190103", "600000.SH", 10.0, "N/A", 9.0]],
    })
    with pytest.raises(NumericFieldError, match="up_limit"):
        typed_stk_limit_frame(limits)
    adj = _items_to_frame({
        "fields": ["ts_code", "trade_date", "adj_factor"],
        "items": [["600000.SH", "20190103", "split"]],
    })
    with pytest.raises(NumericFieldError, match="adj_factor"):
        adj_factor_events(adj)


def test_empty_api_response_returns_stable_frame():
    frame = _items_to_frame({"fields": SUSPEND_FIELDS, "items": []})
    assert frame.height == 0
    assert frame.columns == SUSPEND_FIELDS
    assert all(dtype == pl.Utf8 for dtype in frame.dtypes)


def test_fields_order_preserved():
    fields = ["trade_date", "ts_code", "suspend_type", "suspend_timing"]
    frame = _items_to_frame({
        "fields": fields,
        "items": [["20160301", "300001.SZ", "S", "13:00-15:00"]],
    })
    assert frame.columns == fields


def test_no_row_deletion_due_to_mixed_schema():
    items = [["000001.SZ", "20160104", None, "S"] for _ in range(50)]
    items.extend([
        ["300001.SZ", "20160301", "13:00-15:00", "S"],
        ["600000.SH", "20160301", "09:30-11:30", "R"],
        ["000002.SZ", "20160302", None, "S"],
    ])
    frame = _items_to_frame({"fields": SUSPEND_FIELDS, "items": items})
    assert frame.height == len(items)
    assert DATE_FIELDS[2] in frame.columns
    assert frame["suspend_timing"].null_count() == 51

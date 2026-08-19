"""suspend_d_range: month slices, 5000-cap splits, completeness. No offset/limit."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from app.research.tushare.cache import ResearchCache, cache_key
from app.research.tushare.client import TushareClient, TushareRequestError
from app.research.tushare.fetch import (
    INCOMPLETE_CAP_HIT,
    SUSPEND_D_ROW_CAP,
    SUSPEND_FIELDS,
    TushareFetcher,
    bisect_window,
    month_windows,
    suspend_record_status,
)

FIELDS = SUSPEND_FIELDS.split(",")


def _ok(items: list[list] | None = None) -> dict:
    return {"code": 0, "msg": "", "data": {"fields": FIELDS, "items": items or []}}


def _items(count: int, trade_date: str, *, prefix: str = "0") -> list[list]:
    return [[f"{prefix}{idx:05d}.SZ", trade_date, None, "S"] for idx in range(count)]


def _ymd(text: str) -> date:
    return date(int(text[:4]), int(text[4:6]), int(text[6:8]))


class SpyClient(TushareClient):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.paginated_calls = 0
        self.query_calls = 0
        self.query_params: list[dict] = []

    def query(self, api_name, params=None, fields=""):
        self.query_calls += 1
        self.query_params.append(dict(params or {}))
        return super().query(api_name, params, fields)

    def query_paginated(self, *args, **kwargs):
        self.paginated_calls += 1
        return super().query_paginated(*args, **kwargs)


def _fetcher(tmp_path: Path, table: dict[tuple[date, date], int | str]):
    def transport(payload: dict) -> dict:
        params = dict(payload.get("params") or {})
        assert "offset" not in params
        assert "limit" not in params
        if payload.get("api_name") != "suspend_d":
            return _ok([])
        start = _ymd(str(params["start_date"]))
        end = _ymd(str(params["end_date"]))
        spec = table.get((start, end), 0)
        if spec == "fail":
            return {"code": 50101, "msg": "offset not supported", "data": {}}
        assert isinstance(spec, int)
        return _ok(_items(spec, str(params["start_date"]), prefix=str(start.toordinal())))

    client = SpyClient(transport=transport, min_interval=0, max_attempts=1)
    return TushareFetcher(client, ResearchCache(tmp_path)), client


def test_one_month_under_cap_is_complete(tmp_path: Path):
    start, end = date(2020, 3, 1), date(2020, 3, 31)
    fetcher, client = _fetcher(tmp_path, {(start, end): 397})
    result = fetcher.suspend_d_range(start, end)
    assert result.complete is True
    assert result.frame.height == 397
    assert result.cap_hits == 0
    assert result.split_count == 0
    assert result.chunks_live == 1
    assert client.paginated_calls == 0
    assert all("offset" not in params for params in client.query_params)


def test_chunk_exactly_5000_is_split(tmp_path: Path):
    month = (date(2019, 3, 1), date(2019, 3, 31))
    split = bisect_window(*month)
    assert split is not None
    left, right = split
    table = {month: SUSPEND_D_ROW_CAP, left: 100, right: 80}
    fetcher, _client = _fetcher(tmp_path, table)
    result = fetcher.suspend_d_range(*month)
    assert result.complete is True
    assert result.cap_hits == 1
    assert result.split_count == 1
    assert result.frame.height == 180
    key = cache_key(
        "suspend_d",
        {"start_date": "20190301", "end_date": "20190331"},
        SUSPEND_FIELDS,
    )
    assert fetcher.cache.load_raw(key) is None


def test_two_child_chunks_under_cap_are_complete(tmp_path: Path):
    month = (date(2019, 3, 1), date(2019, 3, 31))
    split = bisect_window(*month)
    assert split is not None
    left, right = split
    fetcher, _client = _fetcher(tmp_path, {month: SUSPEND_D_ROW_CAP, left: 10, right: 11})
    result = fetcher.suspend_d_range(*month)
    assert result.complete is True
    assert result.frame.height == 21


def test_child_chunk_still_5000_continues_split(tmp_path: Path):
    month = (date(2019, 3, 1), date(2019, 3, 31))
    split = bisect_window(*month)
    assert split is not None
    left, right = split
    left_split = bisect_window(*left)
    assert left_split is not None
    left_a, left_b = left_split
    table = {
        month: SUSPEND_D_ROW_CAP,
        left: SUSPEND_D_ROW_CAP,
        right: 12,
        left_a: 7,
        left_b: 8,
    }
    fetcher, _client = _fetcher(tmp_path, table)
    result = fetcher.suspend_d_range(*month)
    assert result.complete is True
    assert result.cap_hits == 2
    assert result.split_count == 2
    assert result.frame.height == 7 + 8 + 12


def test_single_day_5000_is_incomplete_cap_hit(tmp_path: Path):
    day = date(2019, 3, 12)
    fetcher, _client = _fetcher(tmp_path, {(day, day): SUSPEND_D_ROW_CAP})
    result = fetcher.suspend_d_range(day, day)
    assert result.complete is False
    assert result.reason == INCOMPLETE_CAP_HIT
    assert result.cap_hits == 1
    assert result.frame.height == SUSPEND_D_ROW_CAP
    assert bisect_window(day, day) is None


def test_one_chunk_failure_makes_range_incomplete(tmp_path: Path):
    jan = (date(2020, 1, 1), date(2020, 1, 31))
    feb = (date(2020, 2, 1), date(2020, 2, 29))
    fetcher, _client = _fetcher(tmp_path, {jan: 10, feb: "fail"})
    result = fetcher.suspend_d_range(date(2020, 1, 1), date(2020, 2, 29))
    assert result.complete is False
    assert result.frame.height == 10
    assert result.failures
    assert "50101" in result.failures[0].reason
    assert "offset not supported" in result.failures[0].reason
    assert suspend_record_status(complete=result.complete, row_present=False) == "unknown"


def test_cached_chunk_reused(tmp_path: Path):
    start, end = date(2020, 3, 1), date(2020, 3, 31)
    cache = ResearchCache(tmp_path)
    params = {"start_date": "20200301", "end_date": "20200331"}
    cached = pl.DataFrame({
        "ts_code": ["000001.SZ"],
        "trade_date": ["20200312"],
        "suspend_timing": ["13:00-15:00"],
        "suspend_type": ["S"],
    })
    cache.store_raw(
        cache_key("suspend_d", params, SUSPEND_FIELDS),
        cached,
        api_name="suspend_d",
        params=params,
        fields=SUSPEND_FIELDS,
    )

    def transport(_payload: dict) -> dict:
        raise AssertionError("live query should not run for cached month")

    client = SpyClient(transport=transport, min_interval=0)
    fetcher = TushareFetcher(client, cache)
    result = fetcher.suspend_d_range(start, end)
    assert result.complete is True
    assert result.chunks_from_cache == 1
    assert result.chunks_live == 0
    assert result.frame.height == 1
    assert client.query_calls == 0
    assert client.paginated_calls == 0


def test_mixed_cached_and_live_chunks(tmp_path: Path):
    jan = (date(2020, 1, 1), date(2020, 1, 31))
    feb = (date(2020, 2, 1), date(2020, 2, 29))
    cache = ResearchCache(tmp_path)
    params = {"start_date": "20200101", "end_date": "20200131"}
    cache.store_raw(
        cache_key("suspend_d", params, SUSPEND_FIELDS),
        pl.DataFrame({
            "ts_code": ["000001.SZ"],
            "trade_date": ["20200110"],
            "suspend_timing": [None],
            "suspend_type": ["S"],
        }),
        api_name="suspend_d",
        params=params,
        fields=SUSPEND_FIELDS,
    )
    fetcher, client = _fetcher(tmp_path, {jan: 99, feb: 5})
    fetcher.cache = cache
    result = fetcher.suspend_d_range(date(2020, 1, 1), date(2020, 2, 29))
    assert result.complete is True
    assert result.chunks_from_cache == 1
    assert result.chunks_live == 1
    assert result.frame.height == 6
    assert client.paginated_calls == 0


def test_duplicate_rows_deduplicated_and_counted(tmp_path: Path):
    start, end = date(2020, 3, 1), date(2020, 3, 31)

    def transport(_payload: dict) -> dict:
        row = ["000001.SZ", "20200312", "13:00-15:00", "S"]
        return _ok([row, row, row, ["000002.SZ", "20200312", None, "S"]])

    client = SpyClient(transport=transport, min_interval=0, max_attempts=1)
    result = TushareFetcher(client, ResearchCache(tmp_path)).suspend_d_range(start, end)
    assert result.duplicate_rows == 2
    assert result.frame.height == 2


def test_deterministic_output_ordering(tmp_path: Path):
    start, end = date(2020, 3, 1), date(2020, 3, 31)

    def transport(_payload: dict) -> dict:
        return _ok([
            ["000002.SZ", "20200313", None, "S"],
            ["000001.SZ", "20200312", "13:00-15:00", "S"],
            ["000001.SZ", "20200312", None, "R"],
        ])

    result = TushareFetcher(
        SpyClient(transport=transport, min_interval=0),
        ResearchCache(tmp_path),
    ).suspend_d_range(start, end)
    rows = result.frame.select("trade_date", "ts_code", "suspend_type", "suspend_timing").rows()
    assert rows == sorted(rows)


def test_incomplete_suspend_range_never_interpreted_as_normal():
    assert suspend_record_status(complete=True, row_present=False) == "not_halted"
    assert suspend_record_status(complete=False, row_present=False) == "unknown"
    assert suspend_record_status(complete=False, row_present=True) == "halted"


def test_query_paginated_not_called_for_suspend_d_range(tmp_path: Path):
    start, end = date(2020, 3, 1), date(2020, 3, 31)
    fetcher, client = _fetcher(tmp_path, {(start, end): 3})
    fetcher.suspend_d_range(start, end)
    assert client.paginated_calls == 0
    assert client.query_calls == 1


def test_tushare_error_code_and_msg_retained():
    client = SpyClient(
        transport=lambda _p: {"code": 50101, "msg": "offset not supported", "data": {}},
        min_interval=0,
        max_attempts=1,
    )
    with pytest.raises(TushareRequestError, match="tushare_code_50101: offset not supported"):
        client.query("suspend_d", {"start_date": "20190101"})
    assert client.records[-1].error == "tushare_code_50101: offset not supported"


def test_no_token_in_error_or_log_output():
    secret = "SUPER_SECRET_TOKEN"
    client = SpyClient(
        transport=lambda _p: {"code": 50101, "msg": f"denied {secret}", "data": {}},
        min_interval=0,
        max_attempts=1,
    )
    client._token = secret
    with pytest.raises(TushareRequestError) as exc:
        client.query("suspend_d", {"start_date": "20190101"})
    text = str(exc.value)
    assert secret not in text
    assert "<redacted>" in text
    assert "50101" in text
    assert client.records[-1].error is not None
    assert secret not in client.records[-1].error


def test_month_windows_trim_start_and_end():
    windows = month_windows(date(2016, 1, 15), date(2016, 3, 10))
    assert windows == [
        (date(2016, 1, 15), date(2016, 1, 31)),
        (date(2016, 2, 1), date(2016, 2, 29)),
        (date(2016, 3, 1), date(2016, 3, 10)),
    ]

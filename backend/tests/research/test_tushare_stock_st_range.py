"""stock_st_range: one query per open trade_cal day. No offset/limit."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from app.research.gate import UNKNOWN_ST_STATUS, DataReadinessGate
from app.research.tushare.cache import ResearchCache, cache_key
from app.research.tushare.client import TushareClient, TushareRequestError
from app.research.tushare.fetch import (
    CAL_FIELDS,
    INCOMPLETE_CAP_HIT,
    ST_FIELDS,
    STOCK_ST_ROW_CAP,
    TRADE_CAL_FAILED,
    TushareFetcher,
)
from app.research.tushare.mapping import resolve_st_status
from app.research.tushare.normalize import build_snapshots, lifetime_from_stock_basic

CAL = CAL_FIELDS.split(",")
ST = ST_FIELDS.split(",")
START = date(2019, 1, 2)
END = date(2019, 1, 8)
HOLIDAY = date(2019, 1, 4)  # weekday, but calendar is_open=0


def _ok(fields: list[str], items: list[list] | None = None) -> dict:
    return {"code": 0, "msg": "", "data": {"fields": fields, "items": items or []}}


def _cal_items() -> list[list]:
    rows = []
    for day in (
        date(2019, 1, 2),
        date(2019, 1, 3),
        date(2019, 1, 4),
        date(2019, 1, 5),
        date(2019, 1, 6),
        date(2019, 1, 7),
        date(2019, 1, 8),
    ):
        is_open = 0 if day in {date(2019, 1, 4), date(2019, 1, 5), date(2019, 1, 6)} else 1
        rows.append(["SSE", day.strftime("%Y%m%d"), is_open, None])
    return rows


def _st_row(ts_code: str, day: date, name: str, type_value: str = "ST") -> list:
    return [ts_code, name, day.strftime("%Y%m%d"), type_value, "ST"]


class SpyClient(TushareClient):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.paginated_calls = 0
        self.query_calls = 0
        self.query_params: list[dict] = []
        self.api_names: list[str] = []

    def query(self, api_name, params=None, fields=""):
        self.query_calls += 1
        self.api_names.append(api_name)
        self.query_params.append({"api_name": api_name, **dict(params or {})})
        return super().query(api_name, params, fields)

    def query_paginated(self, *args, **kwargs):
        self.paginated_calls += 1
        return super().query_paginated(*args, **kwargs)


def _transport(st_by_day: dict[str, object], *, cal_fail: bool = False):
    def transport(payload: dict) -> dict:
        api = payload.get("api_name")
        params = dict(payload.get("params") or {})
        if api == "trade_cal":
            if cal_fail:
                return {"code": 50101, "msg": "trade_cal denied", "data": {}}
            return _ok(CAL, _cal_items())
        if api != "stock_st":
            return _ok(ST, [])
        assert "offset" not in params
        assert "limit" not in params
        assert "start_date" not in params
        assert "end_date" not in params
        trade_date = str(params["trade_date"])
        spec = st_by_day.get(trade_date, [])
        if spec == "fail":
            return {"code": 50101, "msg": "stock_st denied", "data": {}}
        if spec == "cap":
            items = [
                _st_row(f"{idx:06d}.SZ", date(int(trade_date[:4]), int(trade_date[4:6]), int(trade_date[6:8])), "ST测")
                for idx in range(STOCK_ST_ROW_CAP)
            ]
            return _ok(ST, items)
        assert isinstance(spec, list)
        return _ok(ST, spec)

    return transport


def _fetcher(tmp_path: Path, st_by_day: dict[str, object], *, cal_fail: bool = False):
    client = SpyClient(
        transport=_transport(st_by_day, cal_fail=cal_fail),
        min_interval=0,
        max_attempts=1,
    )
    return TushareFetcher(client, ResearchCache(tmp_path)), client


def test_trade_cal_only_open_days_are_requested(tmp_path: Path):
    fetcher, client = _fetcher(tmp_path, {})
    result = fetcher.stock_st_range(START, END)
    st_dates = [params["trade_date"] for params in client.query_params if params["api_name"] == "stock_st"]
    assert st_dates == ["20190102", "20190103", "20190107", "20190108"]
    assert "20190104" not in st_dates
    assert "20190105" not in st_dates
    assert result.trading_days_expected == 4
    assert HOLIDAY not in result.open_days
    assert result.status_for("600000.SH", HOLIDAY) == "not_applicable"
    assert result.status_for("600000.SH", date(2019, 1, 5)) == "not_applicable"


def test_each_open_day_is_a_separate_stock_st_query(tmp_path: Path):
    fetcher, client = _fetcher(tmp_path, {})
    fetcher.stock_st_range(START, END)
    st_calls = [params for params in client.query_params if params["api_name"] == "stock_st"]
    assert len(st_calls) == 4
    assert len({params["trade_date"] for params in st_calls}) == 4
    assert client.paginated_calls == 0


def test_successful_day_with_symbol_is_st(tmp_path: Path):
    rows = {
        "20190102": [_st_row("600000.SH", date(2019, 1, 2), "*ST浦发")],
        "20190103": [_st_row("000001.SZ", date(2019, 1, 3), "ST平安")],
        "20190107": [_st_row("000001.SZ", date(2019, 1, 7), "ST平安")],
        "20190108": [_st_row("000001.SZ", date(2019, 1, 8), "ST平安")],
    }
    result = _fetcher(tmp_path, rows)[0].stock_st_range(START, END)
    assert result.complete is True
    assert result.status_for("600000.SH", date(2019, 1, 2)) == "*ST"


def test_successful_day_without_symbol_is_normal(tmp_path: Path):
    rows = {"20190102": [_st_row("000001.SZ", date(2019, 1, 2), "ST平安")]}
    result = _fetcher(tmp_path, rows)[0].stock_st_range(START, END)
    assert result.status_for("600000.SH", date(2019, 1, 2)) == "normal"
    assert result.status_for("000001.SZ", date(2019, 1, 2)) == "ST"


def test_failed_day_is_unknown_not_normal(tmp_path: Path):
    rows = {
        "20190102": [_st_row("000001.SZ", date(2019, 1, 2), "ST平安")],
        "20190103": "fail",
        "20190107": [_st_row("000001.SZ", date(2019, 1, 7), "ST平安")],
        "20190108": [_st_row("000001.SZ", date(2019, 1, 8), "ST平安")],
    }
    result = _fetcher(tmp_path, rows)[0].stock_st_range(START, END)
    assert result.complete is False
    assert result.trading_days_failed == 1
    assert result.status_for("600000.SH", date(2019, 1, 3)) == "unknown"
    assert result.status_for("600000.SH", date(2019, 1, 2)) == "normal"


def test_cap_hit_1000_is_unknown_and_incomplete(tmp_path: Path):
    fetcher, _client = _fetcher(tmp_path, {"20190102": "cap"})
    result = fetcher.stock_st_range(START, END)
    assert result.complete is False
    assert result.trading_days_cap_hit == 1
    assert result.reason == INCOMPLETE_CAP_HIT
    assert result.status_for("000000.SZ", date(2019, 1, 2)) == "unknown"
    key = cache_key("stock_st", {"trade_date": "20190102"}, ST_FIELDS)
    assert fetcher.cache.load_raw(key) is None


def test_trade_cal_failure_makes_whole_range_incomplete(tmp_path: Path):
    result = _fetcher(tmp_path, {}, cal_fail=True)[0].stock_st_range(START, END)
    assert result.complete is False
    assert result.calendar_ok is False
    assert result.reason == TRADE_CAL_FAILED
    assert result.trading_days_expected == 0
    assert result.status_for("600000.SH", date(2019, 1, 2)) == "not_applicable"
    assert result.failures
    assert "tushare_code_50101" in result.failures[0].reason


def test_cached_successful_day_is_reused(tmp_path: Path):
    rows = {"20190102": [_st_row("600000.SH", date(2019, 1, 2), "ST浦发")]}
    fetcher, client = _fetcher(tmp_path, rows)
    first = fetcher.stock_st_range(START, END)
    live_first = first.days_live
    second = fetcher.stock_st_range(START, END)
    assert second.days_from_cache == live_first
    assert second.days_live == 0
    st_live = [name for name in client.api_names if name == "stock_st"]
    assert len(st_live) == 4


def test_failed_day_is_not_written_as_complete_cache(tmp_path: Path):
    fetcher, _client = _fetcher(tmp_path, {"20190103": "fail"})
    fetcher.stock_st_range(START, END)
    key = cache_key("stock_st", {"trade_date": "20190103"}, ST_FIELDS)
    assert fetcher.cache.load_raw(key) is None
    ok_key = cache_key("stock_st", {"trade_date": "20190102"}, ST_FIELDS)
    assert fetcher.cache.load_raw(ok_key) is not None


def test_mixed_cache_and_live_days(tmp_path: Path):
    first, _client = _fetcher(
        tmp_path, {"20190102": [_st_row("600000.SH", date(2019, 1, 2), "ST浦发")]}
    )
    first.stock_st_range(START, date(2019, 1, 3))
    second, client = _fetcher(
        tmp_path,
        {
            "20190102": [_st_row("600000.SH", date(2019, 1, 2), "ST浦发")],
            "20190107": [_st_row("000001.SZ", date(2019, 1, 7), "ST平安")],
        },
    )
    result = second.stock_st_range(START, END)
    assert result.days_from_cache >= 1
    assert result.days_live >= 1
    assert result.status_for("600000.SH", date(2019, 1, 2)) == "ST"
    assert result.status_for("000001.SZ", date(2019, 1, 7)) == "ST"
    assert client.paginated_calls == 0


def test_deterministic_concat_order(tmp_path: Path):
    rows = {
        "20190108": [_st_row("000002.SZ", date(2019, 1, 8), "ST乙")],
        "20190102": [
            _st_row("600000.SH", date(2019, 1, 2), "ST甲"),
            _st_row("000001.SZ", date(2019, 1, 2), "ST丙"),
        ],
    }
    result = _fetcher(tmp_path, rows)[0].stock_st_range(START, END)
    ordered = result.frame.select("trade_date", "ts_code").rows()
    assert ordered == sorted(ordered)


def test_duplicate_symbol_day_is_deduplicated(tmp_path: Path):
    dup = _st_row("600000.SH", date(2019, 1, 2), "ST浦发")
    result = _fetcher(tmp_path, {"20190102": [dup, dup, dup]})[0].stock_st_range(START, END)
    assert result.duplicate_rows == 2
    matched = result.frame.filter(
        (result.frame["ts_code"] == "600000.SH") & (result.frame["trade_date"] == "20190102")
    )
    assert matched.height == 1


def test_query_paginated_not_used_for_stock_st(tmp_path: Path):
    fetcher, client = _fetcher(tmp_path, {})
    fetcher.stock_st_range(START, END)
    assert client.paginated_calls == 0


def test_no_start_end_batch_call_for_stock_st(tmp_path: Path):
    fetcher, client = _fetcher(tmp_path, {})
    fetcher.stock_st_range(START, END)
    for params in client.query_params:
        if params["api_name"] != "stock_st":
            continue
        assert "start_date" not in params
        assert "end_date" not in params
        assert "trade_date" in params


def test_error_code_and_msg_retained(tmp_path: Path):
    result = _fetcher(tmp_path, {"20190102": "fail"})[0].stock_st_range(START, END)
    reasons = [item.reason for item in result.failures]
    assert any("tushare_code_50101: stock_st denied" in reason for reason in reasons)


def test_token_redacted_from_stock_st_error(tmp_path: Path):
    secret = "SUPER_SECRET_TOKEN"

    def transport(payload: dict) -> dict:
        api = payload.get("api_name")
        if api == "trade_cal":
            return _ok(CAL, _cal_items())
        return {"code": 50101, "msg": f"denied {secret}", "data": {}}

    client = SpyClient(transport=transport, min_interval=0, max_attempts=1)
    client._token = secret
    result = TushareFetcher(client, ResearchCache(tmp_path)).stock_st_range(START, END)
    blob = " ".join(item.reason for item in result.failures)
    assert secret not in blob
    assert "<redacted>" in blob
    assert "50101" in blob
    with pytest.raises(TushareRequestError) as exc:
        client.query("stock_st", {"trade_date": "20190102"}, ST_FIELDS)
    assert secret not in str(exc.value)


def test_gate_unknown_st_does_not_regress_on_failed_day(tmp_path: Path):
    result = _fetcher(tmp_path, {"20190102": "fail"})[0].stock_st_range(START, END)
    assert result.status_for("600000.SH", date(2019, 1, 2)) == "unknown"
    lifetime = lifetime_from_stock_basic({
        "ts_code": "600000.SH",
        "list_status": "L",
        "list_date": "19991110",
        "market": "主板",
    })
    snaps = build_snapshots(
        symbol="600000.SH",
        lifetime=lifetime,
        expected=[date(2019, 1, 2)],
        daily=pl.DataFrame({
            "ts_code": ["600000.SH"],
            "trade_date": ["20190102"],
            "open": [10.0], "high": [10.0], "low": [10.0], "close": [10.0],
            "vol": [100.0], "amount": [1.0],
        }),
        st_rows=result.frame,
        st_query_ok=True,
        st_coverage_complete=False,
        study_end=END,
        adj_by_date={date(2019, 1, 2): 1.0},
        st_complete_days=set(result.successful_days),
    )
    verdict = DataReadinessGate().evaluate(snaps[0])
    assert snaps[0].st_known is False
    assert snaps[0].st_status == "unknown"
    assert UNKNOWN_ST_STATUS in verdict.reasons
    assert verdict.eligibility == "ineligible"


def test_empty_success_before_coverage_stays_unknown_not_normal():
    status, known, _ = resolve_st_status(
        trade_date=date(2016, 1, 4),
        query_ok=True,
        coverage_complete=True,
        coverage_start=date(2017, 1, 1),
        coverage_end=date(2026, 8, 18),
        row_kind=None,
    )
    assert status == "unknown"
    assert known is False


def test_stock_st_wrapper_does_not_paginate(tmp_path: Path):
    rows = {
        "20190102": [_st_row("600000.SH", date(2019, 1, 2), "ST浦发")],
        "20190103": [_st_row("000001.SZ", date(2019, 1, 3), "ST平安")],
        "20190107": [_st_row("000001.SZ", date(2019, 1, 7), "ST平安")],
        "20190108": [_st_row("000001.SZ", date(2019, 1, 8), "ST平安")],
    }
    fetcher, client = _fetcher(tmp_path, rows)
    frame, complete = fetcher.stock_st("600000.SH", START, END)
    assert complete is True
    assert frame.height == 1
    assert client.paginated_calls == 0
    for params in client.query_params:
        if params["api_name"] == "stock_st":
            assert "start_date" not in params
            assert "limit" not in params

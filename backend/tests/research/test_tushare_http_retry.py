"""HTTP 5xx/429 retries. 4xx fail fast. Token never appears in records."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import httpx
import pytest

from app.research.tushare.cache import ResearchCache, cache_key
from app.research.tushare.client import (
    RETRYABLE_HTTP_STATUS,
    TushareClient,
    TushareRequestError,
)
from app.research.tushare.fetch import ST_FIELDS, TushareFetcher
from tests.research.test_tushare_stock_st_range import (
    CAL,
    END,
    ST,
    START,
    SpyClient,
    _cal_items,
    _ok,
    _st_row,
)


def _http_status_error(status: int, message: str = "") -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://api.tushare.pro")
    text = message or f"HTTP {status} Connection timed out"
    response = httpx.Response(status, request=request, text=text)
    return httpx.HTTPStatusError(text, request=request, response=response)


def _ok_empty() -> dict:
    return _ok(["ts_code"], [])


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_http_5xx_retry_then_success(status: int):
    calls = {"n": 0}

    def transport(_payload: dict) -> dict:
        calls["n"] += 1
        if calls["n"] == 1:
            raise _http_status_error(status)
        return _ok_empty()

    client = TushareClient(transport=transport, min_interval=0, max_attempts=3)
    frame = client.query("stock_st", {"trade_date": "20190102"})
    assert frame.height == 0
    assert calls["n"] == 2
    record = client.records[-1]
    assert record.ok is True
    assert record.attempts == 2
    assert record.retryable is True
    assert record.http_status == status
    assert record.error_type == "HTTPStatusError"
    assert status in RETRYABLE_HTTP_STATUS


def test_repeated_502_exhausts_max_attempts():
    calls = {"n": 0}

    def transport(_payload: dict) -> dict:
        calls["n"] += 1
        raise _http_status_error(502, "HTTP 502 Connection timed out")

    client = TushareClient(transport=transport, min_interval=0, max_attempts=3)
    with pytest.raises(TushareRequestError, match="http_502: HTTPStatusError") as exc:
        client.query("stock_st", {"trade_date": "20190102"})
    assert calls["n"] == 3
    assert "502" in str(exc.value)
    record = client.records[-1]
    assert record.ok is False
    assert record.attempts == 3
    assert record.retryable is True
    assert record.http_status == 502
    assert record.error_type == "HTTPStatusError"
    assert record.elapsed_ms >= 0
    counts = client.failure_counts()
    assert counts["failures"] == 1
    assert counts["retryable_failures"] == 1
    assert counts["retries"] == 1
    assert counts["timeouts"] == 0


def test_http_429_is_retryable_and_classified():
    calls = {"n": 0}

    def transport(_payload: dict) -> dict:
        calls["n"] += 1
        if calls["n"] == 1:
            raise _http_status_error(429, "HTTP 429 Too Many Requests")
        return _ok_empty()

    client = TushareClient(transport=transport, min_interval=0, max_attempts=3)
    client.query("stock_st", {"trade_date": "20190102"})
    assert calls["n"] == 2
    assert client.records[-1].http_status == 429
    assert client.records[-1].retryable is True


@pytest.mark.parametrize("status", [400, 401, 403])
def test_http_4xx_does_not_retry(status: int):
    calls = {"n": 0}

    def transport(_payload: dict) -> dict:
        calls["n"] += 1
        raise _http_status_error(status, f"HTTP {status}")

    client = TushareClient(transport=transport, min_interval=0, max_attempts=5)
    with pytest.raises(TushareRequestError, match=f"http_{status}: HTTPStatusError"):
        client.query("stock_st", {"trade_date": "20190102"})
    assert calls["n"] == 1
    record = client.records[-1]
    assert record.ok is False
    assert record.attempts == 1
    assert record.retryable is False
    assert record.http_status == status
    assert record.error_type == "HTTPStatusError"


def test_tushare_application_error_does_not_retry():
    calls = {"n": 0}

    def transport(_payload: dict) -> dict:
        calls["n"] += 1
        return {"code": 50101, "msg": "offset not supported", "data": {}}

    client = TushareClient(transport=transport, min_interval=0, max_attempts=4)
    with pytest.raises(TushareRequestError, match="tushare_code_50101: offset not supported"):
        client.query("stock_st", {"trade_date": "20190102"})
    assert calls["n"] == 1
    record = client.records[-1]
    assert record.retryable is False
    assert record.error_type == "TushareApplicationError"
    assert record.http_status is None


def test_http_error_redacts_token():
    secret = "SUPER_SECRET_TOKEN"
    calls = {"n": 0}

    def transport(_payload: dict) -> dict:
        calls["n"] += 1
        raise _http_status_error(502, f"denied {secret}")

    client = TushareClient(transport=transport, min_interval=0, max_attempts=2)
    client._token = secret
    with pytest.raises(TushareRequestError) as exc:
        client.query("stock_st", {"trade_date": "20190102"})
    text = str(exc.value)
    assert secret not in text
    assert "<redacted>" in text
    record = client.records[-1]
    assert record.error is not None
    assert secret not in record.error
    assert secret not in str(record.params)


def test_one_http_502_day_does_not_crash_range(tmp_path: Path):
    def transport(payload: dict) -> dict:
        api = payload.get("api_name")
        params = dict(payload.get("params") or {})
        if api == "trade_cal":
            return _ok(CAL, _cal_items())
        if params.get("trade_date") == "20190103":
            raise _http_status_error(502, "HTTP 502 Connection timed out")
        day = date(
            int(str(params["trade_date"])[:4]),
            int(str(params["trade_date"])[4:6]),
            int(str(params["trade_date"])[6:8]),
        )
        return _ok(ST, [_st_row("000001.SZ", day, "ST平安")])

    client = SpyClient(transport=transport, min_interval=0, max_attempts=2)
    result = TushareFetcher(client, ResearchCache(tmp_path)).stock_st_range(START, END)
    assert result.complete is False
    assert result.trading_days_failed == 1
    assert date(2019, 1, 3) in result.failed_days
    assert result.status_for("000001.SZ", date(2019, 1, 3)) == "unknown"
    assert result.status_for("000001.SZ", date(2019, 1, 2)) == "ST"
    assert result.status_for("000001.SZ", date(2019, 1, 7)) == "ST"
    assert result.trading_days_success == 3
    assert any("http_502" in item.reason for item in result.failures)


def test_rerun_reuses_cache_and_only_retries_failed_day(tmp_path: Path):
    live_st = {"n": 0}
    fail_budget = {"20190103": 2}

    def transport(payload: dict) -> dict:
        api = payload.get("api_name")
        params = dict(payload.get("params") or {})
        if api == "trade_cal":
            return _ok(CAL, _cal_items())
        live_st["n"] += 1
        trade_date = str(params["trade_date"])
        if fail_budget.get(trade_date, 0) > 0:
            fail_budget[trade_date] -= 1
            raise _http_status_error(502)
        day = date(int(trade_date[:4]), int(trade_date[4:6]), int(trade_date[6:8]))
        return _ok(ST, [_st_row("600000.SH", day, "ST浦发")])

    cache = ResearchCache(tmp_path)
    first = TushareFetcher(
        SpyClient(transport=transport, min_interval=0, max_attempts=2),
        cache,
    ).stock_st_range(START, END)
    assert first.complete is False
    assert first.days_from_cache == 0
    fail_key = cache_key("stock_st", {"trade_date": "20190103"}, ST_FIELDS)
    ok_key = cache_key("stock_st", {"trade_date": "20190102"}, ST_FIELDS)
    assert cache.load_raw(fail_key) is None
    assert cache.load_raw(ok_key) is not None
    live_after_first = live_st["n"]

    second = TushareFetcher(
        SpyClient(transport=transport, min_interval=0, max_attempts=2),
        cache,
    ).stock_st_range(START, END)
    assert second.days_from_cache == 3
    assert second.days_live == 1
    assert second.complete is True
    assert second.trading_days_failed == 0
    assert second.status_for("600000.SH", date(2019, 1, 3)) == "ST"
    assert live_st["n"] == live_after_first + 1


def test_keyboard_interrupt_is_not_swallowed(tmp_path: Path):
    fetcher = TushareFetcher(
        SpyClient(
            transport=lambda payload: (
                _ok(CAL, _cal_items())
                if payload.get("api_name") == "trade_cal"
                else _ok(ST, [])
            ),
            min_interval=0,
            max_attempts=1,
        ),
        ResearchCache(tmp_path),
    )
    original = fetcher._load_stock_st_day

    def boom(day: date):
        if day == date(2019, 1, 3):
            raise KeyboardInterrupt
        return original(day)

    fetcher._load_stock_st_day = boom  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        fetcher.stock_st_range(START, END)

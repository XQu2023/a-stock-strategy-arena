"""Cached Tushare table fetches. Failures are recorded, never silently skipped."""
from __future__ import annotations

from calendar import monthrange
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Literal

import polars as pl

from app.research.tushare.cache import ResearchCache, cache_key
from app.research.tushare.client import (
    TushareClient,
    TushareRequestError,
    concat_api_frames,
)
from app.research.tushare.mapping import (
    parse_tushare_date,
    typed_adj_factor_frame,
    typed_daily_frame,
    typed_stk_limit_frame,
    yyyymmdd,
)

STOCK_BASIC_FIELDS = "ts_code,symbol,name,market,exchange,list_status,list_date,delist_date"
DAILY_FIELDS = "ts_code,trade_date,open,high,low,close,vol,amount"
ADJ_FIELDS = "ts_code,trade_date,adj_factor"
ST_FIELDS = "ts_code,name,trade_date,type"
LIMIT_FIELDS = "trade_date,ts_code,pre_close,up_limit,down_limit"
SUSPEND_FIELDS = "ts_code,trade_date,suspend_timing,suspend_type"
CAL_FIELDS = "exchange,cal_date,is_open,pretrade_date"
NAMECHANGE_FIELDS = "ts_code,name,start_date,end_date,change_reason"
SUSPEND_D_ROW_CAP = 5000
INCOMPLETE_CAP_HIT = "INCOMPLETE_CAP_HIT"
SUSPEND_DEDUP_KEYS = ("ts_code", "trade_date", "suspend_type", "suspend_timing")
SUSPEND_SORT_KEYS = ("trade_date", "ts_code", "suspend_type", "suspend_timing")

SuspendPresence = Literal["halted", "not_halted", "unknown"]


@dataclass
class FetchFailure:
    api_name: str
    symbol: str | None
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {
            "api_name": self.api_name,
            "symbol": self.symbol or "",
            "reason": self.reason,
        }


@dataclass
class SuspendRangeResult:
    """Date-sliced suspend_d pull. complete=False means missing rows are UNKNOWN."""

    frame: pl.DataFrame
    complete: bool
    chunks_requested: int = 0
    chunks_from_cache: int = 0
    chunks_live: int = 0
    cap_hits: int = 0
    split_count: int = 0
    duplicate_rows: int = 0
    failures: list[FetchFailure] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "complete": self.complete,
            "row_count": 0 if self.frame is None else int(self.frame.height),
            "chunks_requested": self.chunks_requested,
            "chunks_from_cache": self.chunks_from_cache,
            "chunks_live": self.chunks_live,
            "cap_hits": self.cap_hits,
            "split_count": self.split_count,
            "duplicate_rows": self.duplicate_rows,
            "reason": self.reason,
            "failures": [item.to_dict() for item in self.failures],
        }


def month_windows(start: date, end: date) -> list[tuple[date, date]]:
    if start > end:
        return []
    windows: list[tuple[date, date]] = []
    year, month = start.year, start.month
    while True:
        last = monthrange(year, month)[1]
        month_start = date(year, month, 1)
        month_end = date(year, month, last)
        windows.append((max(start, month_start), min(end, month_end)))
        if month_end >= end:
            return windows
        if month == 12:
            year, month = year + 1, 1
        else:
            month += 1


def bisect_window(start: date, end: date) -> tuple[tuple[date, date], tuple[date, date]] | None:
    if start >= end:
        return None
    mid = start + timedelta(days=(end - start).days // 2)
    if mid >= end:
        mid = end - timedelta(days=1)
    return (start, mid), (mid + timedelta(days=1), end)


def suspend_record_status(*, complete: bool, row_present: bool) -> SuspendPresence:
    """Missing suspend_d rows are not_halted only when the range is complete."""
    if row_present:
        return "halted"
    return "not_halted" if complete else "unknown"


def _empty_suspend_frame() -> pl.DataFrame:
    return pl.DataFrame(schema={name: pl.Utf8 for name in SUSPEND_FIELDS.split(",")})


def _concat_suspend_leaves(frames: list[pl.DataFrame]) -> tuple[pl.DataFrame, int]:
    nonempty = [frame for frame in frames if not frame.is_empty()]
    if not nonempty:
        return _empty_suspend_frame(), 0
    combined = concat_api_frames(nonempty)
    missing = [name for name in SUSPEND_DEDUP_KEYS if name not in combined.columns]
    if missing:
        return combined, 0
    before = combined.height
    unique = combined.unique(subset=list(SUSPEND_DEDUP_KEYS), keep="first", maintain_order=True)
    unique = unique.sort(list(SUSPEND_SORT_KEYS))
    return unique, before - unique.height


@dataclass
class TushareFetcher:
    client: TushareClient
    cache: ResearchCache
    failures: list[FetchFailure] = field(default_factory=list)
    last_suspend_range: SuspendRangeResult | None = None

    def _load(self, api_name: str, params: dict, fields: str) -> pl.DataFrame:
        return self.cache.load_or_query(self.client.query, api_name, params, fields)

    def try_load(self, api_name: str, params: dict, fields: str, *, symbol: str | None = None) -> pl.DataFrame | None:
        try:
            return self._load(api_name, params, fields)
        except TushareRequestError as exc:
            self.failures.append(FetchFailure(api_name, symbol, str(exc)))
            return None

    def stock_basic(self) -> pl.DataFrame:
        frames: list[pl.DataFrame] = []
        for status in ("L", "D", "P"):
            frame = self.try_load(
                "stock_basic",
                {"list_status": status, "exchange": ""},
                STOCK_BASIC_FIELDS,
            )
            if frame is not None and not frame.is_empty():
                frames.append(frame)
        if not frames:
            return pl.DataFrame()
        return pl.concat(frames, how="vertical_relaxed").unique("ts_code")

    def trade_cal(self, start: date, end: date, exchange: str = "SSE") -> list[date]:
        frame = self.try_load(
            "trade_cal",
            {
                "exchange": exchange,
                "start_date": yyyymmdd(start),
                "end_date": yyyymmdd(end),
                "is_open": "1",
            },
            CAL_FIELDS,
        )
        if frame is None or frame.is_empty():
            return []
        days = []
        for value in frame["cal_date"].to_list():
            parsed = parse_tushare_date(value)
            if parsed is not None:
                days.append(parsed)
        return sorted(set(days))

    def daily(self, symbol: str, start: date, end: date) -> pl.DataFrame | None:
        frame = self.try_load(
            "daily",
            {"ts_code": symbol, "start_date": yyyymmdd(start), "end_date": yyyymmdd(end)},
            DAILY_FIELDS,
            symbol=symbol,
        )
        return None if frame is None else typed_daily_frame(frame)

    def adj_factor(self, symbol: str, start: date, end: date) -> pl.DataFrame | None:
        frame = self.try_load(
            "adj_factor",
            {"ts_code": symbol, "start_date": yyyymmdd(start), "end_date": yyyymmdd(end)},
            ADJ_FIELDS,
            symbol=symbol,
        )
        return None if frame is None else typed_adj_factor_frame(frame)

    def stk_limit(self, symbol: str, start: date, end: date) -> pl.DataFrame | None:
        frame = self.try_load(
            "stk_limit",
            {"ts_code": symbol, "start_date": yyyymmdd(start), "end_date": yyyymmdd(end)},
            LIMIT_FIELDS,
            symbol=symbol,
        )
        return None if frame is None else typed_stk_limit_frame(frame)

    def suspend_d(self, symbol: str, start: date, end: date) -> pl.DataFrame | None:
        return self.try_load(
            "suspend_d",
            {"ts_code": symbol, "start_date": yyyymmdd(start), "end_date": yyyymmdd(end)},
            SUSPEND_FIELDS,
            symbol=symbol,
        )

    def suspend_d_range(self, start: date, end: date) -> SuspendRangeResult:
        """All suspend_d rows in the window, date-sliced. No offset/limit pagination."""
        result = SuspendRangeResult(frame=_empty_suspend_frame(), complete=True)
        pending = month_windows(start, end)
        leaves: list[pl.DataFrame] = []
        while pending:
            chunk_start, chunk_end = pending.pop(0)
            result.chunks_requested += 1
            try:
                frame, from_cache = self._load_suspend_chunk(chunk_start, chunk_end)
            except TushareRequestError as exc:
                failure = FetchFailure("suspend_d", None, str(exc))
                self.failures.append(failure)
                result.failures.append(failure)
                result.complete = False
                if not result.reason:
                    result.reason = str(exc)
                continue
            if from_cache:
                result.chunks_from_cache += 1
            else:
                result.chunks_live += 1
            if frame.height == SUSPEND_D_ROW_CAP:
                result.cap_hits += 1
                split = bisect_window(chunk_start, chunk_end)
                if split is None:
                    result.complete = False
                    result.reason = INCOMPLETE_CAP_HIT
                    leaves.append(frame)
                else:
                    result.split_count += 1
                    pending = [split[0], split[1], *pending]
                continue
            leaves.append(frame)
        result.frame, result.duplicate_rows = _concat_suspend_leaves(leaves)
        self.last_suspend_range = result
        return result

    def _load_suspend_chunk(self, start: date, end: date) -> tuple[pl.DataFrame, bool]:
        params = {"start_date": yyyymmdd(start), "end_date": yyyymmdd(end)}
        key = cache_key("suspend_d", params, SUSPEND_FIELDS)
        cached = self.cache.load_raw(key)
        if cached is not None:
            return cached, True
        frame = self.client.query("suspend_d", params, SUSPEND_FIELDS)
        if frame.height < SUSPEND_D_ROW_CAP:
            self.cache.store_raw(
                key, frame, api_name="suspend_d", params=params, fields=SUSPEND_FIELDS,
            )
        return frame, False

    def stock_st_range(self, start: date, end: date) -> tuple[pl.DataFrame | None, bool]:
        """Window-wide stock_st. Incomplete pagination is UNKNOWN, never NORMAL."""
        try:
            frame = self.cache.load_or_query(
                lambda api, params, fields: self.client.query_paginated(api, params, fields),
                "stock_st",
                {"start_date": yyyymmdd(start), "end_date": yyyymmdd(end)},
                ST_FIELDS,
            )
            return frame, True
        except TushareRequestError as exc:
            self.failures.append(FetchFailure("stock_st", None, str(exc)))
            return None, False

    def stock_st(self, symbol: str, start: date, end: date) -> tuple[pl.DataFrame | None, bool]:
        """Return (frame, complete). None/False means UNKNOWN, never NORMAL."""
        try:
            frame = self.cache.load_or_query(
                lambda api, params, fields: self.client.query_paginated(api, params, fields),
                "stock_st",
                {"ts_code": symbol, "start_date": yyyymmdd(start), "end_date": yyyymmdd(end)},
                ST_FIELDS,
            )
            return frame, True
        except TushareRequestError as exc:
            self.failures.append(FetchFailure("stock_st", symbol, str(exc)))
            return None, False

    def stock_st_on_date(self, trade_date: date) -> pl.DataFrame | None:
        return self.try_load(
            "stock_st",
            {"trade_date": yyyymmdd(trade_date)},
            ST_FIELDS,
        )

    def namechange(self, symbol: str) -> pl.DataFrame | None:
        return self.try_load(
            "namechange",
            {"ts_code": symbol},
            NAMECHANGE_FIELDS,
            symbol=symbol,
        )

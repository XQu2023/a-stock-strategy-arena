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
from app.research.tushare.empty_days import (
    DATA_INCONSISTENT_RETRY,
    FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS,
    ST_EMPTY_DAY_ANOMALY,
    StockSTEmptyScan,
    StockSTRecheck,
    classify_zero_days,
)
from app.research.tushare.mapping import (
    UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START,
    parse_tushare_date,
    st_kind_from_row,
    typed_adj_factor_frame,
    typed_daily_basic_frame,
    typed_daily_frame,
    typed_stk_limit_frame,
    yyyymmdd,
)

STOCK_BASIC_FIELDS = "ts_code,symbol,name,market,exchange,list_status,list_date,delist_date"
DAILY_FIELDS = "ts_code,trade_date,open,high,low,close,vol,amount"
ADJ_FIELDS = "ts_code,trade_date,adj_factor"
ST_FIELDS = "ts_code,name,trade_date,type,type_name"
LIMIT_FIELDS = "trade_date,ts_code,pre_close,up_limit,down_limit"
DAILY_BASIC_FIELDS = (
    "ts_code,trade_date,close,turnover_rate,turnover_rate_f,volume_ratio,"
    "pe,pe_ttm,pb,ps,ps_ttm,dv_ratio,dv_ttm,total_share,float_share,free_share,"
    "total_mv,circ_mv"
)
SUSPEND_FIELDS = "ts_code,trade_date,suspend_timing,suspend_type"
CAL_FIELDS = "exchange,cal_date,is_open,pretrade_date"
NAMECHANGE_FIELDS = "ts_code,name,start_date,end_date,change_reason"
SUSPEND_D_ROW_CAP = 5000
STOCK_ST_ROW_CAP = 1000
INCOMPLETE_CAP_HIT = "INCOMPLETE_CAP_HIT"
TRADE_CAL_FAILED = "TRADE_CAL_FAILED"
SUSPEND_DEDUP_KEYS = ("ts_code", "trade_date", "suspend_type", "suspend_timing")
SUSPEND_SORT_KEYS = ("trade_date", "ts_code", "suspend_type", "suspend_timing")
STOCK_ST_DEDUP_KEYS = ("ts_code", "trade_date")
STOCK_ST_SORT_KEYS = ("trade_date", "ts_code")

SuspendPresence = Literal["halted", "not_halted", "unknown"]
StockSTStatus = Literal["ST", "*ST", "risk_warning", "normal", "unknown", "not_applicable"]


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


@dataclass
class StockSTRangeResult:
    """Per-trading-day stock_st pull. Failed/cap-hit days are UNKNOWN, never NORMAL."""

    frame: pl.DataFrame
    complete: bool
    trading_days_expected: int = 0
    trading_days_success: int = 0
    trading_days_failed: int = 0
    trading_days_cap_hit: int = 0
    days_from_cache: int = 0
    days_live: int = 0
    duplicate_rows: int = 0
    empty_success_days: int = 0
    calendar_ok: bool = True
    transport_complete: bool = True
    content_complete: bool = True
    failures: list[FetchFailure] = field(default_factory=list)
    reason: str = ""
    successful_days: set[date] = field(default_factory=set)
    failed_days: set[date] = field(default_factory=set)
    cap_hit_days: set[date] = field(default_factory=set)
    open_days: set[date] = field(default_factory=set)
    open_days_ordered: list[date] = field(default_factory=list)
    day_row_counts: dict[date, int] = field(default_factory=dict)
    suspicious_zero_days: set[date] = field(default_factory=set)
    empty_scan: StockSTEmptyScan | None = None
    rechecks: list[StockSTRecheck] = field(default_factory=list)
    _kind_index: dict[tuple[str, date], str] = field(default_factory=dict, repr=False)

    def status_for(self, symbol: str, trade_date: date) -> StockSTStatus:
        """Fetch-layer ST status for one symbol-day.

        A. content-complete day, symbol in frame → ST / *ST / risk_warning
        B. content-complete day, symbol absent → normal
        C. failed, cap-hit, or suspicious empty day → unknown
        D. not an open trading day → not_applicable

        A successful HTTP empty body is not automatically NORMAL.
        """
        if trade_date not in self.open_days:
            return "not_applicable"
        if trade_date in self.failed_days or trade_date in self.cap_hit_days:
            return "unknown"
        if trade_date in self.suspicious_zero_days:
            return "unknown"
        if trade_date not in self.successful_days:
            return "unknown"
        kind = self._kind_index.get((str(symbol), trade_date))
        if kind in {"ST", "*ST", "risk_warning"}:
            return kind  # type: ignore[return-value]
        return "normal"

    def reasons_for(self, trade_date: date) -> tuple[str, ...]:
        if trade_date in self.suspicious_zero_days:
            return (ST_EMPTY_DAY_ANOMALY,)
        if trade_date in self.failed_days or trade_date in self.cap_hit_days:
            return (self.reason,) if self.reason else ("STOCK_ST_DAY_FAILED",)
        return ()

    def content_ok_days(self) -> set[date]:
        return set(self.successful_days) - set(self.suspicious_zero_days)

    def to_dict(self) -> dict[str, Any]:
        dates = [
            parse_tushare_date(value)
            for value in (self.frame["trade_date"].to_list() if "trade_date" in self.frame.columns else [])
        ]
        known = [day for day in dates if day is not None]
        return {
            "complete": self.complete,
            "row_count": 0 if self.frame is None else int(self.frame.height),
            "date_min": min(known).isoformat() if known else None,
            "date_max": max(known).isoformat() if known else None,
            "trading_days_expected": self.trading_days_expected,
            "trading_days_success": self.trading_days_success,
            "trading_days_failed": self.trading_days_failed,
            "trading_days_cap_hit": self.trading_days_cap_hit,
            "days_from_cache": self.days_from_cache,
            "days_live": self.days_live,
            "duplicate_rows": self.duplicate_rows,
            "empty_success_days": self.empty_success_days,
            "calendar_ok": self.calendar_ok,
            "transport_complete": self.transport_complete,
            "content_complete": self.content_complete,
            "suspicious_zero_days": [day.isoformat() for day in sorted(self.suspicious_zero_days)],
            "reason": self.reason,
            "failures": [item.to_dict() for item in self.failures],
            "empty_scan": None if self.empty_scan is None else self.empty_scan.to_dict(),
            "rechecks": [item.to_dict() for item in self.rechecks],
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


def _is_open_flag(value: object) -> bool:
    if value is True or value == 1:
        return True
    text = str(value or "").strip()
    return text in {"1", "true", "True"}


def _empty_stock_st_frame() -> pl.DataFrame:
    return pl.DataFrame(schema={name: pl.Utf8 for name in ST_FIELDS.split(",")})


def _concat_stock_st_leaves(frames: list[pl.DataFrame]) -> tuple[pl.DataFrame, int, dict[tuple[str, date], str]]:
    nonempty = [frame for frame in frames if not frame.is_empty()]
    if not nonempty:
        return _empty_stock_st_frame(), 0, {}
    combined = concat_api_frames(nonempty)
    for name in ST_FIELDS.split(","):
        if name not in combined.columns:
            combined = combined.with_columns(pl.lit(None, dtype=pl.Utf8).alias(name))
    missing = [name for name in STOCK_ST_DEDUP_KEYS if name not in combined.columns]
    if missing:
        return combined, 0, {}
    before = combined.height
    unique = combined.unique(subset=list(STOCK_ST_DEDUP_KEYS), keep="first", maintain_order=True)
    unique = unique.sort(list(STOCK_ST_SORT_KEYS))
    index: dict[tuple[str, date], str] = {}
    for row in unique.iter_rows(named=True):
        symbol = str(row.get("ts_code") or "")
        day = parse_tushare_date(row.get("trade_date"))
        if not symbol or day is None:
            continue
        index[(symbol, day)] = st_kind_from_row(row.get("name"), row.get("type"))
    return unique, before - unique.height, index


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
    last_stock_st_range: StockSTRangeResult | None = None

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

    def daily_basic(self, symbol: str, start: date, end: date) -> pl.DataFrame | None:
        frame = self.try_load(
            "daily_basic",
            {"ts_code": symbol, "start_date": yyyymmdd(start), "end_date": yyyymmdd(end)},
            DAILY_BASIC_FIELDS,
            symbol=symbol,
        )
        return None if frame is None else typed_daily_basic_frame(frame)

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

    def stock_st_range(self, start: date, end: date) -> StockSTRangeResult:
        """One stock_st query per open SSE/SZSE session. No offset/limit or date span."""
        result = StockSTRangeResult(frame=_empty_stock_st_frame(), complete=True)
        open_days, calendar_ok = self._open_trading_days(start, end)
        result.calendar_ok = calendar_ok
        result.open_days = set(open_days)
        result.open_days_ordered = list(open_days)
        result.trading_days_expected = len(open_days)
        if not calendar_ok:
            cal_failures = [item for item in self.failures if item.api_name == "trade_cal"]
            if cal_failures:
                result.failures.append(cal_failures[-1])
            result.transport_complete = False
            result.complete = False
            result.reason = TRADE_CAL_FAILED
            self.last_stock_st_range = result
            return result
        leaves: list[pl.DataFrame] = []
        for day in open_days:
            try:
                frame, from_cache, day_status = self._load_stock_st_day(day)
            except TushareRequestError as exc:
                self._record_stock_st_day_failure(result, day, str(exc))
                continue
            except Exception as exc:
                self._record_stock_st_day_failure(
                    result, day, f"{type(exc).__name__}: {exc}",
                )
                continue
            if from_cache:
                result.days_from_cache += 1
            else:
                result.days_live += 1
            if day_status == "cap_hit":
                result.cap_hit_days.add(day)
                result.trading_days_cap_hit += 1
                result.complete = False
                result.reason = INCOMPLETE_CAP_HIT
                continue
            result.successful_days.add(day)
            result.trading_days_success += 1
            result.day_row_counts[day] = frame.height
            if frame.height == 0:
                result.empty_success_days += 1
            leaves.append(frame)
        result.frame, result.duplicate_rows, result._kind_index = _concat_stock_st_leaves(leaves)
        self._apply_empty_day_integrity(result)
        self.last_stock_st_range = result
        return result

    def stock_st(self, symbol: str, start: date, end: date) -> tuple[pl.DataFrame | None, bool]:
        """Filter the daily range. Incomplete days stay UNKNOWN, never NORMAL."""
        result = self.stock_st_range(start, end)
        frame = result.frame
        if frame.is_empty() or "ts_code" not in frame.columns:
            return frame, result.complete
        return frame.filter(pl.col("ts_code") == symbol), result.complete

    def stock_st_on_date(self, trade_date: date) -> pl.DataFrame | None:
        try:
            frame, _from_cache, status = self._load_stock_st_day(trade_date)
        except TushareRequestError as exc:
            self.failures.append(FetchFailure("stock_st", None, str(exc)))
            return None
        if status == "cap_hit":
            return None
        return frame

    def _apply_empty_day_integrity(self, result: StockSTRangeResult) -> None:
        scan = classify_zero_days(result.open_days_ordered, result.day_row_counts)
        scan.failed_days = sorted(result.failed_days)
        scan.missing_cache_days = [
            day for day in scan.missing_cache_days
            if day not in result.failed_days and day not in result.cap_hit_days
        ]
        result.empty_scan = scan
        frozen = {day for day in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS if day in result.open_days}
        result.suspicious_zero_days = set(scan.suspicious_zero_days) | frozen
        result.transport_complete = (
            result.calendar_ok
            and result.trading_days_failed == 0
            and result.trading_days_cap_hit == 0
        )
        result.content_complete = not result.suspicious_zero_days
        result.complete = result.transport_complete and result.content_complete
        if (
            result.suspicious_zero_days
            and result.reason not in {TRADE_CAL_FAILED, INCOMPLETE_CAP_HIT}
            and not result.reason
        ):
            result.reason = ST_EMPTY_DAY_ANOMALY

    def scan_stock_st_cache(self, open_days: list[date]) -> StockSTEmptyScan:
        """Read existing daily stock_st cache only. Does not call the API."""
        counts: dict[date, int] = {}
        missing: list[date] = []
        for day in open_days:
            key = cache_key("stock_st", {"trade_date": yyyymmdd(day)}, ST_FIELDS)
            cached = self.cache.load_raw(key)
            if cached is None:
                missing.append(day)
                continue
            counts[day] = cached.height
        scan = classify_zero_days(open_days, counts)
        scan.missing_cache_days = missing
        return scan

    def recheck_stock_st_zero_days(self, days: list[date]) -> list[StockSTRecheck]:
        """Live-recheck only the listed empty days. Never overwrite the original empty cache."""
        out: list[StockSTRecheck] = []
        for day in days:
            cached = self.cache.load_raw(
                cache_key("stock_st", {"trade_date": yyyymmdd(day)}, ST_FIELDS)
            )
            cached_count = 0 if cached is None else cached.height
            try:
                live = self.client.query(
                    "stock_st", {"trade_date": yyyymmdd(day)}, ST_FIELDS,
                )
            except TushareRequestError as exc:
                self.failures.append(FetchFailure("stock_st", None, str(exc)))
                out.append(StockSTRecheck(
                    trade_date=day,
                    cached_count=cached_count,
                    live_count=cached_count,
                    inconsistent=False,
                    reason=str(exc),
                ))
                continue
            inconsistent = live.height > 0
            out.append(StockSTRecheck(
                trade_date=day,
                cached_count=cached_count,
                live_count=live.height,
                inconsistent=inconsistent,
                reason=DATA_INCONSISTENT_RETRY if inconsistent else ST_EMPTY_DAY_ANOMALY,
            ))
        return out

    def _open_trading_days(self, start: date, end: date) -> tuple[list[date], bool]:
        """SSE calendar (same A-share sessions as SZSE). Never substitute weekdays."""
        params = {
            "exchange": "SSE",
            "start_date": yyyymmdd(start),
            "end_date": yyyymmdd(end),
        }
        frame = self.cache.load_raw(cache_key("trade_cal", params, CAL_FIELDS))
        if frame is None and start > UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START:
            archive = {
                "exchange": "SSE",
                "start_date": yyyymmdd(UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START),
                "end_date": yyyymmdd(end),
            }
            frame = self.cache.load_raw(cache_key("trade_cal", archive, CAL_FIELDS))
        if frame is None:
            frame = self.try_load("trade_cal", params, CAL_FIELDS)
        if frame is None:
            return [], False
        if frame.is_empty():
            return [], True
        if "cal_date" not in frame.columns or "is_open" not in frame.columns:
            return [], False
        days: list[date] = []
        for row in frame.iter_rows(named=True):
            if not _is_open_flag(row.get("is_open")):
                continue
            parsed = parse_tushare_date(row.get("cal_date"))
            if parsed is None or parsed < start or parsed > end:
                continue
            days.append(parsed)
        return sorted(set(days)), True

    def _record_stock_st_day_failure(
        self, result: StockSTRangeResult, day: date, reason: str,
    ) -> None:
        token = getattr(self.client, "_token", None)
        if token:
            reason = str(reason).replace(str(token), "<redacted>")
        failure = FetchFailure("stock_st", None, reason)
        self.failures.append(failure)
        result.failures.append(failure)
        result.failed_days.add(day)
        result.trading_days_failed += 1
        result.complete = False
        if not result.reason:
            result.reason = reason

    def _load_stock_st_day(self, trade_date: date) -> tuple[pl.DataFrame, bool, str]:
        params = {"trade_date": yyyymmdd(trade_date)}
        key = cache_key("stock_st", params, ST_FIELDS)
        cached = self.cache.load_raw(key)
        if cached is not None:
            return cached, True, "complete"
        frame = self.client.query("stock_st", params, ST_FIELDS)
        if frame.height >= STOCK_ST_ROW_CAP:
            return frame, False, "cap_hit"
        self.cache.store_raw(
            key, frame, api_name="stock_st", params=params, fields=ST_FIELDS,
        )
        return frame, False, "complete"

    def namechange(self, symbol: str) -> pl.DataFrame | None:
        return self.try_load(
            "namechange",
            {"ts_code": symbol},
            NAMECHANGE_FIELDS,
            symbol=symbol,
        )

"""Tushare HTTP client. Token is read only from TUSHARE_TOKEN."""
from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx
import polars as pl

TUSHARE_URL = "http://api.tushare.pro"
DEFAULT_TIMEOUT = 60.0
MAX_ATTEMPTS = 5
RATE_LIMIT_SLEEP = 0.35
_TOKEN_KEYS = frozenset({"token", "TUSHARE_TOKEN"})


class TushareRequestError(RuntimeError):
    """API call failed after retries. Message must never include the token."""


class TokenMissingError(RuntimeError):
    """Live audit cannot start without os.environ['TUSHARE_TOKEN']."""


def require_token() -> str:
    token = os.environ.get("TUSHARE_TOKEN")
    if token is None or not str(token).strip():
        raise TokenMissingError("TUSHARE_TOKEN is missing")
    return str(token).strip()


def sanitize(payload: Mapping[str, Any] | None) -> dict[str, Any]:
    """Drop token-like keys before any logging or cache metadata."""
    if not payload:
        return {}
    return {
        str(key): value
        for key, value in payload.items()
        if str(key) not in _TOKEN_KEYS
    }


def format_tushare_error(code: int, msg: object, token: str | None = None) -> str:
    """Keep Tushare code + original msg. Never include the token."""
    text = str(msg or "").strip()
    if token:
        text = text.replace(str(token), "<redacted>")
    if text:
        return f"tushare_code_{code}: {text}"
    return f"tushare_code_{code}"


def _retry_sleep(attempt: int, retryable_hint: bool) -> float:
    base = 1.0 if retryable_hint else 0.5
    return min(32.0, base * (2 ** attempt))


@dataclass
class ApiCallRecord:
    api_name: str
    params: dict[str, Any]
    ok: bool
    attempts: int
    row_count: int = 0
    error: str | None = None
    retryable: bool = False
    elapsed_ms: int = 0


Transport = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass
class TushareClient:
    """POST JSON to api.tushare.pro. Never logs or stores the token."""

    transport: Transport | None = None
    timeout: float = DEFAULT_TIMEOUT
    max_attempts: int = MAX_ATTEMPTS
    min_interval: float = RATE_LIMIT_SLEEP
    _token: str | None = None
    _last_call_at: float = field(default=0.0, repr=False)
    records: list[ApiCallRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.transport is None:
            self._token = require_token()

    def query(
        self,
        api_name: str,
        params: Mapping[str, Any] | None = None,
        fields: str = "",
    ) -> pl.DataFrame:
        safe_params = sanitize(params)
        payload: dict[str, Any] = {
            "api_name": api_name,
            "params": dict(params or {}),
            "fields": fields,
        }
        if self.transport is None:
            payload["token"] = self._token
        started = time.perf_counter()
        last_error = "unknown"
        retryable = False
        for attempt in range(self.max_attempts):
            self._respect_rate_limit()
            try:
                body = self._post(payload)
            except (httpx.TimeoutException, httpx.ConnectError, httpx.TransportError) as exc:
                last_error = type(exc).__name__
                retryable = True
                if attempt + 1 >= self.max_attempts:
                    break
                if self.min_interval > 0:
                    time.sleep(_retry_sleep(attempt, True))
                continue
            code = int(body.get("code", -1))
            msg = str(body.get("msg") or "")
            if code == 0:
                frame = _items_to_frame(body.get("data") or {})
                self.records.append(ApiCallRecord(
                    api_name=api_name,
                    params=safe_params,
                    ok=True,
                    attempts=attempt + 1,
                    row_count=frame.height,
                    elapsed_ms=int((time.perf_counter() - started) * 1000),
                ))
                return frame
            last_error = format_tushare_error(code, msg, self._token)
            retryable = code in {40203, -2002} or "limit" in msg.lower()
            if not retryable or attempt + 1 >= self.max_attempts:
                break
            if self.min_interval > 0:
                time.sleep(_retry_sleep(attempt, True))
        record = ApiCallRecord(
            api_name=api_name,
            params=safe_params,
            ok=False,
            attempts=self.max_attempts,
            error=last_error,
            retryable=retryable,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )
        self.records.append(record)
        raise TushareRequestError(
            f"{api_name} failed after {self.max_attempts} attempts: {last_error}"
        )

    def query_paginated(
        self,
        api_name: str,
        params: Mapping[str, Any] | None = None,
        fields: str = "",
        *,
        limit: int = 1000,
        max_pages: int = 200,
    ) -> pl.DataFrame:
        """Paginate offset/limit. Incomplete pagination is a failure, not NORMAL."""
        frames: list[pl.DataFrame] = []
        offset = 0
        for _ in range(max_pages):
            page_params = dict(params or {})
            page_params["limit"] = limit
            page_params["offset"] = offset
            page = self.query(api_name, page_params, fields)
            frames.append(page)
            if page.height < limit:
                break
            offset += limit
        else:
            raise TushareRequestError(
                f"{api_name} pagination exceeded {max_pages} pages; coverage incomplete"
            )
        if not frames:
            return pl.DataFrame()
        return concat_api_frames(frames)

    def failure_counts(self) -> dict[str, int]:
        failed = [item for item in self.records if not item.ok]
        timeouts = sum(1 for item in failed if item.error == "TimeoutException")
        return {
            "calls": len(self.records),
            "failures": len(failed),
            "timeouts": timeouts,
            "retryable_failures": sum(1 for item in failed if item.retryable),
        }

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.transport is not None:
            return self.transport(sanitize(payload) | {"api_name": payload["api_name"]})
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(TUSHARE_URL, json=payload)
            response.raise_for_status()
            data = response.json()
        if not isinstance(data, dict):
            raise TushareRequestError("tushare returned a non-object body")
        return data

    def _respect_rate_limit(self) -> None:
        if self.min_interval <= 0:
            return
        now = time.monotonic()
        wait = self.min_interval - (now - self._last_call_at)
        if wait > 0:
            time.sleep(wait)
        self._last_call_at = time.monotonic()


def _items_to_frame(data: Mapping[str, Any]) -> pl.DataFrame:
    """Build a frame from Tushare fields/items without sampling-based schema inference.

    Mixed textual/status/time-window columns stay Utf8. Homogeneous numeric
    columns stay numeric. All-null columns are Utf8 so later pages can concat.
    """
    fields = [str(name) for name in (data.get("fields") or [])]
    items = data.get("items") or []
    if not fields:
        return pl.DataFrame()
    columns: list[list[Any]] = [[] for _ in fields]
    for item in items:
        if not isinstance(item, (list, tuple)):
            continue
        for idx in range(len(fields)):
            columns[idx].append(item[idx] if idx < len(item) else None)
    if all(len(col) == 0 for col in columns):
        return pl.DataFrame(schema={name: pl.Utf8 for name in fields})
    series = {
        name: pl.Series(name, _prepare_raw_values(values, dtype), dtype=dtype)
        for name, values, dtype in (
            (name, values, _infer_raw_dtype(values))
            for name, values in zip(fields, columns, strict=True)
        )
    }
    return pl.DataFrame(series)


def concat_api_frames(frames: Sequence[pl.DataFrame]) -> pl.DataFrame:
    """Concat paginated API frames after promoting incompatible dtypes."""
    if not frames:
        return pl.DataFrame()
    nonempty = [frame for frame in frames if not frame.is_empty()]
    if not nonempty:
        return frames[0]
    if len(nonempty) == 1:
        return nonempty[0]
    columns = list(dict.fromkeys(name for frame in nonempty for name in frame.columns))
    target = {
        name: _common_raw_dtype(
            [frame.schema[name] for frame in nonempty if name in frame.schema]
        )
        for name in columns
    }
    aligned = []
    for frame in nonempty:
        exprs = []
        for name in columns:
            dtype = target[name]
            if name in frame.columns:
                exprs.append(pl.col(name).cast(dtype, strict=True))
            else:
                exprs.append(pl.lit(None, dtype=dtype).alias(name))
        aligned.append(frame.select(exprs))
    return pl.concat(aligned, how="vertical")


def _infer_raw_dtype(values: list[Any]) -> pl.DataType:
    seen_str = False
    seen_int = False
    seen_float = False
    seen_bool = False
    seen_other = False
    for value in values:
        if value is None:
            continue
        if isinstance(value, bool):
            seen_bool = True
        elif isinstance(value, int):
            seen_int = True
        elif isinstance(value, float):
            seen_float = True
        elif isinstance(value, str):
            seen_str = True
        else:
            seen_other = True
    mixed_kinds = sum([seen_str, seen_int or seen_float, seen_bool, seen_other])
    if seen_str or seen_other or mixed_kinds > 1:
        return pl.Utf8
    if seen_bool:
        return pl.Boolean
    if seen_float:
        return pl.Float64
    if seen_int:
        return pl.Int64
    return pl.Utf8


def _prepare_raw_values(values: list[Any], dtype: pl.DataType) -> list[Any]:
    if dtype == pl.Utf8:
        prepared: list[Any] = []
        for value in values:
            if value is None:
                prepared.append(None)
            elif isinstance(value, str):
                prepared.append(value)
            elif isinstance(value, bool):
                prepared.append("true" if value else "false")
            else:
                prepared.append(str(value))
        return prepared
    if dtype == pl.Float64:
        return [None if value is None else float(value) for value in values]
    if dtype == pl.Int64:
        return [None if value is None else int(value) for value in values]
    return values


def _is_string_dtype(dtype: pl.DataType) -> bool:
    return dtype == pl.Utf8 or dtype == pl.String


def _common_raw_dtype(dtypes: list[pl.DataType]) -> pl.DataType:
    unique = {dtype for dtype in dtypes if dtype != pl.Null}
    if not unique:
        return pl.Utf8
    if any(_is_string_dtype(dtype) for dtype in unique):
        return pl.Utf8
    if all(dtype.is_numeric() for dtype in unique):
        if any(dtype in {pl.Float32, pl.Float64} for dtype in unique):
            return pl.Float64
        return pl.Int64
    return pl.Utf8

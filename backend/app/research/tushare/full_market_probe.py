"""Small live probes for full-market fill. Refuses to run without TUSHARE_TOKEN."""
from __future__ import annotations

import json
import time
from datetime import date
from typing import Any

import polars as pl

from app.research.tushare.cache import ResearchCache
from app.research.tushare.client import TokenMissingError, TushareClient, require_token
from app.research.tushare.fetch import (
    ADJ_FIELDS,
    DAILY_BASIC_FIELDS,
    DAILY_FIELDS,
    LIMIT_FIELDS,
)
from app.research.tushare.full_market_fill import (
    FETCH_END,
    FETCH_START,
)
from app.research.tushare.mapping import yyyymmdd

PROBE_AUDIT = "full_market_fill_probe"

# Deterministic panel. Membership dates come from Phase 3.2.0 red-team.
PROBE_SYMBOLS: tuple[tuple[str, str], ...] = (
    ("600000.SH", "old_main"),
    ("300001.SZ", "chinext"),
    ("688029.SH", "star"),
    ("920640.BJ", "bj"),
    ("002018.SZ", "later_delisted_early"),
    ("002878.SZ", "ipo_2017"),
)
DELISTED_PROBE: tuple[tuple[str, str], ...] = (
    ("002018.SZ", "early_delisted"),
    ("002502.SZ", "st_before_delist_recent"),
    ("000730.SZ", "pre_window_delisted_control"),
    ("600297.SH", "mid_late_delisted"),
    ("002502.SZ", "delisting_sentinel_candidate"),
)
IPO_PROBE: tuple[tuple[str, str], ...] = (
    ("002878.SZ", "ipo_2017"),
    ("688679.SH", "ipo_2020_star"),
    ("688029.SH", "star_ipo"),
    ("920065.BJ", "bj_ipo_2026"),
    ("601026.SH", "ipo_2025"),
)

SHORT_START = date(2024, 1, 2)
SHORT_END = date(2024, 1, 31)
YEAR_START = date(2024, 1, 2)
YEAR_END = date(2024, 12, 31)
ONE_DAY = date(2024, 6, 3)

LOCAL_PROBE_COMMANDS = [
    "cd /Users/user/Desktop/a-stock-strategy-arena/backend",
    "export TUSHARE_TOKEN='<your token>'   # do not commit; do not echo",
    "PYTHONPATH=. .venv/bin/python -m app.research.tushare.full_market_probe",
    "PYTHONPATH=. .venv/bin/python -m app.research.tushare.full_market_fill",
]


def _summarize(frame: pl.DataFrame | None) -> dict[str, Any]:
    if frame is None:
        return {"rows": 0, "date_min": None, "date_max": None, "schema": []}
    dates = []
    if "trade_date" in frame.columns:
        dates = [str(v) for v in frame["trade_date"].to_list() if v is not None]
    return {
        "rows": int(frame.height),
        "date_min": min(dates) if dates else None,
        "date_max": max(dates) if dates else None,
        "schema": list(frame.columns),
        "null_counts": {
            name: int(frame[name].null_count()) for name in frame.columns
        },
    }


def _query_timed(client: TushareClient, api: str, params: dict[str, Any], fields: str) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        frame = client.query(api, params, fields)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        record = client.records[-1] if client.records else None
        summary = _summarize(frame)
        summary.update({
            "ok": True,
            "api": api,
            "params": params,
            "elapsed_ms": elapsed_ms,
            "api_code": 0,
            "attempts": None if record is None else record.attempts,
        })
        return summary
    except Exception as exc:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        record = client.records[-1] if client.records else None
        return {
            "ok": False,
            "api": api,
            "params": params,
            "rows": 0,
            "elapsed_ms": elapsed_ms,
            "error": str(exc),
            "api_code": None if record is None else record.error,
            "attempts": None if record is None else record.attempts,
        }


def _pagination_probe(client: TushareClient, api: str, params: dict[str, Any], fields: str) -> dict[str, Any]:
    limit = 100
    p0 = dict(params)
    p0["limit"] = limit
    p0["offset"] = 0
    p1 = dict(params)
    p1["limit"] = limit
    p1["offset"] = limit
    first = _query_timed(client, api, p0, fields)
    second = _query_timed(client, api, p1, fields)
    supported = False
    if first.get("ok") and second.get("ok"):
        same_page = (
            first.get("rows") == second.get("rows")
            and first.get("date_min") == second.get("date_min")
        )
        supported = (not same_page) and int(first.get("rows") or 0) >= limit
    return {
        "api": api,
        "limit_param_accepted": first.get("ok") is True,
        "offset_changes_payload": supported,
        "page0": {k: first.get(k) for k in ("ok", "rows", "date_min", "date_max", "elapsed_ms", "error")},
        "page1": {k: second.get(k) for k in ("ok", "rows", "date_min", "date_max", "elapsed_ms", "error")},
        "supports_offset": _live_flag(supported, first.get("ok")),
        "supports_limit": _live_flag(first.get("ok") is True, first.get("ok")),
    }


def _live_flag(value: bool, ok: object) -> str:
    if not ok:
        return "LIVE_FAILED"
    return "yes" if value else "no"


def run_live_probes(*, client: TushareClient | None = None) -> dict[str, Any]:
    require_token()
    client = client or TushareClient()
    windows = {
        "short": (SHORT_START, SHORT_END),
        "year": (YEAR_START, YEAR_END),
        "long": (FETCH_START, FETCH_END),
    }
    apis = {
        "daily": DAILY_FIELDS,
        "adj_factor": ADJ_FIELDS,
        "stk_limit": LIMIT_FIELDS,
        "daily_basic": DAILY_BASIC_FIELDS,
    }
    symbol_results: dict[str, Any] = {}
    for symbol, role in PROBE_SYMBOLS:
        symbol_results[symbol] = {"role": role, "apis": {}}
        for api, fields in apis.items():
            per_window = {}
            for name, (start, end) in windows.items():
                per_window[name] = _query_timed(
                    client, api,
                    {"ts_code": symbol, "start_date": yyyymmdd(start), "end_date": yyyymmdd(end)},
                    fields,
                )
            long_rows = int((per_window["long"] or {}).get("rows") or 0)
            year_rows = int((per_window["year"] or {}).get("rows") or 0)
            short_rows = int((per_window["short"] or {}).get("rows") or 0)
            truncated = bool(
                per_window["long"].get("ok")
                and per_window["year"].get("ok")
                and long_rows > 0
                and long_rows == year_rows
                and year_rows > short_rows
            )
            symbol_results[symbol]["apis"][api] = {
                "windows": per_window,
                "possible_long_window_cap": truncated,
            }

    pagination = {}
    sample = PROBE_SYMBOLS[0][0]
    for api, fields in apis.items():
        pagination[api] = _pagination_probe(
            client, api,
            {"ts_code": sample, "start_date": yyyymmdd(YEAR_START), "end_date": yyyymmdd(YEAR_END)},
            fields,
        )

    daily_basic = {
        "A_single_day_full_market": _query_timed(
            client, "daily_basic",
            {"trade_date": yyyymmdd(ONE_DAY)},
            DAILY_BASIC_FIELDS,
        ),
        "B_symbol_1m": _query_timed(
            client, "daily_basic",
            {"ts_code": sample, "start_date": yyyymmdd(SHORT_START), "end_date": yyyymmdd(SHORT_END)},
            DAILY_BASIC_FIELDS,
        ),
        "C_symbol_1y": _query_timed(
            client, "daily_basic",
            {"ts_code": sample, "start_date": yyyymmdd(YEAR_START), "end_date": yyyymmdd(YEAR_END)},
            DAILY_BASIC_FIELDS,
        ),
        "D_symbol_long": _query_timed(
            client, "daily_basic",
            {"ts_code": sample, "start_date": yyyymmdd(FETCH_START), "end_date": yyyymmdd(FETCH_END)},
            DAILY_BASIC_FIELDS,
        ),
        "E_later_delisted": _query_timed(
            client, "daily_basic",
            {"ts_code": "002018.SZ", "start_date": yyyymmdd(FETCH_START), "end_date": yyyymmdd(FETCH_END)},
            DAILY_BASIC_FIELDS,
        ),
        "F_ipo": _query_timed(
            client, "daily_basic",
            {"ts_code": "002878.SZ", "start_date": yyyymmdd(FETCH_START), "end_date": yyyymmdd(FETCH_END)},
            DAILY_BASIC_FIELDS,
        ),
    }
    db_perm = daily_basic["A_single_day_full_market"]
    daily_basic_permission = "PASS" if db_perm.get("ok") else "DAILY_BASIC_PERMISSION_FAIL"

    delisted = {}
    for symbol, role in DELISTED_PROBE:
        delisted[f"{symbol}:{role}"] = {
            api: _query_timed(
                client, api,
                {"ts_code": symbol, "start_date": "20170101", "end_date": yyyymmdd(FETCH_END)},
                fields,
            )
            for api, fields in apis.items()
        }

    ipo = {}
    for symbol, role in IPO_PROBE:
        ipo[symbol] = {
            "role": role,
            **{
                api: _query_timed(
                    client, api,
                    {"ts_code": symbol, "start_date": "20170101", "end_date": yyyymmdd(FETCH_END)},
                    fields,
                )
                for api, fields in apis.items()
            },
        }

    payload = {
        "kind": PROBE_AUDIT,
        "token_available": True,
        "probe_symbols": [{"symbol": s, "role": r} for s, r in PROBE_SYMBOLS],
        "results": symbol_results,
        "pagination": pagination,
        "daily_basic": daily_basic,
        "daily_basic_permission": daily_basic_permission,
        "later_delisted_probe": delisted,
        "ipo_probe": ipo,
        "full_download_started": False,
    }
    ResearchCache.default().write_audit(PROBE_AUDIT, payload)
    return payload


def token_missing_payload() -> dict[str, Any]:
    payload = {
        "kind": PROBE_AUDIT,
        "token_available": False,
        "verdict": "TOKEN_MISSING",
        "live_probes_run": False,
        "commands": LOCAL_PROBE_COMMANDS,
        "full_download_started": False,
    }
    ResearchCache.default().write_audit(PROBE_AUDIT, payload)
    return payload


def main() -> int:
    try:
        require_token()
    except TokenMissingError:
        payload = token_missing_payload()
        print(json.dumps({
            "verdict": "TOKEN_MISSING",
            "commands": payload["commands"],
        }, indent=2))
        return 2
    payload = run_live_probes()
    print(json.dumps({
        "token_available": True,
        "daily_basic_permission": payload.get("daily_basic_permission"),
        "pagination": {
            api: {k: v.get(k) for k in ("supports_offset", "supports_limit", "limit_param_accepted")}
            for api, v in (payload.get("pagination") or {}).items()
        },
    }, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

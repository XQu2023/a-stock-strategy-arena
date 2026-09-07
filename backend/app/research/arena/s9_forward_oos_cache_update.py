"""Forward-only genuine Tushare cache update after the frozen historical end.

Does not rewrite 2016-01-01..2026-08-18 fill files. Does not change S9,
Practical V1, thresholds, or load_selection_market. No mocked bars.
"""
from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta
from typing import Any

import polars as pl

from app.market_time import CN_TZ, cn_now, cn_today
from app.research.arena.s9_forward_oos_v1_spec import FROZEN_HISTORICAL_END, STUDY_ID
from app.research.tushare.cache import ResearchCache, cache_key
from app.research.tushare.client import (
    TokenMissingError,
    TushareClient,
    TushareRequestError,
    require_token,
)
from app.research.tushare.dynamic_universe import listed_mask, members_from_stock_basic
from app.research.tushare.fetch import (
    ADJ_FIELDS,
    CAL_FIELDS,
    DAILY_BASIC_FIELDS,
    DAILY_FIELDS,
    ST_FIELDS,
    STOCK_ST_ROW_CAP,
    TushareFetcher,
)
from app.research.tushare.mapping import (
    UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START,
    parse_tushare_date,
    typed_adj_factor_frame,
    typed_daily_basic_frame,
    typed_daily_frame,
    yyyymmdd,
)
from app.research.tushare.pit_validation import FROZEN_STAGE_B_START

AUDIT = "s9_forward_oos_cache_update"
FORWARD_APIS = ("daily", "adj_factor", "daily_basic", "stock_st")


def latest_completed_session_as_of(*, now: datetime | None = None) -> date:
    """Last calendar date whose A-share session can be complete. Not a weekday substitute."""
    current = now or cn_now()
    current = current.replace(tzinfo=CN_TZ) if current.tzinfo is None else current.astimezone(CN_TZ)
    day = current.date()
    if current.timetz().replace(tzinfo=None) < time(15, 0):
        return day - timedelta(days=1)
    return day


def calendar_params(end: date) -> dict[str, str]:
    return {
        "exchange": "SSE",
        "start_date": yyyymmdd(UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START),
        "end_date": yyyymmdd(end),
    }


def cross_section_params(day: date) -> dict[str, str]:
    return {"trade_date": yyyymmdd(day)}


def cross_section_daily_key(day: date) -> str:
    return cache_key("daily", cross_section_params(day), DAILY_FIELDS)


def _open_days(frame: pl.DataFrame | None, start: date, end: date) -> list[date]:
    if frame is None or frame.is_empty() or "cal_date" not in frame.columns:
        return []
    has_open = "is_open" in frame.columns
    days: list[date] = []
    for row in frame.iter_rows(named=True):
        if has_open and row.get("is_open") not in {1, "1"}:
            continue
        parsed = parse_tushare_date(row.get("cal_date"))
        if parsed is None or parsed < start or parsed > end:
            continue
        days.append(parsed)
    return sorted(set(days))


def _record_call(
    calls: list[dict[str, Any]],
    *,
    api: str,
    params: dict[str, str],
    ok: bool,
    rows: int,
    from_cache: bool,
    error: str | None = None,
) -> None:
    item: dict[str, Any] = {
        "api": api,
        "params": dict(params),
        "ok": ok,
        "rows": int(rows),
        "from_cache": from_cache,
    }
    if error:
        item["error"] = error
    calls.append(item)


def _load_or_fetch(
    cache: ResearchCache,
    client: TushareClient,
    *,
    api: str,
    params: dict[str, str],
    fields: str,
    calls: list[dict[str, Any]],
    failures: list[str],
) -> tuple[pl.DataFrame | None, bool]:
    key = cache_key(api, params, fields)
    cached = cache.load_raw(key)
    if cached is not None:
        _record_call(
            calls, api=api, params=params, ok=True, rows=cached.height, from_cache=True,
        )
        return cached, True
    try:
        frame = client.query(api, params, fields)
    except TushareRequestError as exc:
        _record_call(
            calls, api=api, params=params, ok=False, rows=0, from_cache=False, error=str(exc),
        )
        failures.append(f"{api}:{json.dumps(params, sort_keys=True)}:{exc}")
        return None, False
    _record_call(
        calls, api=api, params=params, ok=True, rows=frame.height, from_cache=False,
    )
    return frame, False


def update_forward_market_cache(
    *,
    cache: ResearchCache | None = None,
    client: TushareClient | None = None,
    as_of: date | None = None,
) -> dict[str, Any]:
    """Fetch genuine post-cutoff sessions into new cache keys. Never mock empty bars."""
    cache = cache or ResearchCache.default()
    own_client = client is None
    if client is None:
        require_token()
        client = TushareClient()
    as_of = as_of or latest_completed_session_as_of()
    calls: list[dict[str, Any]] = []
    failures: list[str] = []
    missing: list[str] = []
    cal_params = calendar_params(as_of)
    cal, cal_cached = _load_or_fetch(
        cache, client, api="trade_cal", params=cal_params, fields=CAL_FIELDS,
        calls=calls, failures=failures,
    )
    if cal is not None and not cal_cached:
        cache.store_raw(
            cache_key("trade_cal", cal_params, CAL_FIELDS),
            cal,
            api_name="trade_cal",
            params=cal_params,
            fields=CAL_FIELDS,
        )
    open_through = _open_days(
        cal, UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START, as_of,
    )
    calendar_through = open_through[-1].isoformat() if open_through else None
    candidates = [day for day in open_through if day > FROZEN_HISTORICAL_END]
    dummy = TushareClient(
        transport=lambda _: (_ for _ in ()).throw(TushareRequestError("cache-only")),
        min_interval=0,
        max_attempts=1,
    )
    members = members_from_stock_basic(TushareFetcher(dummy, cache).stock_basic())
    expected_symbols = [member.symbol for member in members]
    expected_set = set(expected_symbols)
    per_day: list[dict[str, Any]] = []
    daily_through: date | None = None
    updated_symbols: set[str] = set()
    for day in candidates:
        row: dict[str, Any] = {
            "date": day.isoformat(),
            "listed_expected": 0,
            "daily_rows": 0,
            "daily_universe_hits": 0,
            "missing_listed_daily": [],
            "status": "pending",
        }
        listed = listed_mask(
            members, [day], study_start=FROZEN_STAGE_B_START, study_end=day,
        )
        listed_syms = [members[j].symbol for j in range(len(members)) if bool(listed[0, j])]
        row["listed_expected"] = len(listed_syms)
        frames: dict[str, pl.DataFrame | None] = {}
        available = True
        for api, fields, typer in (
            ("daily", DAILY_FIELDS, typed_daily_frame),
            ("adj_factor", ADJ_FIELDS, typed_adj_factor_frame),
            ("daily_basic", DAILY_BASIC_FIELDS, typed_daily_basic_frame),
            ("stock_st", ST_FIELDS, None),
        ):
            params = cross_section_params(day)
            frame, from_cache = _load_or_fetch(
                cache, client, api=api, params=params, fields=fields,
                calls=calls, failures=failures,
            )
            if frame is None:
                available = False
                row[f"{api}_status"] = "failed"
                continue
            if api == "stock_st" and frame.height >= STOCK_ST_ROW_CAP:
                failures.append(f"stock_st_cap_hit:{day.isoformat()}:{frame.height}")
                row["stock_st_status"] = "cap_hit"
                available = False
                continue
            typed = frame if typer is None else typer(frame)
            if api in {"daily", "adj_factor", "daily_basic"} and typed.height == 0:
                missing.append(f"{api}_empty:{day.isoformat()}")
                row[f"{api}_status"] = "empty"
                available = False
                continue
            if not from_cache:
                cache.store_raw(
                    cache_key(api, params, fields),
                    typed,
                    api_name=api,
                    params=params,
                    fields=fields,
                )
            frames[api] = typed
            row[f"{api}_rows"] = int(typed.height)
            row[f"{api}_status"] = "ok"
        daily = frames.get("daily")
        if daily is None or daily.is_empty() or "ts_code" not in daily.columns:
            if daily is not None and daily.is_empty():
                missing.append(f"daily_empty:{day.isoformat()}")
                row["status"] = "empty_not_cached_as_complete"
            else:
                row["status"] = "failed"
            per_day.append(row)
            continue
        codes = [str(code) for code in daily["ts_code"].to_list() if code]
        hits = [code for code in codes if code in expected_set]
        updated_symbols.update(hits)
        listed_missing = sorted(set(listed_syms) - set(codes))
        row["daily_rows"] = int(daily.height)
        row["daily_universe_hits"] = len(hits)
        row["missing_listed_daily"] = listed_missing
        if listed_missing:
            missing.append(f"listed_without_daily:{day.isoformat()}:{len(listed_missing)}")
        for api in ("adj_factor", "daily_basic"):
            frame = frames.get(api)
            if frame is None or frame.is_empty():
                missing.append(f"{api}_empty:{day.isoformat()}")
        if not available:
            row["status"] = "incomplete"
        else:
            row["status"] = "updated"
            daily_through = day if daily_through is None else max(daily_through, day)
        per_day.append(row)
    payload = {
        "study_id": STUDY_ID,
        "kind": AUDIT,
        "mocked": False,
        "rewrote_frozen_fill_files": False,
        "as_of_completed_session": as_of.isoformat(),
        "cn_today": cn_today().isoformat(),
        "frozen_historical_end": FROZEN_HISTORICAL_END.isoformat(),
        "trade_calendar_updated_through": calendar_through,
        "daily_data_updated_through": None if daily_through is None else daily_through.isoformat(),
        "forward_candidate_dates": [day.isoformat() for day in candidates],
        "symbols_expected": len(expected_symbols),
        "symbols_successfully_updated": len(updated_symbols),
        "failures": failures,
        "missing_data": missing,
        "source_calls_made": len(calls),
        "source_calls": calls,
        "per_day": per_day,
        "live_client": own_client,
    }
    path = cache.write_audit(AUDIT, payload)
    payload["artifact_path"] = str(path)
    cache.write_audit(AUDIT, payload)
    return payload


def main() -> None:
    try:
        payload = update_forward_market_cache()
    except TokenMissingError:
        cache = ResearchCache.default()
        payload = {
            "study_id": STUDY_ID,
            "kind": AUDIT,
            "status": "TOKEN_MISSING",
            "mocked": False,
            "rewrote_frozen_fill_files": False,
            "trade_calendar_updated_through": None,
            "daily_data_updated_through": None,
            "symbols_expected": None,
            "symbols_successfully_updated": 0,
            "failures": ["TUSHARE_TOKEN is missing"],
            "missing_data": ["live_fetch_not_started"],
            "source_calls_made": 0,
            "source_calls": [],
        }
        path = cache.write_audit(AUDIT, payload)
        payload["artifact_path"] = str(path)
        cache.write_audit(AUDIT, payload)
        print(json.dumps({
            "status": "TOKEN_MISSING",
            "artifact": payload["artifact_path"],
        }, ensure_ascii=False))
        raise SystemExit(2) from None
    print(json.dumps({
        "status": "ok" if not payload.get("failures") else "partial",
        "trade_calendar_updated_through": payload.get("trade_calendar_updated_through"),
        "daily_data_updated_through": payload.get("daily_data_updated_through"),
        "symbols_expected": payload.get("symbols_expected"),
        "symbols_successfully_updated": payload.get("symbols_successfully_updated"),
        "failures": payload.get("failures"),
        "missing_data": payload.get("missing_data"),
        "source_calls_made": payload.get("source_calls_made"),
        "artifact": payload.get("artifact_path"),
    }, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()

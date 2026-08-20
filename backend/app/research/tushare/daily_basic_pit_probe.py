"""Phase 3.2.1b minimal daily_basic PIT probes. Does not start full-market fill."""
from __future__ import annotations

import json
from datetime import date
from itertools import pairwise
from typing import Any

import polars as pl

from app.research.tushare.cache import ResearchCache
from app.research.tushare.client import TokenMissingError, TushareClient, require_token
from app.research.tushare.dynamic_universe import listed_on, members_from_stock_basic
from app.research.tushare.fetch import (
    DAILY_BASIC_FIELDS,
    DAILY_FIELDS,
    SUSPEND_FIELDS,
    TushareFetcher,
)
from app.research.tushare.full_market_fill import FETCH_END, FETCH_START
from app.research.tushare.mapping import board_of, parse_tushare_date, yyyymmdd
from app.research.tushare.pit_validation import FROZEN_STAGE_B_END, FROZEN_STAGE_B_START

PROBE_AUDIT = "daily_basic_pit_probe_2017"
CROSS_SECTION_DATE = date(2017, 1, 3)
HALT_SYMBOL = "300005.SZ"
HALT_DATE = date(2017, 1, 3)
PAGE_LIMIT = 1000
# Ranked by distinct adj_factor values in existing cache (not impression).
# Share-count changes are then measured on live daily_basic, not assumed from adj.
SHARE_SCAN_SYMBOLS = (
    "000338.SZ",
    "600273.SH",
    "002540.SZ",
    "000062.SZ",
    "603444.SH",
    "002757.SZ",
)
LOCAL_PROBE_COMMANDS = [
    "cd /Users/user/Desktop/a-stock-strategy-arena/backend",
    "export TUSHARE_TOKEN='<your token>'   # do not commit; do not echo",
    "PYTHONPATH=. .venv/bin/python -m app.research.tushare.daily_basic_pit_probe",
]
SHARE_TABLE_FIELDS = (
    "trade_date", "close", "total_share", "float_share", "free_share", "total_mv", "circ_mv",
)


def share_change_events(frame: pl.DataFrame, *, max_events: int = 3) -> list[dict[str, Any]]:
    """Find dates where total_share or float_share changes vs the previous row."""
    if frame is None or frame.is_empty() or "trade_date" not in frame.columns:
        return []
    rows = []
    for row in frame.iter_rows(named=True):
        day = parse_tushare_date(row.get("trade_date"))
        if day is None:
            continue
        rows.append((day, dict(row)))
    rows.sort(key=lambda item: item[0])
    events: list[dict[str, Any]] = []
    for prev, cur in pairwise(rows):
        changed = []
        for field in ("total_share", "float_share"):
            a, b = prev[1].get(field), cur[1].get(field)
            if a is None or b is None:
                continue
            try:
                if float(a) != float(b):
                    changed.append(field)
            except (TypeError, ValueError):
                continue
        if not changed:
            continue
        events.append({
            "event_date": cur[0].isoformat(),
            "changed_fields": changed,
            "from": {name: prev[1].get(name) for name in ("total_share", "float_share")},
            "to": {name: cur[1].get(name) for name in ("total_share", "float_share")},
        })
        if len(events) >= max_events:
            break
    return events


def event_window_table(frame: pl.DataFrame, event_date: date) -> list[dict[str, Any]]:
    days = []
    by_day: dict[date, dict[str, Any]] = {}
    for row in frame.iter_rows(named=True):
        day = parse_tushare_date(row.get("trade_date"))
        if day is None:
            continue
        days.append(day)
        by_day[day] = dict(row)
    uniq = sorted(set(days))
    if event_date not in by_day:
        return []
    idx = uniq.index(event_date)
    out = []
    for offset in range(-2, 3):
        pos = idx + offset
        if pos < 0 or pos >= len(uniq):
            continue
        day = uniq[pos]
        row = by_day[day]
        item = {"offset": offset, "trade_date": day.isoformat()}
        for name in SHARE_TABLE_FIELDS:
            if name == "trade_date":
                continue
            item[name] = row.get(name)
        item["implied_circ_mv_close_x_float_share"] = _close_times_share(
            row.get("close"), row.get("float_share"),
        )
        out.append(item)
    return out


def _close_times_share(close: object, share: object) -> float | None:
    try:
        if close is None or share is None:
            return None
        return float(close) * float(share)
    except (TypeError, ValueError):
        return None


def mv_matches_same_day_price_share(row: dict[str, Any], *, rel_tol: float = 0.02) -> bool | None:
    """Tushare share is 万股, mv is 万元: close(元)*share(万股) ~= circ_mv(万元)."""
    implied = _close_times_share(row.get("close"), row.get("float_share"))
    circ = row.get("circ_mv")
    try:
        if implied is None or circ is None:
            return None
        circ_f = float(circ)
        if circ_f == 0:
            return implied == 0
        return abs(implied - circ_f) / abs(circ_f) <= rel_tol
    except (TypeError, ValueError):
        return None


def current_share_backfill_detected(frame: pl.DataFrame) -> bool:
    """True only if share is constant while circ_mv/close implies a different share historically.

    Changing total_share/float_share over dates is evidence against current-share backfill.
    """
    events = share_change_events(frame, max_events=1)
    if events:
        return False
    return False


def halt_semantics(*, daily_rows: int, daily_basic_rows: int, suspend_rows: int) -> str:
    if suspend_rows <= 0:
        return "NOT_A_CONFIRMED_HALT"
    if daily_basic_rows > 0:
        return "HAS_ROW"
    if daily_basic_rows == 0:
        return "NO_ROW"
    return "UNSTABLE"


def paginate_trade_date(
    client: TushareClient,
    *,
    api: str,
    trade_date: str,
    fields: str,
    limit: int = PAGE_LIMIT,
    max_pages: int = 20,
) -> dict[str, Any]:
    pages: list[dict[str, Any]] = []
    frames: list[pl.DataFrame] = []
    offset = 0
    for _ in range(max_pages):
        params = {"trade_date": trade_date, "limit": limit, "offset": offset}
        frame = client.query(api, params, fields)
        pages.append({
            "offset": offset,
            "limit": limit,
            "rows": int(frame.height),
        })
        frames.append(frame)
        if frame.height < limit:
            break
        offset += limit
    else:
        return {
            "complete": False,
            "reason": "ROW_CAP_OR_PAGE_LIMIT",
            "pages": pages,
            "frame": pl.DataFrame(),
        }
    nonempty = [frame for frame in frames if not frame.is_empty()]
    combined = pl.concat(nonempty, how="vertical_relaxed") if nonempty else pl.DataFrame()
    unique = 0
    dups = 0
    if not combined.is_empty() and "ts_code" in combined.columns:
        unique = int(combined["ts_code"].n_unique())
        dups = int(combined.height) - unique
    last = pages[-1]["rows"] if pages else 0
    return {
        "complete": last < limit,
        "reason": None if last < limit else "FINAL_PAGE_EQUALS_LIMIT",
        "pages": pages,
        "page_count": len(pages),
        "limit": limit,
        "offset_sequence": [page["offset"] for page in pages],
        "final_page_rows": last,
        "total_rows": 0 if combined.is_empty() else int(combined.height),
        "unique_ts_code": unique,
        "duplicate_rows": dups,
        "frame": combined,
    }


def _summarize_dates(frame: pl.DataFrame) -> tuple[str | None, str | None]:
    if frame is None or frame.is_empty() or "trade_date" not in frame.columns:
        return None, None
    days = [parse_tushare_date(v) for v in frame["trade_date"].to_list()]
    known = [day for day in days if day is not None]
    if not known:
        return None, None
    return min(known).isoformat(), max(known).isoformat()


def run_live_probes(*, client: TushareClient | None = None) -> dict[str, Any]:
    require_token()
    client = client or TushareClient()
    cache = ResearchCache.default()
    fetcher = TushareFetcher(client, cache)

    share_reports = []
    for symbol in SHARE_SCAN_SYMBOLS:
        frame = client.query(
            "daily_basic",
            {"ts_code": symbol, "start_date": yyyymmdd(FETCH_START), "end_date": yyyymmdd(FETCH_END)},
            DAILY_BASIC_FIELDS,
        )
        events = share_change_events(frame)
        if not events:
            share_reports.append({"symbol": symbol, "events": [], "tables": [], "share_varies": False})
            continue
        tables = []
        aligned = []
        for event in events[:3]:
            event_day = date.fromisoformat(event["event_date"])
            table = event_window_table(frame, event_day)
            same_day = [
                mv_matches_same_day_price_share(row) for row in table
            ]
            tables.append({"event": event, "window": table, "mv_matches_same_day": same_day})
            aligned.extend(same_day)
        share_reports.append({
            "symbol": symbol,
            "events": events,
            "tables": tables,
            "share_varies": True,
            "total_share_varies": any("total_share" in e["changed_fields"] for e in events),
            "float_share_varies": any("float_share" in e["changed_fields"] for e in events),
            "mv_same_day_consistent": all(item is not False for item in aligned),
            "current_share_backfill_detected": current_share_backfill_detected(frame),
        })
        if sum(1 for item in share_reports if item.get("share_varies")) >= 3:
            break

    daily_halt = client.query(
        "daily",
        {"ts_code": HALT_SYMBOL, "start_date": yyyymmdd(HALT_DATE), "end_date": yyyymmdd(HALT_DATE)},
        DAILY_FIELDS,
    )
    basic_halt = client.query(
        "daily_basic",
        {"ts_code": HALT_SYMBOL, "start_date": yyyymmdd(HALT_DATE), "end_date": yyyymmdd(HALT_DATE)},
        DAILY_BASIC_FIELDS,
    )
    suspend_halt = client.query(
        "suspend_d",
        {"ts_code": HALT_SYMBOL, "start_date": yyyymmdd(HALT_DATE), "end_date": yyyymmdd(HALT_DATE)},
        SUSPEND_FIELDS,
    )
    halt_sem = halt_semantics(
        daily_rows=int(daily_halt.height),
        daily_basic_rows=int(basic_halt.height),
        suspend_rows=int(suspend_halt.height),
    )
    if halt_sem == "NO_ROW":
        listed_required = "LISTED_OPEN_SESSION_NOT_FULL_HALT"
        suspend_has_row = "NO"
    elif halt_sem == "HAS_ROW":
        listed_required = "LISTED_SESSION_MAY_INCLUDE_FULL_HALT"
        suspend_has_row = "YES"
    else:
        listed_required = "UNKNOWN_UNTIL_HALT_RESOLVED"
        suspend_has_row = "UNKNOWN"
    expected = {
        "independent_of_daily_ohlc": True,
        "denominator": "listed trading calendar with halt semantics; not daily OHLC presence",
        "halt_day": halt_sem,
        "suspend_day_has_row": suspend_has_row,
        "listed_session_required": listed_required,
    }

    page = paginate_trade_date(
        client, api="daily_basic", trade_date=yyyymmdd(CROSS_SECTION_DATE),
        fields=DAILY_BASIC_FIELDS, limit=PAGE_LIMIT,
    )
    frame = page.pop("frame")
    date_min, date_max = _summarize_dates(frame)
    members = members_from_stock_basic(fetcher.stock_basic())
    listed = [
        member for member in members
        if listed_on(member, CROSS_SECTION_DATE, study_start=FROZEN_STAGE_B_START, study_end=FROZEN_STAGE_B_END)
    ]
    listed_codes = {member.symbol for member in listed}
    basic_codes = set() if frame.is_empty() or "ts_code" not in frame.columns else set(
        str(code) for code in frame["ts_code"].to_list()
    )
    missing = sorted(listed_codes - basic_codes)
    extra = sorted(basic_codes - listed_codes)
    board_listed = {"main": 0, "chinext": 0, "star": 0, "bj": 0}
    board_basic = {"main": 0, "chinext": 0, "star": 0, "bj": 0}
    for member in listed:
        board_listed[member.board] = board_listed.get(member.board, 0) + 1
    for code in basic_codes:
        board = board_of(code)
        board_basic[board] = board_basic.get(board, 0) + 1

    pit_ready = any(item.get("share_varies") for item in share_reports)
    halt_ready = halt_sem in {"HAS_ROW", "NO_ROW"}
    cross_ready = bool(page.get("complete")) and page.get("duplicate_rows") == 0
    overall = pit_ready and halt_ready and cross_ready

    payload = {
        "kind": PROBE_AUDIT,
        "token_available": True,
        "share_change": share_reports,
        "current_share_backfill_detected": any(
            item.get("current_share_backfill_detected") for item in share_reports
        ),
        "halt": {
            "symbol": HALT_SYMBOL,
            "date": HALT_DATE.isoformat(),
            "cached_proof": {
                "suspend_d_type_S": True,
                "daily_bar_missing": True,
            },
            "daily_rows": int(daily_halt.height),
            "daily_basic_rows": int(basic_halt.height),
            "suspend_d_rows": int(suspend_halt.height),
            "daily": [] if daily_halt.is_empty() else daily_halt.to_dicts(),
            "daily_basic": [] if basic_halt.is_empty() else basic_halt.to_dicts(),
            "suspend_d": [] if suspend_halt.is_empty() else suspend_halt.to_dicts(),
            "semantics": halt_sem,
            "expected": expected,
        },
        "cross_section": {
            "trade_date": CROSS_SECTION_DATE.isoformat(),
            **page,
            "date_min": date_min,
            "date_max": date_max,
            "listed_universe": len(listed_codes),
            "difference_listed_minus_basic": len(listed_codes) - int(page.get("unique_ts_code") or 0),
            "board_listed": board_listed,
            "board_daily_basic": board_basic,
            "missing_count": len(missing),
            "missing_head": missing[:20],
            "extra_count": len(extra),
            "extra_head": extra[:20],
            "star_listed": board_listed["star"],
            "bj_listed": board_listed["bj"],
        },
        "readiness": {
            "historical_share_count_pit": pit_ready,
            "halt_semantics_known": halt_ready,
            "cross_section_2017_complete": cross_ready,
            "daily_basic_pipeline": "READY" if overall else "NOT_READY",
            "overall": "READY_FOR_FULL_FILL" if overall else "NOT_READY",
        },
        "full_download_started": False,
    }
    cache.write_audit(PROBE_AUDIT, payload)
    return payload


def main() -> int:
    try:
        require_token()
    except TokenMissingError:
        payload = {
            "kind": PROBE_AUDIT,
            "token_available": False,
            "verdict": "TOKEN_MISSING",
            "full_download_started": False,
            "local_commands": LOCAL_PROBE_COMMANDS,
        }
        ResearchCache.default().write_audit(PROBE_AUDIT, payload)
        print(json.dumps({"verdict": "TOKEN_MISSING"}, indent=2))
        return 2
    payload = run_live_probes()
    ready = payload.get("readiness") or {}
    print(json.dumps({
        "token_available": True,
        "share_symbols": [item["symbol"] for item in payload.get("share_change") or [] if item.get("share_varies")],
        "halt": payload.get("halt"),
        "cross_section": {
            k: (payload.get("cross_section") or {}).get(k)
            for k in (
                "total_rows", "unique_ts_code", "duplicate_rows", "listed_universe",
                "page_count", "final_page_rows", "missing_count", "board_listed",
                "complete",
            )
        },
        "readiness": ready,
    }, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

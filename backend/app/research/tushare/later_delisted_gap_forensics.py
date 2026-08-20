"""Phase 3.2.4 later-delisted Gate C forensics. Does not change universe, Gate, or strategy."""
from __future__ import annotations

import json
from collections import Counter
from datetime import date, timedelta
from typing import Any, Literal

import polars as pl

from app.research.tushare.cache import RAW, ResearchCache, cache_key
from app.research.tushare.client import (
    TokenMissingError,
    TushareClient,
    TushareRequestError,
    require_token,
)
from app.research.tushare.dynamic_universe import (
    UniverseMember,
    listed_on,
    members_from_stock_basic,
)
from app.research.tushare.fetch import (
    DAILY_BASIC_FIELDS,
    DAILY_FIELDS,
    LIMIT_FIELDS,
    NAMECHANGE_FIELDS,
    ST_FIELDS,
    SUSPEND_FIELDS,
    TushareFetcher,
)
from app.research.tushare.full_market_fill import FullMarketCacheFillPlan
from app.research.tushare.full_market_final_validation import (
    _dates_from_frame,
    load_halt_index,
)
from app.research.tushare.mapping import parse_tushare_date, st_kind_from_row, yyyymmdd
from app.research.tushare.pit_validation import FROZEN_STAGE_B_END, FROZEN_STAGE_B_START
from app.research.tushare.stage_c_full import research_window_calendar

FORENSIC_AUDIT = "later_delisted_gap_forensics"
GATE_C_LISTED_MIN = 60
GATE_C_UNEXPLAINED_MIN = 60
GATE_C_NON_HALT_MAX = 50.0
DELIST_NEAR_SESSIONS = 40
EXPANDED_SYMBOLS = ("000939.SZ", "300028.SZ", "300104.SZ")
BEFORE_COVERAGE_PCT = 91.2727
BEFORE_EXPECTED = 366906
BEFORE_PRESENT = 334885

MissingClass = Literal[
    "CONFIRMED_FULL_HALT",
    "CONFIRMED_SPECIAL_SUSPENSION",
    "TERMINATION_OR_DELISTING_PROCESS",
    "PROVIDER_DAILY_GAP",
    "LIFECYCLE_NOT_APPLICABLE",
    "DATA_CONFLICT",
    "UNKNOWN",
]

LOCAL_COMMANDS = [
    "cd /Users/user/Desktop/a-stock-strategy-arena/backend",
    "export TUSHARE_TOKEN='<your token>'   # do not commit; do not echo",
    "PYTHONPATH=. .venv/bin/python -m app.research.tushare.later_delisted_gap_forensics",
]


def gate_c_fails(row: dict[str, Any]) -> bool:
    """Same rule as Phase 3.2.3 Gate C material hole. Do not relax it."""
    return (
        int(row.get("listed_days") or 0) > GATE_C_LISTED_MIN
        and int(row.get("unexplained_missing") or 0) > GATE_C_UNEXPLAINED_MIN
        and float(row.get("non_halt_coverage_pct") or 100) < GATE_C_NON_HALT_MAX
    )


def compress_blocks(missing: list[date], trading_days: list[date]) -> list[dict[str, Any]]:
    """Collapse unexplained dates into contiguous trading-day blocks."""
    if not missing:
        return []
    wanted = set(missing)
    ordered = [day for day in trading_days if day in wanted]
    blocks: list[dict[str, Any]] = []
    present = {day for day in trading_days if day not in wanted}
    i = 0
    while i < len(ordered):
        start = ordered[i]
        end = start
        length = 1
        i += 1
        while i < len(ordered):
            prev_pos = trading_days.index(end)
            if prev_pos + 1 < len(trading_days) and trading_days[prev_pos + 1] == ordered[i]:
                end = ordered[i]
                length += 1
                i += 1
                continue
            break
        prev_avail = max((day for day in present if day < start), default=None)
        next_avail = min((day for day in present if day > end), default=None)
        blocks.append({
            "start": start.isoformat(),
            "end": end.isoformat(),
            "length": length,
            "previous_available_daily": None if prev_avail is None else prev_avail.isoformat(),
            "next_available_daily": None if next_avail is None else next_avail.isoformat(),
        })
    return blocks


def halt_days_from_suspend(frame: pl.DataFrame | None, listed_days: list[date]) -> set[date]:
    """Days in [S, R) plus same-day S. Resume date is the first session, not halt."""
    halt: set[date] = set()
    listed = set(listed_days)
    if frame is None or frame.is_empty() or "trade_date" not in frame.columns:
        return halt
    events: list[tuple[date, str]] = []
    for row in frame.iter_rows(named=True):
        day = parse_tushare_date(row.get("trade_date"))
        if day is None:
            continue
        kind = str(row.get("suspend_type") or "").strip().upper()
        if kind:
            events.append((day, kind))
    events.sort(key=lambda item: (item[0], item[1]))
    for day, kind in events:
        if kind == "S" and day in listed:
            halt.add(day)
    open_start: date | None = None
    for day, kind in events:
        if kind == "S" and open_start is None:
            open_start = day
        elif kind == "R" and open_start is not None:
            for listed_day in listed_days:
                if open_start <= listed_day < day:
                    halt.add(listed_day)
            open_start = None
    if open_start is not None:
        for listed_day in listed_days:
            if listed_day >= open_start:
                halt.add(listed_day)
    return halt


def annotate_block_context(
    block: dict[str, Any],
    *,
    delist_date: date | None,
    st_days: set[date],
    halt_interval_days: set[date],
) -> dict[str, Any]:
    start = date.fromisoformat(block["start"])
    end = date.fromisoformat(block["end"])
    near_delist = delist_date is not None and (delist_date - end).days <= 60 and end <= delist_date
    halt_overlap = any(start <= day <= end for day in halt_interval_days)
    st_overlap = any(start <= day <= end for day in st_days)
    scattered = int(block["length"]) <= 3
    return {
        **block,
        "near_delisting": near_delist,
        "overlaps_suspend_interval": halt_overlap,
        "overlaps_st": st_overlap,
        "scattered": scattered,
        "long_continuous": int(block["length"]) >= 20,
    }


def classify_missing_day(
    day: date,
    *,
    listed: bool,
    same_day_s: bool,
    in_halt_interval: bool,
    st_kind: str | None,
    basic_present: bool,
    daily_live_present: bool | None,
    near_delist: bool,
) -> MissingClass:
    """Priority order. Missing daily alone is never enough for halt."""
    if not listed:
        return "LIFECYCLE_NOT_APPLICABLE"
    if daily_live_present is True:
        return "DATA_CONFLICT"
    if in_halt_interval or same_day_s:
        return "CONFIRMED_FULL_HALT"
    if near_delist:
        return "TERMINATION_OR_DELISTING_PROCESS"
    if st_kind in {"ST", "*ST", "risk_warning"} and not basic_present:
        return "CONFIRMED_SPECIAL_SUSPENSION"
    if basic_present:
        return "PROVIDER_DAILY_GAP"
    return "UNKNOWN"


def _dummy_client() -> TushareClient:
    return TushareClient(
        transport=lambda _: (_ for _ in ()).throw(TushareRequestError("cache-only")),
        min_interval=0,
        max_attempts=1,
    )


def _load_suspend_frames(cache: ResearchCache, wanted: set[str]) -> dict[str, pl.DataFrame]:
    out: dict[str, list[dict[str, Any]]] = {symbol: [] for symbol in wanted}
    raw = cache.root / RAW
    for meta in raw.glob("*.meta.json"):
        try:
            payload = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("api_name") != "suspend_d":
            continue
        params = payload.get("params") or {}
        ts_code = str(params.get("ts_code") or "")
        parquet = meta.with_name(meta.name.replace(".meta.json", ".parquet"))
        if not parquet.exists():
            continue
        frame = pl.read_parquet(parquet)
        if frame.is_empty() or "ts_code" not in frame.columns:
            continue
        if ts_code in out:
            subset = frame
            if ts_code:
                subset = frame.filter(pl.col("ts_code") == ts_code)
            out.setdefault(ts_code, []).extend(subset.iter_rows(named=True))
        elif not ts_code:
            for row in frame.iter_rows(named=True):
                symbol = str(row.get("ts_code") or "")
                if symbol in out:
                    out[symbol].append(row)
        frame = None
    frames: dict[str, pl.DataFrame] = {}
    for symbol, rows in out.items():
        if not rows:
            frames[symbol] = pl.DataFrame()
            continue
        frames[symbol] = pl.DataFrame({
            "ts_code": [str(row.get("ts_code") or symbol) for row in rows],
            "trade_date": [row.get("trade_date") for row in rows],
            "suspend_type": [None if row.get("suspend_type") is None else str(row.get("suspend_type")) for row in rows],
            "suspend_timing": [None if row.get("suspend_timing") is None else str(row.get("suspend_timing")) for row in rows],
        })
    return frames


def _st_on_dates(cache: ResearchCache, symbols: set[str], days: set[date]) -> dict[tuple[str, date], str]:
    index: dict[tuple[str, date], str] = {}
    wanted = list(symbols)
    for day in sorted(days):
        key = cache_key("stock_st", {"trade_date": yyyymmdd(day)}, ST_FIELDS)
        path = cache.raw_path(key)
        if not path.exists():
            continue
        frame = pl.read_parquet(path)
        if frame.is_empty() or "ts_code" not in frame.columns:
            continue
        frame = frame.filter(pl.col("ts_code").is_in(wanted))
        for row in frame.iter_rows(named=True):
            symbol = str(row.get("ts_code") or "")
            parsed = parse_tushare_date(row.get("trade_date")) or day
            index[(symbol, parsed)] = st_kind_from_row(row.get("name"), row.get("type"))
        frame = None
    return index


def _live_dates(frame: pl.DataFrame | None) -> set[date]:
    return _dates_from_frame(frame)


def _query_live(client: TushareClient, api: str, params: dict[str, str], fields: str) -> pl.DataFrame | None:
    try:
        return client.query(api, params, fields)
    except TushareRequestError:
        return None


def rebuild_later_rows(
    members: list[UniverseMember],
    days: list[date],
    plan: FullMarketCacheFillPlan,
    halt_index: set[tuple[str, date]],
) -> list[dict[str, Any]]:
    daily_task = {task.symbol: task for task in plan.tasks if task.api == "daily"}
    rows: list[dict[str, Any]] = []
    for member in members:
        if not member.later_delisted:
            continue
        listed_days = [
            day for day in days
            if listed_on(member, day, study_start=FROZEN_STAGE_B_START, study_end=FROZEN_STAGE_B_END)
        ]
        task = daily_task.get(member.symbol)
        daily = None if task is None else plan.cache.load_raw(task.cache_id)
        daily_dates = _dates_from_frame(daily)
        present = sum(1 for day in listed_days if day in daily_dates)
        halt_n = sum(1 for day in listed_days if day not in daily_dates and (member.symbol, day) in halt_index)
        unexplained = [day for day in listed_days if day not in daily_dates and (member.symbol, day) not in halt_index]
        non_halt = len(listed_days) - halt_n
        rows.append({
            "symbol": member.symbol,
            "list_date": None if member.list_date is None else member.list_date.isoformat(),
            "delist_date": None if member.delist_date is None else member.delist_date.isoformat(),
            "listed_days": len(listed_days),
            "expected_days": len(listed_days),
            "present_daily": present,
            "confirmed_type_S_halt": halt_n,
            "unexplained_missing": len(unexplained),
            "unexplained_dates": unexplained,
            "listed_day_list": listed_days,
            "daily_dates": daily_dates,
            "coverage": 0.0 if not listed_days else round(100.0 * present / len(listed_days), 4),
            "non_halt_coverage_pct": 0.0 if non_halt <= 0 else round(100.0 * present / non_halt, 4),
            "member": member,
        })
        daily = None
    return rows


def _window_params(symbol: str, start: date, end: date) -> dict[str, str]:
    return {
        "ts_code": symbol,
        "start_date": yyyymmdd(start),
        "end_date": yyyymmdd(end),
    }


def run_forensics(*, live: bool | None = None) -> dict[str, Any]:
    cache = ResearchCache.default()
    token_ok = False
    try:
        require_token()
        token_ok = True
    except TokenMissingError:
        token_ok = False
    if live is None:
        live = token_ok
    if live and not token_ok:
        live = False

    fetcher = TushareFetcher(_dummy_client(), cache)
    members = members_from_stock_basic(fetcher.stock_basic())
    cal = research_window_calendar(fetcher)
    days = [day for day in cal if FROZEN_STAGE_B_START <= day <= FROZEN_STAGE_B_END]
    plan = FullMarketCacheFillPlan.build(members, days, cache)
    halt_index, _halt_files, _covered = load_halt_index(cache)
    later_rows = rebuild_later_rows(members, days, plan, halt_index)
    failing = [row for row in later_rows if gate_c_fails(row)]
    failing.sort(key=lambda item: item["symbol"])
    extra = [
        row for row in later_rows
        if row["symbol"] in EXPANDED_SYMBOLS and row["symbol"] not in {item["symbol"] for item in failing}
    ]
    targets = failing + extra

    wanted = {row["symbol"] for row in targets}
    suspend_frames = _load_suspend_frames(cache, wanted)
    basic_task = {task.symbol: task for task in plan.tasks if task.api == "daily_basic"}
    limit_task = {task.symbol: task for task in plan.tasks if task.api == "stk_limit"}

    live_client: TushareClient | None = None
    live_calls = 0
    if live:
        live_client = TushareClient()

    missing_union: set[date] = set()
    for row in targets:
        missing_union.update(row["unexplained_dates"])
    st_index = _st_on_dates(cache, wanted, missing_union) if missing_union else {}

    symbol_payloads: list[dict[str, Any]] = []
    recon = Counter()
    still_failing: list[str] = []
    attributed_halt_days = 0

    for row in targets:
        symbol = row["symbol"]
        member: UniverseMember = row["member"]
        listed_days: list[date] = row["listed_day_list"]
        unexplained: list[date] = row["unexplained_dates"]
        suspend = suspend_frames.get(symbol)
        halt_interval = halt_days_from_suspend(suspend, listed_days)
        basic = None if basic_task.get(symbol) is None else plan.cache.load_raw(basic_task[symbol].cache_id)
        limits = None if limit_task.get(symbol) is None else plan.cache.load_raw(limit_task[symbol].cache_id)
        basic_dates = _dates_from_frame(basic)
        limit_dates = _dates_from_frame(limits)
        blocks = compress_blocks(unexplained, days)
        st_days = {day for day in unexplained if st_index.get((symbol, day)) in {"ST", "*ST", "risk_warning"}}
        blocks = [
            annotate_block_context(
                block, delist_date=member.delist_date, st_days=st_days, halt_interval_days=halt_interval,
            )
            for block in blocks
        ]

        live_daily_dates: set[date] = set()
        live_suspend = None
        live_basic_dates: set[date] = set()
        live_limit_dates: set[date] = set()
        live_st_dates: set[date] = set()
        if live_client is not None and unexplained:
            start = min(unexplained) - timedelta(days=7)
            end = max(unexplained) + timedelta(days=7)
            params = _window_params(symbol, start, end)
            daily_live = _query_live(live_client, "daily", params, DAILY_FIELDS)
            live_calls += 1
            live_daily_dates = _live_dates(daily_live)
            live_suspend = _query_live(live_client, "suspend_d", params, SUSPEND_FIELDS)
            live_calls += 1
            if live_suspend is not None and not live_suspend.is_empty():
                halt_interval |= halt_days_from_suspend(live_suspend, listed_days)
            basic_live = _query_live(live_client, "daily_basic", params, DAILY_BASIC_FIELDS)
            live_calls += 1
            live_basic_dates = _live_dates(basic_live)
            limit_live = _query_live(live_client, "stk_limit", params, LIMIT_FIELDS)
            live_calls += 1
            live_limit_dates = _live_dates(limit_live)
            st_live = _query_live(
                live_client, "stock_st",
                {"ts_code": symbol, "start_date": params["start_date"], "end_date": params["end_date"]},
                ST_FIELDS,
            )
            live_calls += 1
            for day in _live_dates(st_live):
                live_st_dates.add(day)
            _query_live(live_client, "namechange", {"ts_code": symbol}, NAMECHANGE_FIELDS)
            live_calls += 1

        classes: dict[str, int] = Counter()
        class_by_day: list[dict[str, str]] = []
        remaining_after: list[date] = []
        listed_set = set(listed_days)
        delist_near = set(listed_days[-DELIST_NEAR_SESSIONS:]) if member.delist_date is not None else set()
        for day in unexplained:
            live_present: bool | None = None if not live else day in live_daily_dates
            kind = classify_missing_day(
                day,
                listed=day in listed_set,
                same_day_s=(symbol, day) in halt_index,
                in_halt_interval=day in halt_interval,
                st_kind=st_index.get((symbol, day)),
                basic_present=day in basic_dates or day in live_basic_dates,
                daily_live_present=live_present,
                near_delist=day in delist_near,
            )
            classes[kind] += 1
            recon[kind] += 1
            class_by_day.append({"date": day.isoformat(), "class": kind})
            if kind in {"CONFIRMED_FULL_HALT", "CONFIRMED_SPECIAL_SUSPENSION", "TERMINATION_OR_DELISTING_PROCESS", "LIFECYCLE_NOT_APPLICABLE"}:
                attributed_halt_days += 1
            else:
                remaining_after.append(day)

        non_halt_after = max(0, len(listed_days) - row["confirmed_type_S_halt"] - sum(
            classes[name] for name in (
                "CONFIRMED_FULL_HALT", "CONFIRMED_SPECIAL_SUSPENSION",
                "TERMINATION_OR_DELISTING_PROCESS", "LIFECYCLE_NOT_APPLICABLE",
            )
        ))
        coverage_after = 0.0 if non_halt_after <= 0 else round(100.0 * row["present_daily"] / non_halt_after, 4)
        still = gate_c_fails({
            "listed_days": row["listed_days"],
            "unexplained_missing": len(remaining_after),
            "non_halt_coverage_pct": coverage_after if non_halt_after else 100.0,
        })
        if still and row in failing:
            still_failing.append(symbol)

        suspend_rows = []
        if suspend is not None and not suspend.is_empty():
            for item in suspend.iter_rows(named=True):
                day = parse_tushare_date(item.get("trade_date"))
                if day is None:
                    continue
                suspend_rows.append({
                    "trade_date": day.isoformat(),
                    "suspend_type": item.get("suspend_type"),
                    "suspend_timing": item.get("suspend_timing"),
                })
        live_suspend_n = 0 if live_suspend is None else int(live_suspend.height)

        present_sorted = sorted(row["daily_dates"])
        payload = {
            "symbol": symbol,
            "list_date": row["list_date"],
            "delist_date": row["delist_date"],
            "expected_days": row["expected_days"],
            "present_daily": row["present_daily"],
            "confirmed_type_S_halt": row["confirmed_type_S_halt"],
            "unexplained_missing": row["unexplained_missing"],
            "coverage": row["coverage"],
            "non_halt_coverage_pct": row["non_halt_coverage_pct"],
            "gate_c_failing": row in failing or gate_c_fails(row),
            "blocks": blocks,
            "block_count": len(blocks),
            "halt_interval_days": len(halt_interval),
            "classification": dict(classes),
            "remaining_unexplained_after": len(remaining_after),
            "non_halt_coverage_after": coverage_after,
            "still_fails_gate_c": still,
            "suspend_events": suspend_rows[:40],
            "suspend_event_count": len(suspend_rows),
            "live_suspend_rows": live_suspend_n,
            "live_daily_hits_on_missing": sum(1 for day in unexplained if day in live_daily_dates),
            "cache_basic_on_missing": sum(1 for day in unexplained if day in basic_dates),
            "cache_limit_on_missing": sum(1 for day in unexplained if day in limit_dates),
            "live_basic_on_missing": sum(1 for day in unexplained if day in live_basic_dates),
            "live_limit_on_missing": sum(1 for day in unexplained if day in live_limit_dates),
            "daily_present_range": {
                "first": None if not present_sorted else present_sorted[0].isoformat(),
                "last": None if not present_sorted else present_sorted[-1].isoformat(),
            },
            "root_cause": _root_cause(symbol, blocks, dict(classes), member),
        }
        if symbol == "002260.SZ":
            payload["class_by_day_head"] = class_by_day[:15]
            payload["class_by_day_tail"] = class_by_day[-15:]
        symbol_payloads.append(payload)
        basic = limits = None

    unexplained_before = sum(row["unexplained_missing"] for row in failing)
    remaining_unexplained = (
        int(recon["PROVIDER_DAILY_GAP"])
        + int(recon["DATA_CONFLICT"])
        + int(recon["UNKNOWN"])
    )
    adjusted_present = BEFORE_PRESENT + attributed_halt_days
    adjusted_coverage = 0.0 if BEFORE_EXPECTED == 0 else round(100.0 * adjusted_present / BEFORE_EXPECTED, 4)
    gate_c = "FAIL" if still_failing else "PASS"
    provider_gap = int(recon["PROVIDER_DAILY_GAP"])
    conflict = int(recon["DATA_CONFLICT"])
    unknown = int(recon["UNKNOWN"])
    if (
        provider_gap + conflict + unknown == 0
        or (provider_gap + conflict <= 60 and unknown <= 60 and len(still_failing) == 0)
    ):
        risk = "SURVIVORSHIP_RISK_ACCEPTABLE"
    else:
        risk = "SURVIVORSHIP_RISK_MATERIAL"

    recon_out = {
        "CONFIRMED_FULL_HALT": int(recon["CONFIRMED_FULL_HALT"]),
        "SPECIAL_SUSPENSION": int(recon["CONFIRMED_SPECIAL_SUSPENSION"]),
        "DELISTING_PROCESS": int(recon["TERMINATION_OR_DELISTING_PROCESS"]),
        "PROVIDER_DAILY_GAP": provider_gap,
        "LIFECYCLE": int(recon["LIFECYCLE_NOT_APPLICABLE"]),
        "DATA_CONFLICT": conflict,
        "UNKNOWN": unknown,
    }
    recon_sum = sum(recon_out.values())
    # Reconciliation is over forensic targets' unexplained days (9 + expanded extras).
    target_unexplained = sum(row["unexplained_missing"] for row in targets)

    artifact = {
        "kind": FORENSIC_AUDIT,
        "universe_modified": False,
        "gate_modified": False,
        "strategy_modified": False,
        "execution_modified": False,
        "research_boundary_modified": False,
        "cache_overwritten": False,
        "token_used": live,
        "live_recheck_executed": live,
        "live_calls": live_calls,
        "local_commands": LOCAL_COMMANDS if not token_ok else [],
        "failing_count": len(failing),
        "failing_symbols": [row["symbol"] for row in failing],
        "expanded_symbols": [row["symbol"] for row in extra],
        "unexplained_before_nine": unexplained_before,
        "block_count": sum(item["block_count"] for item in symbol_payloads if item["symbol"] in {r["symbol"] for r in failing}),
        "symbols": [{k: v for k, v in item.items() if k != "member"} for item in symbol_payloads],
        "reconciliation": recon_out,
        "reconciliation_sum": recon_sum,
        "target_unexplained_total": target_unexplained,
        "reconciliation_covers_targets": recon_sum == target_unexplained,
        "later_delisted_coverage_before": BEFORE_COVERAGE_PCT,
        "adjusted_legitimate_status_coverage": adjusted_coverage,
        "attributed_legitimate_days": attributed_halt_days,
        "remaining_unexplained_symbol_days": remaining_unexplained,
        "symbols_still_failing": still_failing,
        "survivorship_risk": risk,
        "gate_c": gate_c,
        "phase_32_may_close": gate_c == "PASS" and risk == "SURVIVORSHIP_RISK_ACCEPTABLE",
        "selection_arena_may_start": False,
    }
    cache.write_audit(FORENSIC_AUDIT, artifact)
    return artifact


def _root_cause(symbol: str, blocks: list[dict[str, Any]], classes: dict[str, int], member: UniverseMember) -> str:
    long_blocks = [block for block in blocks if block.get("long_continuous")]
    halt_n = int(classes.get("CONFIRMED_FULL_HALT") or 0)
    delist_n = int(classes.get("TERMINATION_OR_DELISTING_PROCESS") or 0)
    special_n = int(classes.get("CONFIRMED_SPECIAL_SUSPENSION") or 0)
    gap_n = int(classes.get("PROVIDER_DAILY_GAP") or 0)
    conflict_n = int(classes.get("DATA_CONFLICT") or 0)
    unknown_n = int(classes.get("UNKNOWN") or 0)
    delist = "" if member.delist_date is None else member.delist_date.isoformat()
    if halt_n and halt_n >= max(delist_n, special_n, gap_n, unknown_n, conflict_n):
        span = ""
        if long_blocks:
            span = f" long halt {long_blocks[0]['start']}→{long_blocks[-1]['end']}"
        return f"{symbol}: S/R suspend interval explains {halt_n} missing listed days{span}; delist {delist}."
    if delist_n >= halt_n and delist_n:
        return f"{symbol}: missing days cluster in the delisting window ending {delist}."
    if gap_n or conflict_n:
        return f"{symbol}: provider/cache conflict remains gap={gap_n} conflict={conflict_n} unknown={unknown_n}."
    if unknown_n:
        return f"{symbol}: {unknown_n} missing listed days lack suspend_d S/R, ST, and daily_basic; live recheck required."
    return f"{symbol}: mixed {classes}; delist {delist}."


def main() -> int:
    try:
        require_token()
        token_ok = True
    except TokenMissingError:
        token_ok = False
    artifact = run_forensics(live=token_ok)
    print(json.dumps({
        "failing_count": artifact["failing_count"],
        "failing_symbols": artifact["failing_symbols"],
        "live_recheck_executed": artifact["live_recheck_executed"],
        "gate_c": artifact["gate_c"],
        "survivorship_risk": artifact["survivorship_risk"],
        "reconciliation": artifact["reconciliation"],
        "token_ok": token_ok,
        "local_commands": artifact["local_commands"],
    }, indent=2, default=str))
    if not token_ok:
        return 2
    return 0 if artifact["gate_c"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

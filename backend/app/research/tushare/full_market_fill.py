"""Full-market cache fill. Sequential, 8GB-safe, resumable. No strategy runs."""
from __future__ import annotations

import gc
import hashlib
import json
import os
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

import polars as pl

from app.research.tushare.cache import ResearchCache, cache_key
from app.research.tushare.client import TushareRequestError, sanitize
from app.research.tushare.dynamic_universe import UniverseMember
from app.research.tushare.fetch import (
    ADJ_FIELDS,
    DAILY_BASIC_FIELDS,
    DAILY_FIELDS,
    LIMIT_FIELDS,
)
from app.research.tushare.mapping import (
    RESEARCH_START_DATE,
    UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START,
    parse_tushare_date,
    yyyymmdd,
)
from app.research.tushare.normalize import expected_days
from app.research.tushare.pit_validation import FROZEN_STAGE_B_END

FillApi = Literal["daily", "adj_factor", "stk_limit", "daily_basic"]
FillStatus = Literal[
    "complete",
    "missing",
    "failed",
    "retryable",
    "permanently_unavailable",
    "cap_hit",
    "not_applicable",
]
FailureCode = Literal[
    "API_DENIED",
    "RATE_LIMIT",
    "HTTP_RETRY_EXHAUSTED",
    "ROW_CAP_INCOMPLETE",
    "EMPTY_SUCCESS",
    "SYMBOL_NOT_COVERED",
    "NOT_APPLICABLE",
    "UNKNOWN",
]

FILL_APIS: tuple[FillApi, ...] = ("daily", "adj_factor", "stk_limit", "daily_basic")
FETCH_START = UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START
FETCH_END = FROZEN_STAGE_B_END
PLAN_AUDIT = "full_market_fill_plan"
STATE_NAME = "full_market_fill_state"
PROGRESS_AUDIT = "full_market_fill_progress"
UNIVERSE_AUDIT = "full_market_fill_universe"
FULL_FILL_GUARD = "FULL_MARKET_FILL_CONFIRM"
MEMORY_GROWTH_LEAK = "MEMORY_GROWTH_LEAK"

API_FIELDS: dict[FillApi, str] = {
    "daily": DAILY_FIELDS,
    "adj_factor": ADJ_FIELDS,
    "stk_limit": LIMIT_FIELDS,
    "daily_basic": DAILY_BASIC_FIELDS,
}

# Proven caps from prior range APIs. daily/adj/stk_limit/daily_basic stay unset
# until a live probe measures them. Do not copy one API's cap onto another.
PROVEN_ROW_CAPS: dict[str, int] = {
    "stock_st": 1000,
    "suspend_d": 5000,
}

LIVE_PROVEN_YES = "yes"

# Cache inventory from Phase 3.2.0. Not a live cap proof.
CACHE_OBSERVED_MAX: dict[FillApi, int] = {
    "daily": 2581,
    "adj_factor": 2581,
    "stk_limit": 2581,
    "daily_basic": 0,
}

QueryFn = Callable[[str, Mapping[str, Any], str], pl.DataFrame]


@dataclass(frozen=True)
class ApiFetchSpec:
    api: FillApi
    supports_offset: str
    supports_limit: str
    observed_max_rows_live: int | None
    cache_max_rows: int
    safe_query_unit: str
    safe_split_strategy: str
    cache_key_params: str
    completeness_proof: str


API_SPECS: dict[FillApi, ApiFetchSpec] = {
    "daily": ApiFetchSpec(
        api="daily",
        supports_offset=LIVE_PROVEN_YES,
        supports_limit=LIVE_PROVEN_YES,
        observed_max_rows_live=2581,
        cache_max_rows=CACHE_OBSERVED_MAX["daily"],
        safe_query_unit="ts_code + start_date/end_date (existing Stage C key)",
        safe_split_strategy="one symbol + range first; year-split only on proven cap-hit",
        cache_key_params="api=daily, ts_code, start_date, end_date, fields",
        completeness_proof="transport ok AND rows != proven_cap AND not (empty AND expected>0)",
    ),
    "adj_factor": ApiFetchSpec(
        api="adj_factor",
        supports_offset=LIVE_PROVEN_YES,
        supports_limit=LIVE_PROVEN_YES,
        observed_max_rows_live=2581,
        cache_max_rows=CACHE_OBSERVED_MAX["adj_factor"],
        safe_query_unit="ts_code + start_date/end_date",
        safe_split_strategy="one symbol + range first; year-split only on proven cap-hit",
        cache_key_params="api=adj_factor, ts_code, start_date, end_date, fields",
        completeness_proof="transport ok AND rows != proven_cap; empty adj is incomplete if listed days exist",
    ),
    "stk_limit": ApiFetchSpec(
        api="stk_limit",
        supports_offset=LIVE_PROVEN_YES,
        supports_limit=LIVE_PROVEN_YES,
        observed_max_rows_live=2581,
        cache_max_rows=CACHE_OBSERVED_MAX["stk_limit"],
        safe_query_unit="ts_code + start_date/end_date",
        safe_split_strategy="one symbol + range first; keep Phase 2.2 sentinel values as-is",
        cache_key_params="api=stk_limit, ts_code, start_date, end_date, fields",
        completeness_proof="transport ok AND rows != proven_cap; sentinels must remain raw",
    ),
    "daily_basic": ApiFetchSpec(
        api="daily_basic",
        supports_offset=LIVE_PROVEN_YES,
        supports_limit=LIVE_PROVEN_YES,
        observed_max_rows_live=2577,
        cache_max_rows=CACHE_OBSERVED_MAX["daily_basic"],
        safe_query_unit="ts_code + start_date/end_date",
        safe_split_strategy="one symbol + range first; year-split only on proven cap-hit",
        cache_key_params="api=daily_basic, ts_code, start_date, end_date, fields",
        completeness_proof="independent of daily OHLC; full-halt NO_ROW is not provider failure",
    ),
}


@dataclass(frozen=True)
class DailyBasicExpectedSemantics:
    """Halt-aware daily_basic expected days from Phase 3.2.1b. Not daily OHLC."""

    independent_of_daily_ohlc: bool = True
    listed_session_required: str = "LISTED_OPEN_SESSION_NOT_FULL_HALT"
    suspend_day_has_row: str = "NO"
    delist_arrangement_has_row: str = "UNKNOWN_UNTIL_LIVE"
    ipo_first_day_has_row: str = "UNKNOWN_UNTIL_LIVE"
    use_today_shares_times_history_price: bool = False
    halt_day_semantics: str = "NO_ROW"


@dataclass(frozen=True)
class FillTask:
    api: FillApi
    symbol: str
    start: date
    end: date
    expected_days: int

    @property
    def params(self) -> dict[str, str]:
        return {
            "ts_code": self.symbol,
            "start_date": yyyymmdd(self.start),
            "end_date": yyyymmdd(self.end),
        }

    @property
    def fields(self) -> str:
        return API_FIELDS[self.api]

    @property
    def cache_id(self) -> str:
        return cache_key(self.api, self.params, self.fields)

    @property
    def task_id(self) -> str:
        return f"{self.api}:{self.symbol}:{yyyymmdd(self.start)}:{yyyymmdd(self.end)}"


def looks_like_cap_hit(row_count: int, *, api: str, proven_cap: int | None = None) -> bool:
    """Cap-hit is API-specific. Unproven cap never silently marks complete."""
    cap = proven_cap if proven_cap is not None else PROVEN_ROW_CAPS.get(api)
    if cap is None:
        return False
    return int(row_count) >= int(cap)


def classify_failure(error: str | None, *, http_status: int | None = None) -> FailureCode:
    text = str(error or "").lower()
    if http_status in {401, 403} or "permission" in text or "积分" in text or "no privilege" in text:
        return "API_DENIED"
    if http_status == 429 or "40203" in text or "-2002" in text or "rate" in text:
        return "RATE_LIMIT"
    if http_status in {500, 502, 503, 504} or "retry_exhausted" in text or "http_50" in text:
        return "HTTP_RETRY_EXHAUSTED"
    if "cap" in text or "row_cap" in text:
        return "ROW_CAP_INCOMPLETE"
    return "UNKNOWN"


def classify_fetch_result(
    *,
    api: FillApi,
    row_count: int,
    expected_days: int,
    error: str | None = None,
    http_status: int | None = None,
    proven_cap: int | None = None,
) -> tuple[FillStatus, FailureCode | None]:
    if error:
        code = classify_failure(error, http_status=http_status)
        retryable = code in {"RATE_LIMIT", "HTTP_RETRY_EXHAUSTED"}
        denied = code == "API_DENIED"
        if denied:
            return "permanently_unavailable", code
        if retryable:
            return "retryable", code
        return "failed", code
    if expected_days <= 0:
        return "not_applicable", "NOT_APPLICABLE"
    if looks_like_cap_hit(row_count, api=api, proven_cap=proven_cap):
        return "cap_hit", "ROW_CAP_INCOMPLETE"
    if row_count <= 0:
        return "failed", "EMPTY_SUCCESS"
    return "complete", None


def pagination_actually_supported(
    page0_rows: list[Any],
    page1_rows: list[Any],
    *,
    limit: int,
) -> bool:
    """True only when offset changes the payload. Same rows ⇒ offset ignored."""
    if not page0_rows:
        return False
    if len(page0_rows) < limit:
        return False
    return page1_rows != page0_rows


def pit_daily_basic_row(frame: pl.DataFrame, symbol: str, day: date) -> dict[str, Any] | None:
    """Return the row dated D. Never mix later share counts with earlier prices."""
    if frame is None or frame.is_empty():
        return None
    wanted = yyyymmdd(day)
    for row in frame.iter_rows(named=True):
        if str(row.get("ts_code") or "") != symbol:
            continue
        parsed = parse_tushare_date(row.get("trade_date"))
        if parsed == day or str(row.get("trade_date") or "") in {wanted, day.isoformat()}:
            return dict(row)
    return None


def reject_current_share_backfill() -> None:
    raise ValueError("Round 2 forbids today share count * historical price as PIT market cap")


def fill_confirmed(confirm: str | None = None) -> bool:
    value = confirm if confirm is not None else os.environ.get(FULL_FILL_GUARD)
    return str(value or "").strip().upper() == "YES"


def universe_fingerprint(members: list[UniverseMember]) -> str:
    lines = []
    for member in sorted(members, key=lambda item: item.symbol):
        list_d = "" if member.list_date is None else member.list_date.isoformat()
        delist_d = "" if member.delist_date is None else member.delist_date.isoformat()
        lines.append(f"{member.symbol}|{member.board}|{list_d}|{delist_d}|{member.list_status}")
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def process_rss_mb() -> float:
    """Current RSS in MiB. Darwin `ps -o rss` is kilobytes."""
    try:
        raw = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            text=True,
        ).strip().split()[0]
        return int(raw) / 1024.0
    except (OSError, ValueError, IndexError):
        return 0.0


@dataclass(frozen=True)
class FillRunConfig:
    rss_check_every: int = 50
    leak_mb_per_100_live: float = 80.0
    summary_every_symbols: int = 100
    checkpoint_every_symbols: int = 500
    gc_every: int = 25


def market_cap_from_daily_basic_row(row: dict[str, Any]) -> dict[str, Any]:
    """PIT cap is the same-day total_mv / circ_mv on the daily_basic row."""
    if row is None:
        raise ValueError("missing daily_basic row")
    return {
        "trade_date": row.get("trade_date"),
        "total_share": row.get("total_share"),
        "float_share": row.get("float_share"),
        "total_mv": row.get("total_mv"),
        "circ_mv": row.get("circ_mv"),
        "source": "daily_basic_same_day",
    }


def build_tasks(
    members: list[UniverseMember],
    trading_days: list[date],
    *,
    apis: tuple[FillApi, ...] = FILL_APIS,
    start: date = FETCH_START,
    end: date = FETCH_END,
) -> list[FillTask]:
    tasks: list[FillTask] = []
    window_days = [day for day in trading_days if start <= day <= end]
    for api in apis:
        for member in members:
            effective = member.effective_start(RESEARCH_START_DATE)
            expected = expected_days(
                window_days,
                list_date=effective,
                delist_date=member.delist_date,
                study_start=RESEARCH_START_DATE,
                study_end=end,
            )
            if not expected and api != "daily_basic":
                continue
            tasks.append(FillTask(
                api=api,
                symbol=member.symbol,
                start=start,
                end=end,
                expected_days=len(expected),
            ))
    later = {member.symbol for member in members if member.later_delisted}
    tasks.sort(key=lambda item: (
        FILL_APIS.index(item.api),
        0 if item.symbol in later else 1,
        item.symbol,
        item.start,
        item.end,
    ))
    return tasks


def legacy_raw_counts_as_complete(meta: dict[str, Any] | None, api: FillApi) -> bool:
    """Existing Stage C parquet is complete iff it exists and is not a proven cap-hit."""
    if not meta:
        return False
    rows = int(meta.get("row_count") or 0)
    if meta.get("complete") is False:
        return False
    if looks_like_cap_hit(rows, api=api, proven_cap=PROVEN_ROW_CAPS.get(api)):
        return False
    if api == "daily_basic" and rows <= 0:
        return False
    return not (rows <= 0 and api in {"daily", "adj_factor", "stk_limit"})


@dataclass
class FullMarketCacheFillPlan:
    members: list[UniverseMember]
    trading_days: list[date]
    cache: ResearchCache
    tasks: list[FillTask] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)
    run_stats: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        members: list[UniverseMember],
        trading_days: list[date],
        cache: ResearchCache,
        *,
        apis: tuple[FillApi, ...] = FILL_APIS,
    ) -> FullMarketCacheFillPlan:
        tasks = build_tasks(members, trading_days, apis=apis)
        plan = cls(members=members, trading_days=trading_days, cache=cache, tasks=tasks)
        plan.state = plan._load_state()
        plan._mark_existing_complete()
        plan.run_stats = {
            "cache_hits": plan.counts()["complete"],
            "live_calls": 0,
            "symbols_touched": 0,
            "rss_mb": process_rss_mb(),
            "started_at": datetime.now(UTC).isoformat(),
            "verdict": "READY",
            "universe_sha": universe_fingerprint(members),
        }
        return plan

    def state_path(self) -> Path:
        return self.cache.root / "derived" / f"{STATE_NAME}.json"

    def _load_state(self) -> dict[str, Any]:
        path = self.state_path()
        if not path.exists():
            return {"complete": {}, "failed": {}, "retryable": {}, "cap_hit": {}}
        return json.loads(path.read_text(encoding="utf-8"))

    def save_state(self) -> None:
        path = self.state_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.state, ensure_ascii=False, separators=(",", ":"), default=str),
            encoding="utf-8",
        )

    def _mark_existing_complete(self) -> None:
        complete = self.state.setdefault("complete", {})
        for task in self.tasks:
            if task.task_id in complete:
                continue
            meta_path = self.cache.meta_path(task.cache_id)
            if not meta_path.exists() or not self.cache.raw_path(task.cache_id).exists():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if legacy_raw_counts_as_complete(meta, task.api):
                complete[task.task_id] = {
                    "source": "existing_raw_cache",
                    "rows": meta.get("row_count"),
                    "complete": True,
                }

    def remaining(self) -> list[FillTask]:
        complete = self.state.get("complete") or {}
        cap_hit = self.state.get("cap_hit") or {}
        failed = self.state.get("failed") or {}
        denied = {
            key for key, item in failed.items()
            if str(item.get("code") or "") == "API_DENIED"
            or str(item.get("status") or "") == "permanently_unavailable"
        }
        skip = set(complete) | set(cap_hit) | denied
        return [task for task in self.tasks if task.task_id not in skip]

    def counts(self) -> dict[str, int]:
        complete = self.state.get("complete") or {}
        failed = self.state.get("failed") or {}
        retryable = self.state.get("retryable") or {}
        cap_hit = self.state.get("cap_hit") or {}
        remaining = self.remaining()
        return {
            "tasks": len(self.tasks),
            "complete": len(complete),
            "missing": len(remaining),
            "failed": len(failed),
            "retryable": len(retryable),
            "cap_hit": len(cap_hit),
            "permanently_unavailable": sum(
                1 for item in failed.values()
                if str(item.get("code") or "") == "API_DENIED"
            ),
        }

    def estimate_calls(self) -> dict[str, Any]:
        by_api: dict[str, int] = {api: 0 for api in FILL_APIS}
        cached_saved: dict[str, int] = {api: 0 for api in FILL_APIS}
        complete = self.state.get("complete") or {}
        for task in self.tasks:
            if task.task_id in complete:
                cached_saved[task.api] += 1
            else:
                by_api[task.api] += 1
        interval = 0.35
        new_calls = sum(by_api.values())
        best_s = new_calls * interval
        realistic_s = new_calls * 1.0
        return {
            "new_calls_by_api": by_api,
            "cached_calls_saved_by_api": cached_saved,
            "new_calls_total": new_calls,
            "min_interval_s": interval,
            "best_case_hours": round(best_s / 3600.0, 2),
            "realistic_hours": round(realistic_s / 3600.0, 2),
            "note": "Best case is min_interval only. Realistic adds retries/payload. Not exact.",
        }

    def execute_full_fill(
        self,
        query: QueryFn | None = None,
        *,
        confirm: str | None = None,
        proven_caps: dict[str, int] | None = None,
        config: FillRunConfig | None = None,
        rss_fn: Callable[[], float] | None = None,
        max_tasks: int | None = None,
    ) -> dict[str, Any]:
        if not fill_confirmed(confirm):
            raise RuntimeError(
                f"full-market download requires {FULL_FILL_GUARD}=YES after READY_FOR_FULL_FILL"
            )
        if query is None:
            raise RuntimeError("execute_full_fill requires a query callback")
        return self.run_until_interrupt(
            query,
            proven_caps=proven_caps,
            config=config,
            rss_fn=rss_fn,
            max_tasks=max_tasks,
        )

    def run_one(
        self,
        task: FillTask,
        query,
        *,
        proven_caps: dict[str, int] | None = None,
        interrupt: bool = False,
    ) -> FillStatus:
        if interrupt:
            raise KeyboardInterrupt
        if task.task_id in (self.state.get("complete") or {}):
            return "complete"
        proven = None if proven_caps is None else proven_caps.get(task.api)
        frame = None
        live_call = False
        try:
            if task.expected_days <= 0:
                rows = 0
                status, code = classify_fetch_result(
                    api=task.api,
                    row_count=0,
                    expected_days=0,
                    proven_cap=proven,
                )
                error = None
            else:
                live_call = True
                frame = query(task.api, task.params, task.fields)
                rows = 0 if frame is None else int(frame.height)
                status, code = classify_fetch_result(
                    api=task.api,
                    row_count=rows,
                    expected_days=task.expected_days,
                    proven_cap=proven,
                )
                error = None
        except TushareRequestError as exc:
            frame = None
            rows = 0
            live_call = True
            status, code = classify_fetch_result(
                api=task.api,
                row_count=0,
                expected_days=task.expected_days,
                error=str(exc),
                proven_cap=proven,
            )
            error = str(exc)
        record = {
            "task_id": task.task_id,
            "api": task.api,
            "symbol": task.symbol,
            "start": task.start.isoformat(),
            "end": task.end.isoformat(),
            "rows": rows,
            "complete": status == "complete",
            "status": status,
            "code": code,
            "error": error,
            "attempts": 1,
            "source": "fill",
        }
        bucket = {
            "complete": "complete",
            "retryable": "retryable",
            "cap_hit": "cap_hit",
            "failed": "failed",
            "permanently_unavailable": "failed",
            "not_applicable": "complete",
            "missing": "failed",
        }[status]
        self.state.setdefault(bucket, {})[task.task_id] = record
        if status == "complete" and frame is not None and not frame.is_empty():
            self.cache.store_raw(
                task.cache_id,
                frame,
                api_name=task.api,
                params=task.params,
                fields=task.fields,
                extra_meta={
                    "complete": True,
                    "source": "fill",
                    "attempts": 1,
                    "symbol": task.symbol,
                    "start": yyyymmdd(task.start),
                    "end": yyyymmdd(task.end),
                    "stored_at": datetime.now(UTC).isoformat(),
                },
            )
        self.save_state()
        if live_call:
            self.run_stats["live_calls"] = int(self.run_stats.get("live_calls") or 0) + 1
        frame = None
        return status

    def _cohort_counts(self) -> dict[str, Any]:
        later = {member.symbol for member in self.members if member.later_delisted}
        ipo = {
            member.symbol for member in self.members
            if member.list_date is not None and member.list_date >= RESEARCH_START_DATE
        }
        complete = self.state.get("complete") or {}
        failed = self.state.get("failed") or {}
        cap_hit = self.state.get("cap_hit") or {}
        retryable = self.state.get("retryable") or {}

        def api_bucket(symbols: set[str]) -> dict[str, int]:
            out = {api: {"complete": 0, "failed": 0, "incomplete": 0, "retryable": 0} for api in FILL_APIS}
            for task in self.tasks:
                if task.symbol not in symbols:
                    continue
                if task.task_id in complete:
                    out[task.api]["complete"] += 1
                elif task.task_id in failed:
                    out[task.api]["failed"] += 1
                elif task.task_id in cap_hit:
                    out[task.api]["incomplete"] += 1
                elif task.task_id in retryable:
                    out[task.api]["retryable"] += 1
            return out

        return {
            "later_delisted_total": len(later),
            "later_delisted": api_bucket(later),
            "ipo_total": len(ipo),
            "ipo": api_bucket(ipo),
        }

    def progress_payload(
        self,
        *,
        current: FillTask | None = None,
        elapsed_s: float = 0.0,
        rss_mb: float = 0.0,
        remaining_n: int | None = None,
        symbol_index: int = 0,
        symbols_in_api: int = 0,
    ) -> dict[str, Any]:
        counts = self.counts()
        live = int(self.run_stats.get("live_calls") or 0)
        remaining = counts["missing"] if remaining_n is None else remaining_n
        eta = None
        if live > 0 and remaining > 0 and elapsed_s > 0:
            eta = round(remaining * (elapsed_s / live), 1)
        by_api = {api: {"complete": 0, "failed": 0, "missing": 0, "cap_hit": 0} for api in FILL_APIS}
        complete = self.state.get("complete") or {}
        failed = self.state.get("failed") or {}
        cap_hit = self.state.get("cap_hit") or {}
        remaining_ids = {task.task_id for task in self.remaining()}
        for task in self.tasks:
            if task.task_id in complete:
                by_api[task.api]["complete"] += 1
            elif task.task_id in failed:
                by_api[task.api]["failed"] += 1
            elif task.task_id in cap_hit:
                by_api[task.api]["cap_hit"] += 1
            elif task.task_id in remaining_ids:
                by_api[task.api]["missing"] += 1
        payload = {
            "kind": PROGRESS_AUDIT,
            "universe_sha": self.run_stats.get("universe_sha"),
            "symbol_count": len(self.members),
            "tasks_total": counts["tasks"],
            "tasks_complete": counts["complete"],
            "failed": counts["failed"],
            "retryable": counts["retryable"],
            "cap_hit": counts["cap_hit"],
            "remaining": remaining,
            "cache_hits": int(self.run_stats.get("cache_hits") or 0),
            "live_calls": live,
            "elapsed_s": round(elapsed_s, 1),
            "estimated_remaining_s": eta,
            "rss_mb": round(rss_mb, 1),
            "current_symbol": None if current is None else current.symbol,
            "current_api": None if current is None else current.api,
            "symbol_index": symbol_index,
            "symbols_in_api": symbols_in_api,
            "by_api": by_api,
            "verdict": self.run_stats.get("verdict") or "RUNNING",
        }
        payload.update(self._cohort_counts())
        return payload

    def write_progress(self, payload: dict[str, Any]) -> Path:
        return self.cache.write_audit(PROGRESS_AUDIT, payload)

    def run_until_interrupt(
        self,
        query,
        *,
        max_tasks: int | None = None,
        interrupt_after: int | None = None,
        proven_caps: dict[str, int] | None = None,
        config: FillRunConfig | None = None,
        rss_fn: Callable[[], float] | None = None,
    ) -> dict[str, int]:
        cfg = config or FillRunConfig()
        rss = rss_fn or process_rss_mb
        started = time.perf_counter()
        rss_last = rss()
        live_last = int(self.run_stats.get("live_calls") or 0)
        leak_strikes = 0
        done = 0
        last_api = None
        symbols_in_api = 0
        symbol_index = 0
        last_summary_symbol = 0
        last_checkpoint_symbol = 0
        self.run_stats["verdict"] = "RUNNING"
        pending = self.remaining()
        try:
            for task in pending:
                if max_tasks is not None and done >= max_tasks:
                    break
                if last_api != task.api:
                    last_api = task.api
                    symbol_index = 0
                    last_summary_symbol = 0
                    last_checkpoint_symbol = 0
                    symbols_in_api = len({item.symbol for item in pending if item.api == task.api})
                symbol_index += 1
                self.run_stats["symbols_touched"] = int(self.run_stats.get("symbols_touched") or 0) + 1
                self.run_one(
                    task,
                    query,
                    proven_caps=proven_caps,
                    interrupt=interrupt_after is not None and done >= interrupt_after,
                )
                done += 1
                live_now = int(self.run_stats.get("live_calls") or 0)
                if cfg.gc_every and done % cfg.gc_every == 0:
                    gc.collect()
                rss_now = rss()
                self.run_stats["rss_mb"] = rss_now
                if (
                    cfg.rss_check_every > 0
                    and live_now > 0
                    and live_now - live_last >= cfg.rss_check_every
                ):
                    delta_live = max(live_now - live_last, 1)
                    rate = (rss_now - rss_last) / delta_live * 100.0
                    if live_now >= cfg.rss_check_every * 2 and rate > cfg.leak_mb_per_100_live:
                        leak_strikes += 1
                    else:
                        leak_strikes = 0
                    rss_last = rss_now
                    live_last = live_now
                    if leak_strikes >= 2:
                        self.run_stats["verdict"] = MEMORY_GROWTH_LEAK
                        self.state["memory_growth_leak"] = True
                        self.save_state()
                        payload = self.progress_payload(
                            current=task,
                            elapsed_s=time.perf_counter() - started,
                            rss_mb=rss_now,
                            remaining_n=max(len(pending) - done, 0),
                            symbol_index=symbol_index,
                            symbols_in_api=symbols_in_api,
                        )
                        self.write_progress(payload)
                        print(json.dumps({"verdict": MEMORY_GROWTH_LEAK, "rss_mb": round(rss_now, 1)}, indent=2))
                        return self.counts()
                if symbol_index - last_summary_symbol >= cfg.summary_every_symbols or done == 1:
                    last_summary_symbol = symbol_index
                    elapsed = time.perf_counter() - started
                    remaining_n = max(len(pending) - done, 0)
                    print(
                        f"task {done}/{len(pending)} "
                        f"symbol {symbol_index}/{symbols_in_api} "
                        f"{task.symbol} {task.api} "
                        f"complete={self.counts()['complete']} "
                        f"failed={self.counts()['failed']} "
                        f"remaining={remaining_n} "
                        f"cache_hits={self.run_stats.get('cache_hits')} "
                        f"live={self.run_stats.get('live_calls')} "
                        f"rss_mb={rss_now:.0f} "
                        f"elapsed_s={elapsed:.0f}",
                        flush=True,
                    )
                if symbol_index - last_checkpoint_symbol >= cfg.checkpoint_every_symbols:
                    last_checkpoint_symbol = symbol_index
                    self.write_progress(self.progress_payload(
                        current=task,
                        elapsed_s=time.perf_counter() - started,
                        rss_mb=rss_now,
                        remaining_n=max(len(pending) - done, 0),
                        symbol_index=symbol_index,
                        symbols_in_api=symbols_in_api,
                    ))
        except KeyboardInterrupt:
            self.state["interrupted"] = True
            self.run_stats["verdict"] = "INTERRUPTED"
            self.save_state()
        else:
            if self.run_stats.get("verdict") != MEMORY_GROWTH_LEAK:
                self.run_stats["verdict"] = "COMPLETE" if not self.remaining() else "PARTIAL"
        self.write_progress(self.progress_payload(
            elapsed_s=time.perf_counter() - started,
            rss_mb=rss(),
        ))
        return self.counts()

    def to_dict(self) -> dict[str, Any]:
        later = [m.symbol for m in self.members if m.later_delisted]
        return {
            "kind": PLAN_AUDIT,
            "window": {
                "research_start": RESEARCH_START_DATE.isoformat(),
                "fetch_start": FETCH_START.isoformat(),
                "fetch_end": FETCH_END.isoformat(),
            },
            "apis": list(FILL_APIS),
            "symbol_count": len(self.members),
            "later_delisted": len(later),
            "universe_sha": self.run_stats.get("universe_sha") or universe_fingerprint(self.members),
            "api_specs": {name: spec.__dict__ for name, spec in API_SPECS.items()},
            "daily_basic_expected": DailyBasicExpectedSemantics().__dict__,
            "counts": self.counts(),
            "estimates": self.estimate_calls(),
            "full_fill_disabled": not fill_confirmed(),
            "sequential": True,
            "memory_safe": True,
        }


def write_plan_audit(plan: FullMarketCacheFillPlan) -> Path:
    return plan.cache.write_audit(PLAN_AUDIT, plan.to_dict())


def write_universe_audit(plan: FullMarketCacheFillPlan) -> Path:
    later = [member for member in plan.members if member.later_delisted]
    ipo = [
        member for member in plan.members
        if member.list_date is not None and member.list_date >= RESEARCH_START_DATE
    ]
    payload = {
        "kind": UNIVERSE_AUDIT,
        "universe_sha": universe_fingerprint(plan.members),
        "unique_symbols": len(plan.members),
        "current_listed": sum(
            1 for member in plan.members if member.list_status == "L" and member.delist_date is None
        ),
        "later_delisted": len(later),
        "ipo_on_or_after_2017": len(ipo),
        "boards": {
            "main": sum(1 for member in plan.members if member.board == "main"),
            "chinext": sum(1 for member in plan.members if member.board == "chinext"),
            "star": sum(1 for member in plan.members if member.board == "star"),
            "bj": sum(1 for member in plan.members if member.board == "bj"),
        },
        "survivor_filtered": False,
    }
    return plan.cache.write_audit(UNIVERSE_AUDIT, payload)


def token_payload_is_redacted(payload: Mapping[str, Any] | None) -> bool:
    blob = json.dumps(sanitize(payload), default=str).lower()
    return "token" not in blob and "tushare_token" not in blob


def main() -> int:
    """Plan always. Live fill only with token + FULL_MARKET_FILL_CONFIRM=YES."""
    from app.research.tushare.client import TokenMissingError, TushareClient, require_token
    from app.research.tushare.dynamic_universe import members_from_stock_basic
    from app.research.tushare.fetch import TushareFetcher
    from app.research.tushare.stage_c_full import research_window_calendar

    cache = ResearchCache.default()
    try:
        require_token()
        token_ok = True
    except TokenMissingError:
        token_ok = False
        payload = {
            "kind": PLAN_AUDIT,
            "token_available": False,
            "verdict": "TOKEN_MISSING",
            "full_download_started": False,
        }
        cache.write_audit(PLAN_AUDIT, payload)
        print(json.dumps({"verdict": "TOKEN_MISSING"}, indent=2))
        return 2

    dummy = TushareClient(
        transport=lambda _: (_ for _ in ()).throw(TushareRequestError("cache-only")),
        min_interval=0,
        max_attempts=1,
    )
    fetcher = TushareFetcher(dummy, cache)
    members = members_from_stock_basic(fetcher.stock_basic())
    days = research_window_calendar(fetcher)
    plan = FullMarketCacheFillPlan.build(members, days, cache)
    write_universe_audit(plan)
    path = write_plan_audit(plan)
    if not fill_confirmed():
        print(json.dumps({
            "plan": str(path),
            "token_available": token_ok,
            "universe_sha": plan.run_stats.get("universe_sha"),
            **plan.counts(),
            "estimates": plan.estimate_calls(),
            "verdict": f"set {FULL_FILL_GUARD}=YES to start",
            "full_download_started": False,
        }, indent=2, default=str))
        return 0

    client = TushareClient()
    print(json.dumps({
        "verdict": "STARTING_FULL_FILL",
        "token_available": True,
        "universe_sha": plan.run_stats.get("universe_sha"),
        "symbol_count": len(members),
        **plan.counts(),
        "estimates": plan.estimate_calls(),
    }, indent=2, default=str), flush=True)
    counts = plan.execute_full_fill(client.query, confirm="YES")
    print(json.dumps({
        "verdict": plan.run_stats.get("verdict"),
        "full_download_started": True,
        **counts,
    }, indent=2, default=str), flush=True)
    if plan.run_stats.get("verdict") == MEMORY_GROWTH_LEAK:
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

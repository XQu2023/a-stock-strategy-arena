"""Load frozen Stage C market data for the arena. Read-only; does not rewrite sample."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import polars as pl

from app.research.arena.spec import spec_sha256
from app.research.tushare.audit import evaluate_snapshots
from app.research.tushare.bj_suspend_forensics import load_json
from app.research.tushare.cache import ResearchCache
from app.research.tushare.client import (
    TokenMissingError,
    TushareClient,
    TushareRequestError,
    require_token,
)
from app.research.tushare.fetch import TushareFetcher
from app.research.tushare.limits import lookup_stk_limit_pair, parse_limit_price
from app.research.tushare.mapping import (
    archive_fetch_start,
    board_of,
    daily_to_raw_ohlcv,
    parse_tushare_date,
    risk_intervals_from_stock_st,
)
from app.research.tushare.normalize import (
    attach_st_intervals,
    build_snapshots,
    expected_days,
    lifetime_from_stock_basic,
    listed_vs_delisted,
)
from app.research.tushare.pit_validation import FROZEN_STAGE_B_END, FROZEN_STAGE_B_START
from app.research.tushare.stage_c import SAMPLE_C_AUDIT_NAME
from app.research.tushare.stage_c_full import FROZEN_SAMPLE_SHA256, research_window_calendar
from app.research.universe import HistoricalUniverse


def cache_only_client() -> TushareClient:
    try:
        require_token()
        return TushareClient()
    except TokenMissingError:
        return TushareClient(
            transport=lambda _: (_ for _ in ()).throw(TushareRequestError("cache-only")),
            min_interval=0,
            max_attempts=1,
        )


@dataclass
class ArenaMarket:
    symbols: tuple[str, ...]
    dates: tuple[date, ...]
    trade_start_index: int
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    amount: np.ndarray
    adj_factor: np.ndarray
    present: np.ndarray
    eligible: np.ndarray
    up_limit: np.ndarray
    down_limit: np.ndarray
    limit_source: np.ndarray
    universe: HistoricalUniverse
    sample_sha256: str
    spec_sha256: str
    limits_by_key: dict[tuple[str, date], dict[str, Any]]
    eligible_map: dict[tuple[str, date], bool]

    def limit_lookup(self, symbol: str, day: date) -> tuple[float | None, float | None, str]:
        row = self.limits_by_key.get((symbol, day), {})
        return lookup_stk_limit_pair(row.get("up_limit"), row.get("down_limit"))

    def eligible_lookup(self, symbol: str, day: date) -> bool:
        return bool(self.eligible_map.get((symbol, day), False))


def _sha256_file(path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_arena_market(*, cache: ResearchCache | None = None) -> ArenaMarket:
    cache = cache or ResearchCache.default()
    sample_path = cache.root / "audit" / f"{SAMPLE_C_AUDIT_NAME}.json"
    sample_sha = _sha256_file(sample_path)
    if sample_sha != FROZEN_SAMPLE_SHA256:
        raise RuntimeError(f"frozen sample SHA changed: {sample_sha}")
    sample = load_json(sample_path)
    members = list(sample.get("members") or [])
    client = cache_only_client()
    fetcher = TushareFetcher(client, cache)
    basics = fetcher.stock_basic()
    basic_by_symbol = {str(row["ts_code"]): row for row in basics.iter_rows(named=True)}
    cal = research_window_calendar(fetcher)
    start, end = FROZEN_STAGE_B_START, FROZEN_STAGE_B_END
    window_days = [day for day in cal if start <= day <= end]
    fetch_start = archive_fetch_start("C", start)
    st_result = fetcher.stock_st_range(start, end)

    symbols: list[str] = []
    boards: dict[str, str] = {}
    listing: dict[str, str] = {}
    primaries: dict[str, str] = {}
    lifetimes = []
    snapshots = []
    present_keys: set[tuple[str, date]] = set()
    bars: dict[tuple[str, date], dict[str, Any]] = {}
    adj_by_symbol: dict[str, dict[date, float]] = {}
    limits_by_key: dict[tuple[str, date], dict[str, Any]] = {}
    dates_set: set[date] = set()

    for member in members:
        symbol = str(member["symbol"])
        row = basic_by_symbol.get(symbol)
        if row is None:
            continue
        symbols.append(symbol)
        lifetime = lifetime_from_stock_basic(row)
        boards[symbol] = board_of(symbol, str(row.get("market") or ""))
        listing[symbol] = listed_vs_delisted(lifetime)
        primaries[symbol] = str(member.get("primary") or "")
        expected = expected_days(
            window_days,
            list_date=lifetime.list_date,
            delist_date=lifetime.delist_date,
            study_start=start,
            study_end=end,
        )
        daily = fetcher.daily(symbol, fetch_start, end)
        adj = fetcher.adj_factor(symbol, fetch_start, end)
        limits = fetcher.stk_limit(symbol, fetch_start, end)
        if st_result.calendar_ok:
            if st_result.frame.is_empty() or "ts_code" not in st_result.frame.columns:
                member_st = st_result.frame
            else:
                member_st = st_result.frame.filter(pl.col("ts_code") == symbol)
            intervals, st_known = risk_intervals_from_stock_st(
                member_st,
                query_ok=True,
                coverage_complete=st_result.transport_complete,
                study_start=start,
                study_end=end,
                successful_days=st_result.content_ok_days(),
                open_days=set(st_result.open_days),
            )
        else:
            member_st = st_result.frame
            intervals, st_known = (), False
        lifetime = attach_st_intervals(lifetime, intervals, known=st_known)
        lifetimes.append(lifetime)
        adj_by_date: dict[date, float] = {}
        if adj is not None and not adj.is_empty():
            for item in adj.iter_rows(named=True):
                day = parse_tushare_date(item.get("trade_date"))
                try:
                    factor = float(item.get("adj_factor"))
                except (TypeError, ValueError):
                    continue
                if day is not None and np.isfinite(factor) and factor > 0:
                    adj_by_date[day] = factor
        adj_by_symbol[symbol] = adj_by_date
        if daily is None:
            daily = pl.DataFrame()
        raw = daily_to_raw_ohlcv(daily)
        for bar in ([] if raw.is_empty() else raw.iter_rows(named=True)):
            day = bar.get("date")
            if day is None or day < fetch_start or day > end:
                continue
            present_keys.add((symbol, day))
            bars[(symbol, day)] = bar
            dates_set.add(day)
        if limits is not None and not limits.is_empty():
            for item in limits.iter_rows(named=True):
                day = parse_tushare_date(item.get("trade_date"))
                if day is not None:
                    limits_by_key[(symbol, day)] = item
        snapshots.extend(build_snapshots(
            symbol=symbol,
            lifetime=lifetime,
            expected=expected,
            daily=daily,
            st_rows=member_st,
            st_query_ok=st_result.calendar_ok,
            st_coverage_complete=st_result.transport_complete,
            study_end=end,
            adj_by_date=adj_by_date,
            st_complete_days=st_result.content_ok_days() if st_result.calendar_ok else None,
        ))

    dates = tuple(sorted(dates_set))
    if not dates:
        raise RuntimeError("arena market has no dates")
    trade_start_index = next(i for i, day in enumerate(dates) if day >= start)
    symbol_index = {symbol: i for i, symbol in enumerate(symbols)}
    shape = (len(dates), len(symbols))
    open_px = np.full(shape, np.nan)
    high_px = np.full(shape, np.nan)
    low_px = np.full(shape, np.nan)
    close_px = np.full(shape, np.nan)
    volume = np.full(shape, np.nan)
    amount = np.full(shape, np.nan)
    adj_factor = np.full(shape, np.nan)
    present = np.zeros(shape, dtype=bool)
    up_limit = np.full(shape, np.nan)
    down_limit = np.full(shape, np.nan)
    limit_source = np.zeros(shape, dtype=np.int8)
    date_index = {day: i for i, day in enumerate(dates)}

    for (symbol, day), bar in bars.items():
        j = symbol_index[symbol]
        i = date_index[day]
        close = parse_limit_price(bar.get("raw_close")) or parse_limit_price(bar.get("close"))
        open_px[i, j] = parse_limit_price(bar.get("raw_open")) or parse_limit_price(bar.get("open")) or np.nan
        high_px[i, j] = parse_limit_price(bar.get("raw_high")) or parse_limit_price(bar.get("high")) or np.nan
        low_px[i, j] = parse_limit_price(bar.get("raw_low")) or parse_limit_price(bar.get("low")) or np.nan
        close_px[i, j] = close if close is not None else np.nan
        volume[i, j] = float(bar["volume"]) if bar.get("volume") is not None else np.nan
        amount[i, j] = float(bar["amount"]) if bar.get("amount") is not None else np.nan
        present[i, j] = np.isfinite(close_px[i, j]) and close_px[i, j] > 0
        factor = adj_by_symbol[symbol].get(day)
        if factor is not None:
            adj_factor[i, j] = factor
        row_limit = limits_by_key.get((symbol, day), {})
        up, down, source = lookup_stk_limit_pair(row_limit.get("up_limit"), row_limit.get("down_limit"))
        if up is not None:
            up_limit[i, j] = up
        if down is not None:
            down_limit[i, j] = down
            limit_source[i, j] = 1 if source == "stk_limit" else 0

    for j in range(adj_factor.shape[1]):
        last = np.nan
        for i in range(adj_factor.shape[0]):
            if np.isfinite(adj_factor[i, j]):
                last = adj_factor[i, j]
            elif np.isfinite(last):
                adj_factor[i, j] = last

    verdicts, _coverage = evaluate_snapshots(
        snapshots,
        present_dates=present_keys,
        boards=boards,
        listing=listing,
        categories={item["symbol"]: tuple(item.get("categories") or ()) for item in members},
        primaries=primaries,
    )
    eligible_map = {(v.symbol, v.trade_date): v.eligibility == "eligible" for v in verdicts}
    eligible = np.zeros(shape, dtype=bool)
    for (symbol, day), ok in eligible_map.items():
        if ok and symbol in symbol_index and day in date_index:
            eligible[date_index[day], symbol_index[symbol]] = True

    return ArenaMarket(
        symbols=tuple(symbols),
        dates=dates,
        trade_start_index=trade_start_index,
        open=open_px,
        high=high_px,
        low=low_px,
        close=close_px,
        volume=volume,
        amount=amount,
        adj_factor=adj_factor,
        present=present,
        eligible=eligible,
        up_limit=up_limit,
        down_limit=down_limit,
        limit_source=limit_source,
        universe=HistoricalUniverse.from_lifetimes(lifetimes),
        sample_sha256=sample_sha,
        spec_sha256=spec_sha256(),
        limits_by_key=limits_by_key,
        eligible_map=eligible_map,
    )

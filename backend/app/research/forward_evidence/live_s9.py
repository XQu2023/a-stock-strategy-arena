"""Frozen S9 + Practical V1 scoring on SelectionMarket arrays. No parameter changes."""
from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import polars as pl

from app.price_limits import CHINEXT_REFORM_DATE, MAIN_BOARD_ST_LIMIT_CHANGE_DATE, board_kind
from app.research.arena.s9_practical_v1_information import apply_practical, practical_clause_masks
from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.selection_features import history_ok
from app.research.arena.selection_market import SelectionMarket, load_selection_market, vectorized_gate
from app.research.arena.selection_spec import MIN_HISTORY_SESSIONS
from app.research.arena.trading_run import _adj
from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.constants import DISCOVERY_CUTOFF, SOURCE_COMPLETE
from app.research.forward_evidence.data_provider import ForwardEvidenceDataProvider
from app.research.forward_evidence.market_view import TemporaryScoringView
from app.research.tushare.dynamic_universe import listed_mask, members_from_stock_basic
from app.research.tushare.mapping import parse_tushare_date, yyyymmdd
from app.research.tushare.pit_validation import FROZEN_STAGE_B_START

STOCK_BASIC_UTF8_SCHEMA: dict[str, pl.DataType] = {
    "ts_code": pl.Utf8,
    "symbol": pl.Utf8,
    "name": pl.Utf8,
    "market": pl.Utf8,
    "exchange": pl.Utf8,
    "list_status": pl.Utf8,
    "list_date": pl.Utf8,
    "delist_date": pl.Utf8,
}
_DATE_FIELDS = frozenset({"list_date", "delist_date"})


def _utf8_stock_basic_cell(value: Any, *, date_field: bool) -> str | None:
    if value is None or value == "":
        return None
    if date_field:
        parsed = parse_tushare_date(value)
        if parsed is not None:
            return yyyymmdd(parsed)
        text = str(value).strip()
        return text or None
    text = str(value).strip()
    return text or None


def stock_basic_frame_from_rows(rows: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> pl.DataFrame:
    """Typed Utf8 stock_basic frame. No Polars dict-schema inference."""
    normalized: list[dict[str, str | None]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        normalized.append(
            {
                name: _utf8_stock_basic_cell(row.get(name), date_field=name in _DATE_FIELDS)
                for name in STOCK_BASIC_UTF8_SCHEMA
            }
        )
    if not normalized:
        return pl.DataFrame(schema=STOCK_BASIC_UTF8_SCHEMA)
    return pl.DataFrame(normalized, schema=STOCK_BASIC_UTF8_SCHEMA)


def _members_from_provider(provider: ForwardEvidenceDataProvider, session_date: date):
    snap = provider.load_source("stock_basic", session_date)
    if snap.status != SOURCE_COMPLETE or not snap.rows:
        return []
    return members_from_stock_basic(stock_basic_frame_from_rows(snap.rows))


def _fill_day(
    rows: tuple[dict[str, Any], ...],
    *,
    col: str,
    dest: np.ndarray,
    i: int,
    symbol_index: dict[str, int],
) -> None:
    for row in rows:
        j = symbol_index.get(str(row.get("ts_code") or ""))
        if j is None:
            continue
        value = row.get(col)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number):
            dest[i, j] = number


def extend_from_provider(
    market: SelectionMarket,
    *,
    members: list[Any],
    provider: ForwardEvidenceDataProvider,
    forward_days: list[date],
) -> tuple[SelectionMarket, dict[str, Any]]:
    usable = []
    quality: dict[str, Any] = {"days_appended": [], "missing": []}
    for day in forward_days:
        if day <= DISCOVERY_CUTOFF:
            continue
        snap = provider.load_source("daily", day)
        if snap.status != SOURCE_COMPLETE or not snap.rows:
            quality["missing"].append(day.isoformat())
            continue
        usable.append(day)
    if not usable:
        return market, quality
    n_old, n_sym = market.close.shape
    n_days = n_old + len(usable)
    all_days = list(market.dates) + usable
    symbol_index = {symbol: j for j, symbol in enumerate(market.symbols)}
    open_ = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    high = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    low = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    close = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    volume = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    amount = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    adj = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    circ = np.full((n_days, n_sym), np.nan, dtype=np.float32)
    st_known = np.zeros((n_days, n_sym), dtype=bool)
    open_[:n_old] = market.open
    high[:n_old] = market.high
    low[:n_old] = market.low
    close[:n_old] = market.close
    volume[:n_old] = market.volume
    amount[:n_old] = market.amount
    adj[:n_old] = market.adj
    circ[:n_old] = market.circ_mv
    st_known[:n_old] = market.st_known
    for k, day in enumerate(usable):
        i = n_old + k
        daily = provider.load_source("daily", day)
        af = provider.load_source("adj_factor", day)
        basic = provider.load_source("daily_basic", day)
        st = provider.load_source("stock_st", day)
        _fill_day(daily.rows, col="open", dest=open_, i=i, symbol_index=symbol_index)
        _fill_day(daily.rows, col="high", dest=high, i=i, symbol_index=symbol_index)
        _fill_day(daily.rows, col="low", dest=low, i=i, symbol_index=symbol_index)
        _fill_day(daily.rows, col="close", dest=close, i=i, symbol_index=symbol_index)
        _fill_day(daily.rows, col="vol", dest=volume, i=i, symbol_index=symbol_index)
        _fill_day(daily.rows, col="amount", dest=amount, i=i, symbol_index=symbol_index)
        _fill_day(af.rows, col="adj_factor", dest=adj, i=i, symbol_index=symbol_index)
        _fill_day(basic.rows, col="circ_mv", dest=circ, i=i, symbol_index=symbol_index)
        listed_today = listed_mask(members, [day], study_start=FROZEN_STAGE_B_START, study_end=day)
        if listed_today.shape[1] != n_sym:
            raise ValueError(
                f"listed_mask width {listed_today.shape[1]} != frozen universe {n_sym}"
            )
        if st.status == SOURCE_COMPLETE:
            st_known[i, listed_today[0]] = True
            for row in st.rows:
                j = symbol_index.get(str(row.get("ts_code") or ""))
                if j is not None:
                    st_known[i, j] = True
        quality["days_appended"].append(day.isoformat())
    listed = listed_mask(members, all_days, study_start=FROZEN_STAGE_B_START, study_end=all_days[-1])
    st_blocks = np.zeros((n_days, n_sym), dtype=bool)
    day_ord = np.array([day.toordinal() for day in all_days], dtype=np.int32)
    chinxt_legacy = day_ord < CHINEXT_REFORM_DATE.toordinal()
    main_st = day_ord < MAIN_BOARD_ST_LIMIT_CHANGE_DATE.toordinal()
    for j, symbol in enumerate(market.symbols):
        kind = board_kind(symbol)
        if kind == "main":
            st_blocks[:, j] = main_st
        elif kind == "chinext":
            st_blocks[:, j] = chinxt_legacy
    gate = vectorized_gate(
        listed=listed, open_=open_, high=high, low=low, close=close,
        volume=volume, adj=adj, st_known=st_known, st_blocks=st_blocks,
    )
    adj_close = _adj(close, adj)
    hist = history_ok(adj_close, MIN_HISTORY_SESSIONS)
    eligible = gate & hist & np.isfinite(circ) & np.isfinite(adj_close)
    extended = SelectionMarket(
        symbols=market.symbols,
        dates=tuple(all_days),
        later_delisted=market.later_delisted,
        listed=listed,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        amount=amount,
        adj=adj,
        circ_mv=circ,
        st_known=st_known,
        eligible=eligible,
        universe_sha=market.universe_sha,
        peak_rss_mb=market.peak_rss_mb,
        leak=market.leak,
    )
    return extended, quality


class FrozenOosPathSignalComputer:
    """Same frozen S9 engine + Practical V1 overlay as official Forward OOS scoring."""

    def __init__(self, provider: ForwardEvidenceDataProvider, forward_days: list[date]) -> None:
        self.provider = provider
        self.forward_days = list(forward_days)
        self.original_s9: list[str] = []
        self.practical: list[str] = []
        self.names: dict[str, str] = {}
        self.quality: dict[str, Any] = {}
        self.extended = None

    def score_session(
        self,
        session_date: date,
        *,
        universe: list[str],
        view: TemporaryScoringView,
        calendar: TradingCalendar,
    ) -> list[dict[str, Any]]:
        del view, calendar
        market = load_selection_market()
        live_members = _members_from_provider(self.provider, session_date)
        by_code = {member.symbol: member for member in live_members}
        missing = [symbol for symbol in market.symbols if symbol not in by_code]
        if missing:
            raise RuntimeError(
                f"live stock_basic missing {len(missing)} frozen-universe symbols"
            )
        members = [by_code[symbol] for symbol in market.symbols]
        self.names = {member.symbol: member.name for member in members}
        extended, quality = extend_from_provider(
            market,
            members=members,
            provider=self.provider,
            forward_days=self.forward_days,
        )
        self.quality = quality
        self.extended = extended
        if session_date not in extended.dates:
            return []
        i = list(extended.dates).index(session_date)
        feat = prepare_features(
            adj_open=_adj(extended.open, extended.adj),
            adj_high=_adj(extended.high, extended.adj),
            adj_low=_adj(extended.low, extended.adj),
            adj_close=_adj(extended.close, extended.adj),
            volume=extended.volume.astype(np.float64),
            amount=extended.amount.astype(np.float64),
            circ_mv=extended.circ_mv.astype(np.float64),
            eligible=extended.eligible,
        )
        masks = build_engine_masks(feat)
        clauses = practical_clause_masks(
            raw_close=extended.close.astype(np.float64),
            amount=extended.amount.astype(np.float64),
        )
        practical = apply_practical(masks["S9"], clauses)
        allowed = set(universe)
        self.original_s9 = [
            extended.symbols[j]
            for j in range(len(extended.symbols))
            if bool(masks["S9"][i, j]) and extended.symbols[j] in allowed
        ]
        self.practical = [
            extended.symbols[j]
            for j in range(len(extended.symbols))
            if bool(practical[i, j]) and extended.symbols[j] in allowed
        ]
        return [{"symbol": symbol, "signal_date": session_date.isoformat()} for symbol in self.practical]

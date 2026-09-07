"""Frozen S9 + Practical V1 scoring. No parameter changes."""
from __future__ import annotations

from datetime import date
from typing import Any, Protocol

import numpy as np

from app.research.arena.s9_practical_v1_information import apply_practical, practical_clause_masks
from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.trading_run import _adj
from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.market_view import TemporaryScoringView
from app.research.forward_evidence.source_guards import require_s9_identity


class SignalComputer(Protocol):
    def score_session(
        self,
        session_date: date,
        *,
        universe: list[str],
        view: TemporaryScoringView,
        calendar: TradingCalendar,
    ) -> list[dict[str, Any]]:
        """Return Practical V1 S9 signals for a completed session."""


class FixedSignalComputer:
    """Test inject. Does not invent production signals."""

    def __init__(self, signals: dict[date, list[dict[str, Any]]]) -> None:
        self.signals = dict(signals)

    def score_session(
        self,
        session_date: date,
        *,
        universe: list[str],
        view: TemporaryScoringView,
        calendar: TradingCalendar,
    ) -> list[dict[str, Any]]:
        allowed = set(universe)
        return [row for row in self.signals.get(session_date, []) if row["symbol"] in allowed]


class FrozenS9SignalComputer:
    """Score with frozen S9 engine + Practical V1 overlay."""

    def __init__(self, *, repo=None) -> None:
        self.identity = require_s9_identity(repo=repo)

    def score_session(
        self,
        session_date: date,
        *,
        universe: list[str],
        view: TemporaryScoringView,
        calendar: TradingCalendar,
    ) -> list[dict[str, Any]]:
        days = [day for day in calendar.trading_days if day <= session_date]
        if session_date not in days:
            return []
        symbols = tuple(sorted(universe))
        n_days = len(days)
        n_sym = len(symbols)
        raw_open = np.full((n_days, n_sym), np.nan)
        raw_high = np.full((n_days, n_sym), np.nan)
        raw_low = np.full((n_days, n_sym), np.nan)
        raw_close = np.full((n_days, n_sym), np.nan)
        volume = np.full((n_days, n_sym), np.nan)
        amount = np.full((n_days, n_sym), np.nan)
        adj = np.full((n_days, n_sym), np.nan)
        eligible = np.zeros((n_days, n_sym), dtype=bool)
        index = {symbol: j for j, symbol in enumerate(symbols)}
        day_index = {day: i for i, day in enumerate(days)}
        for (symbol, day), bar in view.bars.items():
            if symbol not in index or day not in day_index:
                continue
            i, j = day_index[day], index[symbol]
            raw_open[i, j] = bar.open
            raw_high[i, j] = bar.high
            raw_low[i, j] = bar.low
            raw_close[i, j] = bar.close
            volume[i, j] = bar.vol
            amount[i, j] = bar.amount
            adj[i, j] = bar.adj_factor
            eligible[i, j] = np.isfinite(bar.close) and bar.close > 0
        feat = prepare_features(
            adj_open=_adj(raw_open, adj),
            adj_high=_adj(raw_high, adj),
            adj_low=_adj(raw_low, adj),
            adj_close=_adj(raw_close, adj),
            volume=volume,
            amount=amount,
            circ_mv=np.full((n_days, n_sym), np.nan),
            eligible=eligible,
        )
        masks = build_engine_masks(feat)
        clauses = practical_clause_masks(raw_close=raw_close, amount=amount)
        practical = apply_practical(masks["S9"], clauses)
        i = day_index[session_date]
        out: list[dict[str, Any]] = []
        for j, symbol in enumerate(symbols):
            if not bool(practical[i, j]):
                continue
            out.append({"symbol": symbol, "signal_date": session_date.isoformat()})
        return out

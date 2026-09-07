"""Temporary Forward scoring view. Forward bars never write back to Research."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol

import numpy as np

from app.research.arena.trading_run import _adj
from app.research.forward_evidence.constants import DISCOVERY_CUTOFF, SOURCE_COMPLETE
from app.research.forward_evidence.data_provider import ForwardEvidenceDataProvider
from app.research.forward_evidence.dates import parse_ymd


@dataclass(frozen=True)
class Bar:
    open: float
    high: float
    low: float
    close: float
    vol: float
    amount: float
    adj_factor: float


class HistoricalBarReader(Protocol):
    def load_through(self, cutoff: date) -> dict[tuple[str, date], Bar]:
        """Read-only bars with session_date <= cutoff."""


@dataclass
class InMemoryHistoricalReader:
    bars: dict[tuple[str, date], Bar]

    def load_through(self, cutoff: date) -> dict[tuple[str, date], Bar]:
        limit = min(cutoff, DISCOVERY_CUTOFF)
        return {key: bar for key, bar in self.bars.items() if key[1] <= limit}


@dataclass
class TemporaryScoringView:
    bars: dict[tuple[str, date], Bar] = field(default_factory=dict)
    research_writes: int = 0

    def get(self, symbol: str, day: date) -> Bar | None:
        return self.bars.get((symbol, day))

    def adj_open(self, symbol: str, day: date) -> float | None:
        bar = self.get(symbol, day)
        if bar is None:
            return None
        val = _adj(np.array([bar.open]), np.array([bar.adj_factor]))[0]
        return None if not np.isfinite(val) else float(val)

    def adj_px(self, symbol: str, day: date, field: str) -> float | None:
        bar = self.get(symbol, day)
        if bar is None:
            return None
        raw = float(getattr(bar, field))
        val = _adj(np.array([raw]), np.array([bar.adj_factor]))[0]
        return None if not np.isfinite(val) else float(val)


def _bar_from_rows(daily: dict[str, Any], adj: dict[str, Any] | None) -> Bar | None:
    try:
        factor = float((adj or {}).get("adj_factor"))
    except (TypeError, ValueError):
        factor = float("nan")
    try:
        return Bar(
            open=float(daily["open"]),
            high=float(daily["high"]),
            low=float(daily["low"]),
            close=float(daily["close"]),
            vol=float(daily.get("vol") if daily.get("vol") is not None else daily.get("volume")),
            amount=float(daily["amount"]),
            adj_factor=factor,
        )
    except (TypeError, ValueError, KeyError):
        return None


def build_temporary_scoring_view(
    *,
    session_date: date,
    provider: ForwardEvidenceDataProvider,
    historical: HistoricalBarReader | None,
    calendar_days: list[date],
) -> TemporaryScoringView:
    bars: dict[tuple[str, date], Bar] = {}
    if historical is not None:
        bars.update(historical.load_through(DISCOVERY_CUTOFF))
    for day in calendar_days:
        if day <= DISCOVERY_CUTOFF or day > session_date:
            continue
        daily = provider.load_source("daily", day)
        adj = provider.load_source("adj_factor", day)
        if daily.status != SOURCE_COMPLETE:
            continue
        adj_map: dict[str, dict[str, Any]] = {}
        if adj.status == SOURCE_COMPLETE:
            for row in adj.rows:
                symbol = str(row.get("ts_code") or "")
                parsed = parse_ymd(row.get("trade_date"))
                if symbol and parsed == day:
                    adj_map[symbol] = row
        for row in daily.rows:
            symbol = str(row.get("ts_code") or "")
            parsed = parse_ymd(row.get("trade_date"))
            if not symbol or parsed != day:
                continue
            bar = _bar_from_rows(row, adj_map.get(symbol))
            if bar is not None:
                bars[(symbol, day)] = bar
    return TemporaryScoringView(bars=bars, research_writes=0)

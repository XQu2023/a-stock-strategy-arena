"""Entry gap rules, TradabilityEngine fills, and independent-event trades."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from app.backtest.engine import MatcherConfig
from app.research.arena.trading_market import TradingMarket
from app.research.arena.trading_spec import FEES_PCT, SLIPPAGE_BPS, STAMP_TAX_PCT
from app.research.tradability import (
    MarketBar,
    TradabilityContext,
    TradabilityEngine,
    execution_reason,
)
from app.research.universe import InstrumentRecord

REASON_BUCKET = {
    "buy_limit_up": "limit_up",
    "sell_limit_down": "limit_down",
    "buy_suspended": "suspended",
    "sell_suspended": "suspended",
    "unknown_st_status": "unknown_st",
    "not_listed": "not_listed",
    "ineligible": "ineligible",
    "buy_no_volume": "suspended",
    "buy_no_bar": "other",
    "unknown_limit": "other",
    "buy_invalid_price": "other",
    "t_plus_1": "other",
    "buy_cash": "insufficient_cash",
    "buy_exposure": "insufficient_cash",
    "buy_lot_size": "insufficient_cash",
    "gap": "gap_condition",
}


def matcher_config() -> MatcherConfig:
    return MatcherConfig(
        matching="open_t+1",
        fees_pct=FEES_PCT,
        commission_pct=None,
        stamp_tax_pct=STAMP_TAX_PCT,
        slippage_bps=SLIPPAGE_BPS,
        fill_policy="conservative",
    )


def gap_ok(entry_id: str, selector: str, open_px: float, prev_close: float) -> bool:
    if entry_id == "E2" and selector == "S9":
        return False
    if not np.isfinite(open_px) or not np.isfinite(prev_close) or prev_close <= 0 or open_px <= 0:
        return False
    if entry_id == "E1":
        return True
    if entry_id in {"E3", "E2"}:
        return open_px <= prev_close * 1.03
    if entry_id == "E4":
        return open_px <= prev_close
    if entry_id == "E5":
        return prev_close * 0.97 <= open_px <= prev_close * 1.03
    return False


def _bar(market: TradingMarket, time_id: int, asset_id: int) -> MarketBar:
    raw = market.selection
    previous = None
    if time_id > 0:
        prev = float(raw.close[time_id - 1, asset_id])
        if np.isfinite(prev) and prev > 0:
            previous = prev
    return MarketBar(
        open=float(raw.open[time_id, asset_id]),
        high=float(raw.high[time_id, asset_id]),
        low=float(raw.low[time_id, asset_id]),
        close=float(raw.close[time_id, asset_id]),
        volume=float(raw.volume[time_id, asset_id]),
        previous_close=previous,
        raw_open=float(raw.open[time_id, asset_id]),
        raw_high=float(raw.high[time_id, asset_id]),
        raw_low=float(raw.low[time_id, asset_id]),
        raw_close=float(raw.close[time_id, asset_id]),
    )


def side_allowed(
    market: TradingMarket,
    engine: TradabilityEngine,
    time_id: int,
    asset_id: int,
    fill: float,
    *,
    side: str,
    held_since: date | None,
    instrument: InstrumentRecord | None = None,
) -> tuple[bool, str]:
    up, down, _source = market.limit_pair(time_id, asset_id)
    ctx = TradabilityContext(
        bar=_bar(market, time_id, asset_id),
        asset_type="stock",
        instrument=instrument or market.instrument(time_id, asset_id),
        fill_price=fill,
        held_since=held_since,
        limit_up=up,
        limit_down=down,
        limit_source="stk_limit",
        eligible=bool(market.selection.eligible[time_id, asset_id]),
    )
    decision = engine.can_buy(market.symbols[asset_id], market.dates[time_id], ctx) if side == "buy" else engine.can_sell(
        market.symbols[asset_id], market.dates[time_id], ctx,
    )
    if decision.allowed:
        return True, ""
    return False, execution_reason(decision, side=side)  # type: ignore[arg-type]


def bucket(reason: str) -> str:
    if reason in REASON_BUCKET:
        return REASON_BUCKET[reason]
    if "limit_up" in reason:
        return "limit_up"
    if "suspended" in reason or "no_volume" in reason:
        return "suspended"
    if "unknown_st" in reason:
        return "unknown_st"
    if "not_listed" in reason:
        return "not_listed"
    if reason == "gap":
        return "gap_condition"
    return "other"


@dataclass
class FillScan:
    selected: int
    attempted: int
    filled: int
    rejected: int
    reasons: dict[str, int]
    fill_index: np.ndarray
    fill_price: np.ndarray


def scan_fills(
    market: TradingMarket,
    signal_d: np.ndarray,
    *,
    selector: str,
    entry_id: str,
) -> FillScan:
    engine = TradabilityEngine(market.universe, t_plus_one=True, fill_policy="conservative")
    n_days, _n_sym = signal_d.shape
    fill_index = np.full(signal_d.shape, -1, dtype=np.int32)
    fill_price = np.full(signal_d.shape, np.nan, dtype=np.float64)
    reasons: dict[str, int] = {}
    selected = int(signal_d.sum())
    attempted = 0
    filled = 0

    def _count(name: str) -> None:
        reasons[name] = reasons.get(name, 0) + 1

    open_ = market.selection.open
    close = market.selection.close
    for i in range(n_days - 1):
        hits = np.flatnonzero(signal_d[i])
        if hits.size == 0:
            continue
        for j in hits:
            attempted += 1
            px = float(open_[i + 1, j])
            prev = float(close[i, j])
            if not gap_ok(entry_id, selector, px, prev):
                _count("gap_condition")
                continue
            ok, blocked = side_allowed(market, engine, i + 1, int(j), px, side="buy", held_since=None)
            if not ok:
                _count(bucket(blocked or "other"))
                continue
            fill_index[i, j] = i + 1
            fill_price[i, j] = px
            filled += 1
    return FillScan(
        selected=selected,
        attempted=attempted,
        filled=filled,
        rejected=attempted - filled,
        reasons=reasons,
        fill_index=fill_index,
        fill_price=fill_price,
    )


def independent_trades(
    market: TradingMarket,
    scan: FillScan,
    *,
    hold_days: int,
    cohort_stride: int | None = None,
) -> dict[str, float | int | None]:
    config = matcher_config()
    buy_cost = config.buy_cost_pct()
    sell_cost = config.sell_cost_pct()
    engine = TradabilityEngine(market.universe, t_plus_one=True, fill_policy="conservative")
    open_ = market.selection.open
    n_days = open_.shape[0]
    pnls: list[float] = []
    years: dict[int, list[float]] = {}
    picks = np.argwhere(scan.fill_index >= 0)
    for i, j in picks:
        if cohort_stride is not None and int(i) % cohort_stride != 0:
            continue
        entry_t = int(scan.fill_index[i, j])
        exit_t = entry_t + hold_days
        if exit_t >= n_days:
            continue
        entry_px = float(scan.fill_price[i, j])
        exit_px = float(open_[exit_t, j])
        if not np.isfinite(exit_px) or exit_px <= 0:
            continue
        held = market.dates[entry_t]
        ok, _blocked = side_allowed(
            market, engine, exit_t, int(j), exit_px, side="sell", held_since=held,
        )
        if not ok:
            continue
        entry_val = entry_px * (1 + buy_cost)
        exit_val = exit_px * (1 - sell_cost)
        pnl = exit_val / entry_val - 1.0
        pnls.append(pnl)
        years.setdefault(market.dates[int(i)].year, []).append(pnl)
    arr = np.array(pnls, dtype=np.float64)
    pos_years = sum(1 for vals in years.values() if float(np.mean(vals)) > 0)
    return {
        "n": int(arr.size),
        "mean": None if arr.size == 0 else float(np.mean(arr)),
        "median": None if arr.size == 0 else float(np.median(arr)),
        "win_rate": None if arr.size == 0 else float(np.mean(arr > 0)),
        "positive_years": pos_years,
        "years": len(years),
    }

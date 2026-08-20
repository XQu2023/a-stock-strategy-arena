"""Arena portfolio matcher: 20/30/50% tiers on TradabilityEngine + default costs."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np

from app.backtest.engine import MatcherConfig, TradeRecord
from app.research.arena.data import ArenaMarket
from app.research.arena.signals import StrategySignals
from app.research.arena.spec import ALLOWED_TIERS, INITIAL_CAPITAL, MAX_EXPOSURE
from app.research.tradability import (
    MarketBar,
    TradabilityContext,
    TradabilityEngine,
    execution_reason,
)


def _finite_positive(value: object) -> bool:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(number) and number > 0)


def _bar(market: ArenaMarket, time_id: int, asset_id: int) -> MarketBar:
    previous = None
    if time_id > 0:
        prev = float(market.close[time_id - 1, asset_id])
        if np.isfinite(prev) and prev > 0:
            previous = prev
    return MarketBar(
        open=float(market.open[time_id, asset_id]),
        high=float(market.high[time_id, asset_id]),
        low=float(market.low[time_id, asset_id]),
        close=float(market.close[time_id, asset_id]),
        volume=float(market.volume[time_id, asset_id]),
        previous_close=previous,
        raw_open=float(market.open[time_id, asset_id]),
        raw_high=float(market.high[time_id, asset_id]),
        raw_low=float(market.low[time_id, asset_id]),
        raw_close=float(market.close[time_id, asset_id]),
    )


def _side_allowed(
    market: ArenaMarket,
    config: MatcherConfig,
    time_id: int,
    asset_id: int,
    fill: float,
    *,
    side: str,
    held_since: date | None,
) -> tuple[bool, str]:
    engine = TradabilityEngine(
        market.universe,
        t_plus_one=True,
        fill_policy=config.fill_policy,
    )
    day = market.dates[time_id]
    symbol = market.symbols[asset_id]
    up, down, source = market.limit_lookup(symbol, day)
    ctx = TradabilityContext(
        bar=_bar(market, time_id, asset_id),
        asset_type="stock",
        fill_price=fill,
        held_since=held_since,
        limit_up=up,
        limit_down=down,
        limit_source=source,
        eligible=market.eligible_lookup(symbol, day),
    )
    decision = (
        engine.can_buy(symbol, day, ctx) if side == "buy" else engine.can_sell(symbol, day, ctx)
    )
    if decision.allowed:
        return True, ""
    return False, execution_reason(decision, side=side)  # type: ignore[arg-type]


@dataclass
class ArenaSimResult:
    equity_curve: list[dict]
    trades: list[TradeRecord]
    stats: dict
    execution: dict = field(default_factory=dict)


def simulate_arena(
    market: ArenaMarket,
    signals: StrategySignals,
    *,
    initial_capital: float = INITIAL_CAPITAL,
) -> ArenaSimResult:
    config = MatcherConfig(
        matching="open_t+1",
        initial_capital=initial_capital,
        tradability_universe=market.universe,
        limit_lookup=market.limit_lookup,
        eligible_lookup=market.eligible_lookup,
        fill_policy="conservative",
        stop_loss_pct=signals.stop_loss_pct,
        take_profit_pct=signals.take_profit_pct,
        max_hold_days=signals.max_hold_days,
    )
    buy_cost = config.buy_cost_pct()
    sell_cost = config.sell_cost_pct()
    cash = float(initial_capital)
    positions: dict[int, dict] = {}
    last_close = np.zeros(len(market.symbols), dtype=np.float64)
    trades: list[TradeRecord] = []
    equity_curve: list[dict] = []
    execution: dict[str, int] = {}

    def _count(name: str) -> None:
        execution[name] = execution.get(name, 0) + 1

    def _market_value() -> float:
        total = 0.0
        for asset_id, pos in positions.items():
            px = last_close[asset_id]
            if not _finite_positive(px):
                px = float(pos["entry_price"])
            total += pos["shares"] * px
        return total

    def _try_sell(
        time_id: int,
        asset_id: int,
        reason: str,
        sold_today: set[int],
        override: float | None = None,
    ) -> None:
        nonlocal cash
        pos = positions.get(asset_id)
        if pos is None:
            return
        price = float(override) if override is not None else float(market.open[time_id, asset_id])
        if not _finite_positive(price):
            _count("sell_invalid_price")
            return
        held = date.fromisoformat(str(pos["entry_date"]))
        ok, blocked = _side_allowed(
            market, config, time_id, asset_id, price, side="sell", held_since=held,
        )
        if not ok:
            _count(blocked or "sell_blocked")
            if not pos.get("pending_exit_reason"):
                pos["pending_exit_reason"] = reason
                _count("pending_exit")
            pos["blocked_exit_days"] = int(pos.get("blocked_exit_days") or 0) + 1
            return
        pos = positions.pop(asset_id)
        exit_value = pos["shares"] * price * (1 - sell_cost)
        cash += exit_value
        pnl_amount = exit_value - pos["entry_value"]
        pnl_pct = pnl_amount / pos["entry_value"] if pos["entry_value"] > 0 else 0.0
        sold_today.add(asset_id)
        trades.append(TradeRecord(
            symbol=market.symbols[asset_id],
            entry_date=pos["entry_date"],
            exit_date=market.dates[time_id].isoformat(),
            entry_price=round(float(pos["entry_price"]), 4),
            exit_price=round(price, 4),
            pnl_pct=float(pnl_pct),
            duration=int(pos["hold_days"]),
            exit_reason=reason,
            shares=float(pos["shares"]),
            lots=float(pos["shares"] / 100.0),
            position_pct=float(pos["position_pct"]),
            entry_value=float(pos["entry_value"]),
            exit_value=float(exit_value),
            pnl_amount=float(pnl_amount),
            entry_score=float(pos["entry_score"]),
            entry_signal_id=signals.strategy_id,
            blocked_exit_days=int(pos.get("blocked_exit_days") or 0),
        ))

    start = market.trade_start_index
    last = len(market.dates) - 1
    for time_id in range(start, len(market.dates)):
        date_text = market.dates[time_id].isoformat()
        sold_today: set[int] = set()
        for pos in positions.values():
            pos["hold_days"] += 1

        for asset_id in list(positions):
            pos = positions.get(asset_id)
            if pos is None or pos["entry_date"] == date_text:
                continue
            if not market.present[time_id, asset_id]:
                continue
            open_price = float(market.open[time_id, asset_id])
            low_price = float(market.low[time_id, asset_id])
            high_price = float(market.high[time_id, asset_id])
            entry_price = float(pos["entry_price"])
            if config.stop_loss_pct is not None:
                stop_price = entry_price * (1 - abs(config.stop_loss_pct))
                override = None
                if _finite_positive(open_price) and open_price <= stop_price:
                    override = open_price
                elif _finite_positive(low_price) and low_price <= stop_price:
                    override = stop_price
                if override is not None:
                    _try_sell(time_id, asset_id, "stop_loss", sold_today, override)
                    continue
            if config.take_profit_pct is not None:
                take_profit = entry_price * (1 + abs(float(config.take_profit_pct)))
                if _finite_positive(open_price) and open_price >= take_profit:
                    _try_sell(time_id, asset_id, "take_profit", sold_today, open_price)
                    continue
                if _finite_positive(high_price) and high_price >= take_profit:
                    _try_sell(time_id, asset_id, "take_profit", sold_today, take_profit)
                    continue

        for asset_id in list(positions):
            pos = positions.get(asset_id)
            if pos is None:
                continue
            reason = ""
            if pos.get("pending_exit_reason"):
                reason = str(pos["pending_exit_reason"])
            elif signals.exit[time_id, asset_id]:
                reason = "signal"
            elif config.max_hold_days is not None and pos["hold_days"] >= config.max_hold_days:
                reason = "max_hold"
            elif time_id == last:
                reason = "end"
            if reason:
                _try_sell(time_id, asset_id, reason, sold_today)

        if time_id < last:
            candidates: list[tuple[int, float, float]] = []
            hits = np.flatnonzero(signals.entry[time_id])
            for asset_id in hits:
                asset = int(asset_id)
                if asset in positions or asset in sold_today:
                    continue
                tier = float(signals.tier[time_id, asset])
                if tier not in ALLOWED_TIERS:
                    _count("buy_invalid_tier")
                    continue
                price = float(market.open[time_id, asset])
                if not _finite_positive(price):
                    _count("buy_invalid_price")
                    continue
                ok, blocked = _side_allowed(
                    market, config, time_id, asset, price, side="buy", held_since=None,
                )
                if not ok:
                    _count(blocked or "buy_blocked")
                    continue
                candidates.append((asset, float(signals.strength[time_id, asset]), tier))
            candidates.sort(key=lambda item: (-item[1], market.symbols[item[0]]))
            market_value_before = _market_value()
            equity_before = cash + market_value_before
            for asset_id, strength, tier in candidates:
                market_value = _market_value()
                equity = cash + market_value
                if equity <= 0:
                    _count("buy_equity")
                    break
                exposure = market_value / equity
                if exposure + tier > MAX_EXPOSURE + 1e-12:
                    _count("buy_exposure")
                    continue
                allocation = equity_before * tier
                if allocation > cash + 1e-6:
                    _count("buy_cash")
                    continue
                price = float(market.open[time_id, asset_id])
                shares = np.floor(allocation / (price * (1 + buy_cost)) / 100.0) * 100.0
                entry_value = shares * price * (1 + buy_cost)
                if shares <= 0:
                    _count("buy_lot_size")
                    continue
                if entry_value > cash + 1e-6:
                    _count("buy_cash")
                    continue
                cash -= entry_value
                positions[asset_id] = {
                    "entry_date": date_text,
                    "entry_price": price,
                    "entry_value": entry_value,
                    "shares": shares,
                    "position_pct": entry_value / equity_before if equity_before > 0 else 0.0,
                    "entry_score": strength,
                    "hold_days": 0,
                    "pending_exit_reason": None,
                    "blocked_exit_days": 0,
                }

        for asset_id in range(len(market.symbols)):
            px = float(market.close[time_id, asset_id])
            if _finite_positive(px):
                last_close[asset_id] = px
        equity = cash + _market_value()
        exposure = (_market_value() / equity) if equity > 0 else 0.0
        equity_curve.append({
            "date": date_text,
            "value": float(equity),
            "cash": float(cash),
            "exposure": float(exposure),
        })

    return ArenaSimResult(equity_curve=equity_curve, trades=trades, stats={}, execution=execution)


def simulate_cash(market: ArenaMarket, *, initial_capital: float = INITIAL_CAPITAL) -> ArenaSimResult:
    curve = [
        {"date": day.isoformat(), "value": float(initial_capital), "cash": float(initial_capital), "exposure": 0.0}
        for day in market.dates[market.trade_start_index :]
    ]
    return ArenaSimResult(equity_curve=curve, trades=[], stats={}, execution={})


def simulate_universe_ew(market: ArenaMarket, feat_adj_close: np.ndarray, *, initial_capital: float = INITIAL_CAPITAL) -> ArenaSimResult:
    nav = float(initial_capital)
    curve: list[dict] = []
    start = market.trade_start_index
    for time_id in range(start, len(market.dates)):
        if time_id > start:
            prev = feat_adj_close[time_id - 1]
            cur = feat_adj_close[time_id]
            ok = (
                market.present[time_id]
                & market.present[time_id - 1]
                & market.eligible[time_id]
                & np.isfinite(prev)
                & np.isfinite(cur)
                & (prev > 0)
            )
            rets = cur[ok] / prev[ok] - 1.0
            if rets.size:
                nav *= 1.0 + float(np.mean(rets))
        curve.append({
            "date": market.dates[time_id].isoformat(),
            "value": float(nav),
            "cash": 0.0,
            "exposure": 1.0,
        })
    return ArenaSimResult(equity_curve=curve, trades=[], stats={}, execution={})

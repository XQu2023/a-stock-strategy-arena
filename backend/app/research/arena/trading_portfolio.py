"""Long-only 20/30/50% portfolio on TradabilityEngine. Does not change Gate or selection."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np

from app.backtest.engine import TradeRecord
from app.research.arena.trading_exec import gap_ok, matcher_config, side_allowed
from app.research.arena.trading_market import TradingMarket
from app.research.arena.trading_spec import ALLOWED_TIERS, INITIAL_CAPITAL, LOT_SIZE, MAX_EXPOSURE
from app.research.tradability import TradabilityEngine


def _finite_positive(value: object) -> bool:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(number) and number > 0)


@dataclass
class PortfolioResult:
    equity_curve: list[dict]
    trades: list[TradeRecord]
    execution: dict[str, int] = field(default_factory=dict)
    same_bar_ambiguity: int = 0
    peak_rss_mb: float = 0.0


def simulate_portfolio(
    market: TradingMarket,
    signal_d: np.ndarray,
    *,
    selector: str,
    entry_id: str,
    max_hold_days: int,
    stop_loss_pct: float | None = None,
    take_profit_pct: float | None = None,
    min_hold_days: int = 0,
    trend_ma: np.ndarray | None = None,
    adj_close: np.ndarray | None = None,
    tier: float | np.ndarray = 0.20,
    rank_keys: tuple[np.ndarray, ...],
    initial_capital: float = INITIAL_CAPITAL,
) -> PortfolioResult:
    config = matcher_config()
    buy_cost = config.buy_cost_pct()
    sell_cost = config.sell_cost_pct()
    engine = TradabilityEngine(market.universe, t_plus_one=True, fill_policy="conservative")
    raw = market.selection
    cash = float(initial_capital)
    positions: dict[int, dict] = {}
    last_close = np.zeros(len(market.symbols), dtype=np.float64)
    trades: list[TradeRecord] = []
    equity_curve: list[dict] = []
    execution: dict[str, int] = {}
    same_bar = 0
    n_days = len(market.dates)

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

    def _try_sell(time_id: int, asset_id: int, reason: str, override: float | None = None) -> None:
        nonlocal cash
        pos = positions.get(asset_id)
        if pos is None:
            return
        price = float(override) if override is not None else float(raw.open[time_id, asset_id])
        if not _finite_positive(price):
            _count("sell_invalid_price")
            return
        held = date.fromisoformat(str(pos["entry_date"]))
        ok, blocked = side_allowed(
            market, engine, time_id, asset_id, price, side="sell", held_since=held,
        )
        if not ok:
            _count(blocked or "sell_blocked")
            if not pos.get("pending_exit_reason"):
                pos["pending_exit_reason"] = reason
            pos["blocked_exit_days"] = int(pos.get("blocked_exit_days") or 0) + 1
            return
        pos = positions.pop(asset_id)
        exit_value = pos["shares"] * price * (1 - sell_cost)
        cash += exit_value
        pnl_amount = exit_value - pos["entry_value"]
        pnl_pct = pnl_amount / pos["entry_value"] if pos["entry_value"] > 0 else 0.0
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
            lots=float(pos["shares"] / LOT_SIZE),
            position_pct=float(pos["position_pct"]),
            entry_value=float(pos["entry_value"]),
            exit_value=float(exit_value),
            pnl_amount=float(pnl_amount),
            entry_score=float(pos["entry_score"]),
            entry_signal_id=selector,
            blocked_exit_days=int(pos.get("blocked_exit_days") or 0),
        ))

    for time_id in range(1, n_days):
        date_text = market.dates[time_id].isoformat()
        for pos in positions.values():
            pos["hold_days"] += 1
        sold: set[int] = set()

        for asset_id in list(positions):
            pos = positions.get(asset_id)
            if pos is None or pos["entry_date"] == date_text:
                continue
            open_price = float(raw.open[time_id, asset_id])
            low_price = float(raw.low[time_id, asset_id])
            high_price = float(raw.high[time_id, asset_id])
            entry_price = float(pos["entry_price"])
            stop_hit = False
            take_hit = False
            stop_px = None
            take_px = None
            if stop_loss_pct is not None:
                stop_price = entry_price * (1 - abs(stop_loss_pct))
                if _finite_positive(open_price) and open_price <= stop_price:
                    stop_hit, stop_px = True, open_price
                elif _finite_positive(low_price) and low_price <= stop_price:
                    stop_hit, stop_px = True, stop_price
            if take_profit_pct is not None:
                take_price = entry_price * (1 + abs(take_profit_pct))
                if _finite_positive(open_price) and open_price >= take_price:
                    take_hit, take_px = True, open_price
                elif _finite_positive(high_price) and high_price >= take_price:
                    take_hit, take_px = True, take_price
            if stop_hit and take_hit:
                same_bar += 1
            if stop_hit:
                _try_sell(time_id, asset_id, "stop_loss", stop_px)
                sold.add(asset_id)
                continue
            if take_hit:
                _try_sell(time_id, asset_id, "take_profit", take_px)
                sold.add(asset_id)

        for asset_id in list(positions):
            pos = positions.get(asset_id)
            if pos is None or asset_id in sold:
                continue
            reason = ""
            if pos.get("pending_exit_reason"):
                reason = str(pos["pending_exit_reason"])
            elif pos["hold_days"] >= max_hold_days:
                reason = "max_hold"
            elif time_id == n_days - 1:
                reason = "end"
            elif (
                trend_ma is not None
                and adj_close is not None
                and pos["hold_days"] >= min_hold_days
                and np.isfinite(adj_close[time_id - 1, asset_id])
                and np.isfinite(trend_ma[time_id - 1, asset_id])
                and adj_close[time_id - 1, asset_id] < trend_ma[time_id - 1, asset_id]
            ):
                reason = "trend"
            if reason:
                _try_sell(time_id, asset_id, reason)
                sold.add(asset_id)

        sig_day = time_id - 1
        hits = np.flatnonzero(signal_d[sig_day])
        candidates: list[tuple[tuple, int, float, float]] = []
        for asset in hits:
            j = int(asset)
            if j in positions or j in sold:
                continue
            open_px = float(raw.open[time_id, j])
            prev_close = float(raw.close[sig_day, j])
            if not gap_ok(entry_id, selector, open_px, prev_close):
                _count("gap_condition")
                continue
            if not _finite_positive(open_px):
                _count("buy_invalid_price")
                continue
            tier_j = float(tier[sig_day, j] if isinstance(tier, np.ndarray) else tier)
            if tier_j not in ALLOWED_TIERS:
                _count("buy_invalid_tier")
                continue
            candidates.append((_priority_key(rank_keys, sig_day, j, market.symbols[j]), j, tier_j, open_px))
        candidates.sort(key=lambda item: item[0])
        equity_before = cash + _market_value()
        for _key, asset_id, tier_j, open_px in candidates:
            market_value = _market_value()
            equity = cash + market_value
            if equity <= 0:
                _count("buy_equity")
                break
            if market_value / equity + tier_j > MAX_EXPOSURE + 1e-12:
                _count("buy_exposure")
                continue
            allocation = equity_before * tier_j
            if allocation > cash + 1e-6:
                _count("buy_cash")
                continue
            ok, blocked = side_allowed(
                market, engine, time_id, asset_id, open_px, side="buy", held_since=None,
            )
            if not ok:
                _count(blocked or "buy_blocked")
                continue
            price = open_px
            shares = np.floor(allocation / (price * (1 + buy_cost)) / LOT_SIZE) * LOT_SIZE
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
                "entry_score": float(rank_keys[0][sig_day, asset_id]) if np.isfinite(rank_keys[0][sig_day, asset_id]) else 0.0,
                "hold_days": 0,
                "pending_exit_reason": None,
                "blocked_exit_days": 0,
            }

        for asset_id in range(len(market.symbols)):
            px = float(raw.close[time_id, asset_id])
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

    return PortfolioResult(
        equity_curve=equity_curve,
        trades=trades,
        execution=execution,
        same_bar_ambiguity=same_bar,
    )


def _priority_key(rank_keys: tuple[np.ndarray, ...], i: int, j: int, symbol: str) -> tuple:
    parts: list[float | str] = []
    for arr in rank_keys:
        value = float(arr[i, j])
        parts.append(value if np.isfinite(value) else 0.0)
    parts.append(symbol)
    return tuple(parts)


def simulate_cash(market: TradingMarket, *, initial_capital: float = INITIAL_CAPITAL) -> PortfolioResult:
    curve = [
        {"date": day.isoformat(), "value": float(initial_capital), "cash": float(initial_capital), "exposure": 0.0}
        for day in market.dates[1:]
    ]
    return PortfolioResult(equity_curve=curve, trades=[], execution={})


def simulate_universe_ew(
    market: TradingMarket,
    adj_close: np.ndarray,
    *,
    initial_capital: float = INITIAL_CAPITAL,
) -> PortfolioResult:
    nav = float(initial_capital)
    curve: list[dict] = []
    eligible = market.selection.eligible
    for time_id in range(1, len(market.dates)):
        prev = adj_close[time_id - 1]
        cur = adj_close[time_id]
        ok = eligible[time_id] & eligible[time_id - 1] & np.isfinite(prev) & np.isfinite(cur) & (prev > 0)
        rets = cur[ok] / prev[ok] - 1.0
        if rets.size:
            nav *= 1.0 + float(np.mean(rets))
        curve.append({
            "date": market.dates[time_id].isoformat(),
            "value": float(nav),
            "cash": 0.0,
            "exposure": 1.0,
        })
    return PortfolioResult(equity_curve=curve, trades=[], execution={})

"""Trading Arena V2 portfolio: 5/10% size, throttle, buckets, hash order.

Does not change S9/S1 selection, Gate, or TradabilityEngine.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np

from app.backtest.engine import TradeRecord
from app.research.arena.portfolio_accounting import PositionView, decompose_account
from app.research.arena.position_lifecycle import (
    ACTIVE_TRADABLE,
    classify_lifecycle,
    evidence_from_bar,
    is_exchange_priceable,
    is_unpriced_residual,
    settle_state,
    should_retry_exchange_sell,
    transition_record,
)
from app.research.arena.selection_features import symbol_day_hash
from app.research.arena.trading_exec import gap_ok, matcher_config, side_allowed
from app.research.arena.trading_market import TradingMarket
from app.research.arena.trading_spec_v2 import (
    ALLOWED_TIERS,
    HASH_SEED,
    INITIAL_CAPITAL,
    LOT_SIZE,
    MAX_EXPOSURE,
)
from app.research.tradability import TradabilityEngine


def _finite_positive(value: object) -> bool:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(number) and number > 0)


def split_s1_buckets(
    circ_mv_row: np.ndarray,
    asset_ids: np.ndarray | list[int],
    symbols: tuple[str, ...],
) -> list[list[int]]:
    items = sorted(
        (int(j) for j in asset_ids),
        key=lambda j: (
            float(circ_mv_row[j]) if np.isfinite(circ_mv_row[j]) else np.inf,
            symbols[j],
        ),
    )
    buckets: list[list[int]] = [[] for _ in range(5)]
    n = len(items)
    if n == 0:
        return buckets
    base, rem = divmod(n, 5)
    idx = 0
    for bucket_i in range(5):
        take = base + (1 if bucket_i < rem else 0)
        buckets[bucket_i] = items[idx: idx + take]
        idx += take
    return buckets


def bucket_index_map(buckets: list[list[int]]) -> dict[int, int]:
    out: dict[int, int] = {}
    for idx, names in enumerate(buckets):
        for asset_id in names:
            out[asset_id] = idx
    return out


def iter_round_robin(buckets: list[list[int]], held: set[int]) -> list[int]:
    queues = [deque(names) for names in buckets]
    ordered: list[int] = []
    pointer = 0
    idle = 0
    while idle < 5:
        bucket_i = pointer % 5
        pointer += 1
        queue = queues[bucket_i]
        picked: int | None = None
        while queue:
            asset_id = queue.popleft()
            if asset_id in held:
                continue
            picked = asset_id
            break
        if picked is None:
            idle += 1
            continue
        idle = 0
        ordered.append(picked)
    return ordered


def hash_order(day_iso: str, asset_ids: list[int], symbols: tuple[str, ...], seed: int = HASH_SEED) -> list[int]:
    return sorted(
        asset_ids,
        key=lambda j: (symbol_day_hash(seed, day_iso, symbols[j]), symbols[j]),
    )


def _priority_key(rank_keys: tuple[np.ndarray, ...], i: int, j: int, symbol: str) -> tuple:
    parts: list[float | str] = []
    for arr in rank_keys:
        value = float(arr[i, j])
        parts.append(value if np.isfinite(value) else 0.0)
    parts.append(symbol)
    return tuple(parts)


def classify_buy_block(reason: str) -> str:
    if reason == "buy_limit_up":
        return "LIMIT_UP"
    if reason in {"ineligible", "not_listed"}:
        return "INELIGIBLE"
    return reason


@dataclass
class V2PortfolioResult:
    equity_curve: list[dict]
    trades: list[TradeRecord]
    execution: dict[str, int] = field(default_factory=dict)
    capacity: dict[str, int] = field(default_factory=dict)
    same_bar_ambiguity: int = 0
    fill_buckets: list[int] = field(default_factory=list)
    reentry_after_exit: int = 0
    exited_symbols: set[str] = field(default_factory=set)
    lifecycle_events: list[dict] = field(default_factory=list)


def simulate_portfolio_v2(
    market: TradingMarket,
    signal_d: np.ndarray,
    *,
    selector: str,
    structure_id: str,
    priority: str,
    entry_id: str = "E1",
    max_hold_days: int,
    stop_loss_pct: float | None = None,
    take_profit_pct: float | None = None,
    tier: float = 0.05,
    max_positions: int = 20,
    throttle_new_per_signal_date: int | None = None,
    rank_keys: tuple[np.ndarray, ...] = (),
    circ_mv: np.ndarray | None = None,
    hash_seed: int = HASH_SEED,
    initial_capital: float = INITIAL_CAPITAL,
    audit_hook: Callable[[dict[str, Any]], None] | None = None,
    gate_reject: np.ndarray | None = None,
    entry_outcome: np.ndarray | None = None,
) -> V2PortfolioResult:
    if tier not in ALLOWED_TIERS:
        raise ValueError(f"V2 forbids tier {tier}")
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
    capacity = {
        "signals": 0,
        "entry_attempts": 0,
        "fills": 0,
        "INSUFFICIENT_CASH": 0,
        "EXPOSURE_LIMIT": 0,
        "LOT_TOO_SMALL": 0,
        "NO_CASH": 0,
        "MAX_POSITIONS": 0,
        "THROTTLE": 0,
        "ALREADY_HELD": 0,
        "LIMIT_UP": 0,
        "INELIGIBLE": 0,
        "RISK_GATE": 0,
        "gate_rejected": 0,
        "GAP": 0,
        "cash_rejected": 0,
        "capacity_rejected": 0,
        "tradability_rejected": 0,
        "negative_cash_events": 0,
    }
    same_bar = 0
    fill_buckets: list[int] = []
    reentry_after_exit = 0
    ever_exited: set[str] = set()
    lifecycle_events: list[dict] = []
    n_days = len(market.dates)
    flow = {
        "signals": 0, "attempts": 0, "fills": 0,
        "ALREADY_HELD": 0, "EXPOSURE_LIMIT": 0, "INSUFFICIENT_CASH": 0,
        "LOT_TOO_SMALL": 0, "LIMIT_UP": 0, "INELIGIBLE": 0, "GAP": 0,
        "OTHER": 0, "RISK_GATE": 0, "THROTTLE": 0, "SAME_DAY_SOLD": 0,
        "sells": 0, "sell_blocked": 0,
        "exp_only": 0, "cash_only": 0, "both": 0, "lot_only": 0,
    }

    def _reset_flow() -> None:
        for key in flow:
            flow[key] = 0

    def _capacity_bucket(cash_now: float, equity_now: float, mv: float, open_px: float) -> str:
        if not _finite_positive(equity_now) or not _finite_positive(open_px):
            return "OTHER"
        exp_fail = mv / equity_now + tier > MAX_EXPOSURE + 1e-12
        alloc = equity_now * tier
        cash_fail = alloc > cash_now + 1e-6
        shares = float(np.floor(alloc / (open_px * (1 + buy_cost)) / LOT_SIZE) * LOT_SIZE)
        lot_fail = shares <= 0
        if exp_fail and cash_fail:
            return "both"
        if exp_fail:
            return "exp_only"
        if cash_fail:
            return "cash_only"
        if lot_fail:
            return "lot_only"
        return "OTHER"

    def _count(name: str) -> None:
        execution[name] = execution.get(name, 0) + 1

    def _cap(name: str, n: int = 1) -> None:
        capacity[name] = int(capacity.get(name, 0)) + n
        if name in flow:
            flow[name] += n
        if name in {"INSUFFICIENT_CASH", "NO_CASH", "LOT_TOO_SMALL"}:
            capacity["cash_rejected"] += n
            if name == "INSUFFICIENT_CASH":
                capacity["NO_CASH"] += n
        elif name in {"EXPOSURE_LIMIT", "THROTTLE", "ALREADY_HELD"}:
            capacity["capacity_rejected"] += n
        elif name in {"LIMIT_UP", "INELIGIBLE", "GAP"}:
            capacity["tradability_rejected"] += n
        elif name == "RISK_GATE":
            capacity["gate_rejected"] = int(capacity.get("gate_rejected") or 0) + n

    def _mark_px(asset_id: int, pos: dict) -> float:
        frozen = pos.get("last_exchange_close")
        if (
            frozen is not None
            and _finite_positive(frozen)
            and not is_exchange_priceable(str(pos.get("lifecycle") or ACTIVE_TRADABLE))
        ):
            return float(frozen)
        px = last_close[asset_id]
        if not _finite_positive(px):
            px = float(pos["entry_price"])
        return float(px)

    def _position_view(asset_id: int, pos: dict) -> PositionView:
        return PositionView(
            shares=float(pos["shares"]),
            last_mark=_mark_px(asset_id, pos),
            cost_basis=float(pos["entry_value"]),
            state=str(pos.get("lifecycle") or ACTIVE_TRADABLE),
            last_exchange_close=pos.get("last_exchange_close"),
        )

    def _market_value() -> float:
        """All last marks, including unpriced residuals. Reference identity only."""
        return sum(pos["shares"] * _mark_px(asset_id, pos) for asset_id, pos in positions.items())

    def _tradable_market_value() -> float:
        total = 0.0
        for asset_id, pos in positions.items():
            if is_exchange_priceable(str(pos.get("lifecycle") or ACTIVE_TRADABLE)):
                total += pos["shares"] * _mark_px(asset_id, pos)
        return total

    def _stored_delist(time_id: int, asset_id: int):
        mem = market.universe.membership(market.symbols[asset_id], market.dates[time_id])
        if mem.record is not None:
            return mem.record.delist_date
        rec = market.instrument(time_id, asset_id)
        return None if rec is None else rec.delist_date

    def _refresh_lifecycle(time_id: int) -> None:
        day = market.dates[time_id]
        for asset_id, pos in positions.items():
            evidence = evidence_from_bar(
                as_of=day,
                stored_delist_date=_stored_delist(time_id, asset_id),
                open_px=float(raw.open[time_id, asset_id]),
                high=float(raw.high[time_id, asset_id]),
                close_px=float(raw.close[time_id, asset_id]),
                listed=bool(raw.listed[time_id, asset_id]),
            )
            classified = classify_lifecycle(evidence)
            new_state, reason = settle_state(pos.get("lifecycle"), classified)
            pos["lifecycle"] = new_state
            if reason:
                mark = _mark_px(asset_id, pos)
                pos["last_exchange_close"] = mark
                last_day = pos.get("last_exchange_date")
                parsed_last = date.fromisoformat(str(last_day)) if last_day else None
                lifecycle_events.append(transition_record(
                    symbol=market.symbols[asset_id],
                    as_of=day,
                    shares=float(pos["shares"]),
                    cost_basis=float(pos["entry_value"]),
                    last_exchange_date=parsed_last,
                    last_exchange_close=mark,
                    reason=reason,
                    entry_date=str(pos.get("entry_date") or ""),
                ))
                _count(reason)

    def _mark_entry(sig_i: int, asset_id: int, code: int) -> None:
        if entry_outcome is not None:
            entry_outcome[sig_i, asset_id] = code

    def _try_sell(time_id: int, asset_id: int, reason: str, override: float | None = None) -> None:
        nonlocal cash
        pos = positions.get(asset_id)
        if pos is None:
            return
        if not should_retry_exchange_sell(str(pos.get("lifecycle") or ACTIVE_TRADABLE)):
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
            flow["sell_blocked"] += 1
            if audit_hook is not None:
                mark = last_close[asset_id]
                if not _finite_positive(mark):
                    mark = float(pos["entry_price"])
                audit_hook({
                    "event": "sell_blocked",
                    "date": market.dates[time_id].isoformat(),
                    "symbol": market.symbols[asset_id],
                    "reason": blocked or "sell_blocked",
                    "intended_reason": reason,
                    "cash": float(cash),
                    "shares": float(pos["shares"]),
                    "entry_date": pos["entry_date"],
                    "entry_price": float(pos["entry_price"]),
                    "entry_value": float(pos["entry_value"]),
                    "mark": float(mark),
                    "blocked_exit_days": int(pos["blocked_exit_days"]),
                })
            return
        pos = positions.pop(asset_id)
        exit_value = pos["shares"] * price * (1 - sell_cost)
        cash += exit_value
        flow["sells"] += 1
        pnl_amount = exit_value - pos["entry_value"]
        pnl_pct = pnl_amount / pos["entry_value"] if pos["entry_value"] > 0 else 0.0
        symbol = market.symbols[asset_id]
        ever_exited.add(symbol)
        trades.append(TradeRecord(
            symbol=symbol,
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
            entry_signal_id=structure_id,
            blocked_exit_days=int(pos.get("blocked_exit_days") or 0),
        ))

    for time_id in range(1, n_days):
        _reset_flow()
        date_text = market.dates[time_id].isoformat()
        for pos in positions.values():
            pos["hold_days"] += 1
        _refresh_lifecycle(time_id)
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
            if reason:
                _try_sell(time_id, asset_id, reason)
                sold.add(asset_id)

        sig_day = time_id - 1
        hits = [int(j) for j in np.flatnonzero(signal_d[sig_day])]
        capacity["signals"] += len(hits)
        flow["signals"] = len(hits)
        held_now = set(positions)
        free: list[int] = []
        for asset_id in hits:
            if gate_reject is not None and bool(gate_reject[sig_day, asset_id]):
                _cap("RISK_GATE")
                _mark_entry(sig_day, asset_id, 2)
                continue
            if asset_id in held_now:
                _cap("ALREADY_HELD")
                _mark_entry(sig_day, asset_id, 3)
                continue
            if asset_id in sold:
                _count("same_day_sold")
                flow["SAME_DAY_SOLD"] += 1
                _mark_entry(sig_day, asset_id, 12)
                continue
            free.append(asset_id)

        day_iso = market.dates[sig_day].isoformat()
        buckets: list[list[int]] = []
        bucket_of: dict[int, int] = {}
        if circ_mv is not None and hits:
            buckets = split_s1_buckets(circ_mv[sig_day], hits, market.symbols)
            bucket_of = bucket_index_map(buckets)

        if priority == "decile_balanced_round_robin":
            if not buckets:
                buckets = split_s1_buckets(
                    circ_mv[sig_day] if circ_mv is not None else np.zeros(len(market.symbols)),
                    hits,
                    market.symbols,
                )
            ordered = iter_round_robin(buckets, held_now | sold)
        elif priority == "deterministic_hash":
            ordered = hash_order(day_iso, free, market.symbols, seed=hash_seed)
        elif priority == "smallest_first":
            mv = circ_mv[sig_day] if circ_mv is not None else rank_keys[0][sig_day]
            ordered = sorted(
                free,
                key=lambda j: (
                    float(mv[j]) if np.isfinite(mv[j]) else np.inf,
                    market.symbols[j],
                ),
            )
        else:
            ordered = sorted(
                free,
                key=lambda j: _priority_key(rank_keys, sig_day, j, market.symbols[j]),
            )

        equity_before = cash + _tradable_market_value()
        fills_today = 0
        # No ticker-count cap. Real cash, 5%/10% NAV sizing, lot, and 100% exposure bind.
        for asset_id in ordered:
            if throttle_new_per_signal_date is not None and fills_today >= throttle_new_per_signal_date:
                _cap("THROTTLE")
                _mark_entry(sig_day, asset_id, 10)
                continue
            open_px = float(raw.open[time_id, asset_id])
            prev_close = float(raw.close[sig_day, asset_id])
            capacity["entry_attempts"] += 1
            flow["attempts"] += 1
            if not gap_ok(entry_id, selector, open_px, prev_close):
                _count("gap_condition")
                _cap("GAP")
                _mark_entry(sig_day, asset_id, 8)
                continue
            if not _finite_positive(open_px):
                _count("buy_invalid_price")
                _cap("INELIGIBLE")
                _mark_entry(sig_day, asset_id, 9)
                continue
            market_value = _tradable_market_value()
            equity = cash + market_value
            if equity <= 0:
                _count("buy_equity")
                _cap("INSUFFICIENT_CASH")
                _mark_entry(sig_day, asset_id, 5)
                break
            if market_value / equity + tier > MAX_EXPOSURE + 1e-12:
                _count("buy_exposure")
                _cap("EXPOSURE_LIMIT")
                flow[_capacity_bucket(cash, equity, market_value, open_px)] += 1
                _mark_entry(sig_day, asset_id, 6)
                if audit_hook is not None:
                    audit_hook({
                        "event": "exposure_limit",
                        "date": date_text,
                        "symbol": market.symbols[asset_id],
                        "cash": float(cash),
                        "nav": float(equity),
                        "market_value": float(market_value),
                        "n_positions": len(positions),
                        "tier": float(tier),
                        "open_px": open_px,
                        "buy_cost": float(buy_cost),
                        "intended_cny": float(equity_before * tier),
                    })
                continue
            allocation = equity_before * tier
            if allocation > cash + 1e-6:
                _count("buy_cash")
                _cap("INSUFFICIENT_CASH")
                flow[_capacity_bucket(cash, equity, market_value, open_px)] += 1
                _mark_entry(sig_day, asset_id, 5)
                continue
            ok, blocked = side_allowed(
                market, engine, time_id, asset_id, open_px, side="buy", held_since=None,
            )
            if not ok:
                _count(blocked or "buy_blocked")
                bucket = classify_buy_block(blocked or "buy_blocked")
                if bucket == "LIMIT_UP":
                    _cap(bucket)
                    _mark_entry(sig_day, asset_id, 4)
                elif bucket == "INELIGIBLE":
                    _cap(bucket)
                    _mark_entry(sig_day, asset_id, 9)
                else:
                    capacity["tradability_rejected"] += 1
                    capacity[bucket] = int(capacity.get(bucket, 0)) + 1
                    flow["OTHER"] += 1
                    _mark_entry(sig_day, asset_id, 11)
                continue
            shares = np.floor(allocation / (open_px * (1 + buy_cost)) / LOT_SIZE) * LOT_SIZE
            entry_value = shares * open_px * (1 + buy_cost)
            if shares <= 0:
                _count("buy_lot_size")
                _cap("LOT_TOO_SMALL")
                flow[_capacity_bucket(cash, equity, market_value, open_px)] += 1
                _mark_entry(sig_day, asset_id, 7)
                continue
            if entry_value > cash + 1e-6:
                _count("buy_cash")
                _cap("INSUFFICIENT_CASH")
                flow[_capacity_bucket(cash, equity, market_value, open_px)] += 1
                _mark_entry(sig_day, asset_id, 5)
                continue
            cash -= entry_value
            if cash < -1e-9:
                capacity["negative_cash_events"] += 1
            symbol = market.symbols[asset_id]
            if symbol in ever_exited:
                reentry_after_exit += 1
            if audit_hook is not None:
                residual_mark = 0.0
                n_unpriced = 0
                for held_pos in positions.values():
                    if not is_unpriced_residual(str(held_pos.get("lifecycle") or "")):
                        continue
                    n_unpriced += 1
                    mark = float(held_pos.get("last_exchange_close") or 0.0)
                    residual_mark += float(held_pos["shares"]) * mark if mark == mark and mark > 0 else 0.0
                audit_hook({
                    "event": "fill",
                    "date": date_text,
                    "symbol": symbol,
                    "allocation": float(allocation),
                    "sizing_equity": float(equity_before),
                    "tradable_nav_before": float(equity_before),
                    "reference_nav_before": float(equity_before + residual_mark),
                    "unpriced_residual_last_mark": float(residual_mark),
                    "n_unpriced": int(n_unpriced),
                    "cash_before": float(cash + entry_value),
                    "cash_after": float(cash),
                    "entry_value": float(entry_value),
                    "shares": float(shares),
                    "tier": float(tier),
                    "open_px": open_px,
                })
            positions[asset_id] = {
                "entry_date": date_text,
                "entry_price": open_px,
                "entry_value": entry_value,
                "shares": shares,
                "position_pct": entry_value / equity_before if equity_before > 0 else 0.0,
                "entry_score": float(bucket_of.get(asset_id, -1)),
                "hold_days": 0,
                "pending_exit_reason": None,
                "blocked_exit_days": 0,
                "lifecycle": ACTIVE_TRADABLE,
                "last_exchange_close": open_px,
                "last_exchange_date": date_text,
            }
            fill_buckets.append(int(bucket_of.get(asset_id, -1)))
            fills_today += 1
            flow["fills"] += 1
            capacity["fills"] += 1
            _mark_entry(sig_day, asset_id, 1)

        for asset_id in range(len(market.symbols)):
            px = float(raw.close[time_id, asset_id])
            if _finite_positive(px):
                last_close[asset_id] = px
                pos = positions.get(asset_id)
                if pos is not None and is_exchange_priceable(str(pos.get("lifecycle") or ACTIVE_TRADABLE)):
                    pos["last_exchange_close"] = px
                    pos["last_exchange_date"] = date_text
        snap = decompose_account(cash, [_position_view(i, p) for i, p in positions.items()])
        blocked_open = 0
        blocked_mv = 0.0
        for asset_id, pos in positions.items():
            if not pos.get("pending_exit_reason"):
                continue
            if not is_exchange_priceable(str(pos.get("lifecycle") or ACTIVE_TRADABLE)):
                continue
            blocked_open += 1
            blocked_mv += pos["shares"] * _mark_px(asset_id, pos)
        equity_curve.append({
            "date": date_text,
            "value": float(snap.reference_nav),
            "cash": float(cash),
            "exposure": float(snap.tradable_exposure),
            "n_positions": len(positions),
            "n_blocked": int(blocked_open),
            "blocked_mv": float(blocked_mv),
            "tradable_nav": float(snap.tradable_nav),
            "reference_nav": float(snap.reference_nav),
            "tradable_mark_value": float(snap.tradable_mark_value),
            "temporary_untradable_mark_value": float(snap.temporary_untradable_mark_value),
            "delisting_process_mark_value": float(snap.delisting_process_mark_value),
            "unpriced_residual_last_mark": float(snap.unpriced_residual_last_mark),
            "unknown_lifecycle_last_mark": float(snap.unknown_lifecycle_last_mark),
            "tradable_exposure": float(snap.tradable_exposure),
            "n_unpriced": int(snap.unpriced_asset_count),
            "n_tradable": int(snap.tradable_position_count),
            "recovery_value_unknown_count": int(snap.recovery_value_unknown_count),
            "sizing_equity": float(snap.sizing_equity),
        })
        if audit_hook is not None:
            held = []
            for asset_id, pos in positions.items():
                mark = _mark_px(asset_id, pos)
                held.append({
                    "symbol": market.symbols[asset_id],
                    "shares": float(pos["shares"]),
                    "entry_date": pos["entry_date"],
                    "entry_price": float(pos["entry_price"]),
                    "entry_value": float(pos["entry_value"]),
                    "mark": float(mark),
                    "market_value": float(pos["shares"] * mark),
                    "blocked": bool(pos.get("pending_exit_reason")),
                    "blocked_reason": pos.get("pending_exit_reason"),
                    "blocked_exit_days": int(pos.get("blocked_exit_days") or 0),
                    "hold_days": int(pos.get("hold_days") or 0),
                    "lifecycle": pos.get("lifecycle"),
                })
            audit_hook({
                "event": "eod",
                "date": date_text,
                "cash": float(cash),
                "nav": float(snap.reference_nav),
                "market_value": float(_market_value()),
                "n_positions": len(positions),
                "n_blocked": int(blocked_open),
                "max_positions": max_positions,
                "positions": held,
                "flow": dict(flow),
                "tradable_nav": float(snap.tradable_nav),
                "reference_nav": float(snap.reference_nav),
                "tradable_mark_value": float(snap.tradable_mark_value),
                "temporary_untradable_mark_value": float(snap.temporary_untradable_mark_value),
                "delisting_process_mark_value": float(snap.delisting_process_mark_value),
                "unpriced_residual_last_mark": float(snap.unpriced_residual_last_mark),
                "unknown_lifecycle_last_mark": float(snap.unknown_lifecycle_last_mark),
                "tradable_exposure": float(snap.tradable_exposure),
                "n_unpriced": int(snap.unpriced_asset_count),
                "n_tradable": int(snap.tradable_position_count),
                "recovery_value_unknown_count": int(snap.recovery_value_unknown_count),
                "sizing_equity": float(snap.sizing_equity),
            })

    return V2PortfolioResult(
        equity_curve=equity_curve,
        trades=trades,
        execution=execution,
        capacity=capacity,
        same_bar_ambiguity=same_bar,
        fill_buckets=fill_buckets,
        reentry_after_exit=reentry_after_exit,
        exited_symbols=ever_exited,
        lifecycle_events=lifecycle_events,
    )


def s9_cluster_diagnostics(signal: np.ndarray) -> dict[str, Any]:
    counts = signal.sum(axis=1).astype(np.int32)
    n_days = counts.size
    prev3 = np.zeros(n_days, dtype=np.int32)
    prev5 = np.zeros(n_days, dtype=np.int32)
    for i in range(n_days):
        prev3[i] = int(counts[max(0, i - 3): i].sum())
        prev5[i] = int(counts[max(0, i - 5): i].sum())
    positive = counts[counts > 0]
    return {
        "signal_days": int((counts > 0).sum()),
        "max_names_on_one_day": int(counts.max()) if counts.size else 0,
        "mean_names_on_signal_day": None if positive.size == 0 else float(positive.mean()),
        "median_names_on_signal_day": None if positive.size == 0 else float(np.median(positive)),
        "p90_names_on_signal_day": None if positive.size == 0 else float(np.percentile(positive, 90)),
        "counts": counts,
        "prev3": prev3,
        "prev5": prev5,
        "distribution": {
            "p50": None if positive.size == 0 else float(np.percentile(positive, 50)),
            "p90": None if positive.size == 0 else float(np.percentile(positive, 90)),
            "p99": None if positive.size == 0 else float(np.percentile(positive, 99)),
            "max": None if positive.size == 0 else int(positive.max()),
        },
    }

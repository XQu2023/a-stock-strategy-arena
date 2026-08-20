"""Arena diagnostics. Not used to change V1 specifications."""
from __future__ import annotations

from collections import defaultdict
from datetime import date

import numpy as np

from app.backtest.engine import TradeRecord
from app.research.arena.portfolio import ArenaSimResult
from app.research.arena.spec import DRAWDOWN_HARD_LIMIT, INITIAL_CAPITAL


def _values(curve: list[dict]) -> np.ndarray:
    return np.array([float(row["value"]) for row in curve], dtype=np.float64)


def _drawdown_stats(values: np.ndarray) -> dict:
    if values.size == 0:
        return {
            "max_drawdown": 0.0,
            "longest_drawdown_days": 0,
            "recovery_days": None,
        }
    peaks = np.maximum.accumulate(values)
    dd = values / peaks - 1.0
    max_dd = float(dd.min()) if dd.size else 0.0
    below = dd < 0
    longest = cur = 0
    for flag in below:
        cur = cur + 1 if flag else 0
        longest = max(longest, cur)
    trough = int(dd.argmin()) if dd.size else 0
    recovery = None
    peak_at_trough = peaks[trough]
    for i in range(trough, values.size):
        if values[i] >= peak_at_trough:
            recovery = i - trough
            break
    return {
        "max_drawdown": max_dd,
        "longest_drawdown_days": int(longest),
        "recovery_days": recovery,
    }


def calendar_cagr(final_nav: float, initial: float, start: date, end: date) -> float:
    years = max((end - start).days / 365.25, 1e-9)
    if initial <= 0 or final_nav <= 0:
        return float("-inf")
    return (final_nav / initial) ** (1.0 / years) - 1.0


def summarize_result(
    result: ArenaSimResult,
    *,
    initial_capital: float = INITIAL_CAPITAL,
    window_start: date,
    window_end: date,
) -> dict:
    values = _values(result.equity_curve)
    exposures = np.array([float(row.get("exposure") or 0.0) for row in result.equity_curve], dtype=np.float64)
    final_nav = float(values[-1]) if values.size else float(initial_capital)
    total_return = final_nav / initial_capital - 1.0 if initial_capital else 0.0
    daily = values[1:] / values[:-1] - 1.0 if values.size > 1 else np.array([])
    annual_return = (1 + total_return) ** (252 / max(len(values), 1)) - 1 if total_return > -1 else total_return
    dd = _drawdown_stats(values)
    sharpe = float(np.mean(daily) / np.std(daily) * np.sqrt(252)) if daily.size and np.std(daily) > 0 else 0.0
    downside = daily[daily < 0]
    sortino = (
        float(np.mean(daily) / np.std(downside) * np.sqrt(252))
        if downside.size and np.std(downside) > 0 else None
    )
    trades = result.trades
    pnls = np.array([t.pnl_pct for t in trades], dtype=np.float64) if trades else np.array([])
    amounts = np.array([t.pnl_amount for t in trades], dtype=np.float64) if trades else np.array([])
    holds = np.array([t.duration for t in trades], dtype=np.float64) if trades else np.array([])
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    win_amt = amounts[amounts > 0].sum() if amounts.size else 0.0
    loss_amt = abs(amounts[amounts < 0].sum()) if amounts.size else 0.0
    avg_win = float(np.mean(wins)) if wins.size else 0.0
    avg_loss = abs(float(np.mean(losses))) if losses.size else 0.0
    payoff = (avg_win / avg_loss) if avg_loss > 0 else None
    profit_factor = (win_amt / loss_amt) if loss_amt > 0 else None
    cagr = calendar_cagr(final_nav, initial_capital, window_start, window_end)
    max_dd = float(dd["max_drawdown"])
    calmar = (cagr / abs(max_dd)) if abs(max_dd) > 0.001 else 0.0
    status = "QUALIFIED" if abs(max_dd) <= DRAWDOWN_HARD_LIMIT + 1e-12 else "DISQUALIFIED"
    yearly = _yearly(result.equity_curve, trades)
    conc = _concentration(trades, amounts, yearly, total_return)
    return {
        "final_nav": round(final_nav, 2),
        "total_return": round(float(total_return), 4),
        "cagr": round(float(cagr), 4),
        "annual_return": round(float(annual_return), 4),
        "max_drawdown": round(max_dd, 4),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2) if sortino is not None else None,
        "calmar": round(float(calmar), 2),
        "win_rate": round(float(wins.size / pnls.size), 4) if pnls.size else 0.0,
        "avg_win": round(avg_win, 4),
        "avg_loss": round(avg_loss, 4),
        "payoff_ratio": round(payoff, 2) if payoff is not None else None,
        "profit_factor": round(profit_factor, 2) if profit_factor is not None else None,
        "trades": len(trades),
        "avg_holding_days": round(float(np.mean(holds)), 2) if holds.size else 0.0,
        "median_holding_days": round(float(np.median(holds)), 2) if holds.size else 0.0,
        "avg_exposure": round(float(np.mean(exposures)), 4) if exposures.size else 0.0,
        "cash_ratio": round(float(1.0 - np.mean(exposures)), 4) if exposures.size else 1.0,
        "longest_drawdown_days": dd["longest_drawdown_days"],
        "recovery_days": dd["recovery_days"],
        "status": status,
        "yearly": yearly,
        "concentration": conc,
        "execution": result.execution,
    }


def _yearly(curve: list[dict], trades: list[TradeRecord]) -> dict[str, dict]:
    by_year: dict[str, list[dict]] = defaultdict(list)
    for row in curve:
        by_year[str(row["date"])[:4]].append(row)
    trades_by_year: dict[str, list[TradeRecord]] = defaultdict(list)
    for trade in trades:
        trades_by_year[str(trade.exit_date)[:4]].append(trade)
    years = [str(year) for year in range(2017, 2027)]
    out: dict[str, dict] = {}
    first_nav = float(curve[0]["value"]) if curve else INITIAL_CAPITAL
    last_nav = float(curve[-1]["value"]) if curve else INITIAL_CAPITAL
    total_pnl = last_nav - first_nav
    for year in years:
        rows = by_year.get(year) or []
        if not rows:
            continue
        start_v = float(rows[0]["value"])
        end_v = float(rows[-1]["value"])
        vals = np.array([float(r["value"]) for r in rows], dtype=np.float64)
        dd = _drawdown_stats(vals)["max_drawdown"]
        year_trades = trades_by_year.get(year) or []
        pnls = np.array([t.pnl_pct for t in year_trades], dtype=np.float64) if year_trades else np.array([])
        wins = pnls[pnls > 0]
        year_pnl = end_v - start_v
        out[year] = {
            "return": round(end_v / start_v - 1.0, 4) if start_v else 0.0,
            "max_drawdown": round(float(dd), 4),
            "trades": len(year_trades),
            "win_rate": round(float(wins.size / pnls.size), 4) if pnls.size else 0.0,
            "exposure": round(float(np.mean([float(r.get("exposure") or 0.0) for r in rows])), 4),
            "profit_contribution": round(year_pnl / total_pnl, 4) if abs(total_pnl) > 1e-9 else 0.0,
        }
    return out


def _concentration(
    trades: list[TradeRecord],
    amounts: np.ndarray,
    yearly: dict[str, dict],
    total_return: float,
) -> dict:
    if amounts.size == 0:
        return {
            "top1_trade": 0.0,
            "top5_trade": 0.0,
            "top10_trade": 0.0,
            "top1_symbol": 0.0,
            "top5_symbol": 0.0,
            "top10_symbol": 0.0,
            "best_year": None,
            "worst_year_return": None,
            "remove_top5_still_profitable": total_return > 0,
            "remove_best_year_still_profitable": total_return > 0,
        }
    order = np.argsort(amounts)[::-1]
    total = float(amounts.sum())
    def _share(k: int) -> float:
        if abs(total) < 1e-9:
            return 0.0
        return float(amounts[order[:k]].sum() / total)

    by_symbol: dict[str, float] = defaultdict(float)
    for trade, amt in zip(trades, amounts, strict=True):
        by_symbol[trade.symbol] += float(amt)
    symbol_order = sorted(by_symbol.values(), reverse=True)

    def _sym(k: int) -> float:
        if abs(total) < 1e-9:
            return 0.0
        return float(sum(symbol_order[:k]) / total)

    top5 = float(amounts[order[:5]].sum())
    year_returns = {year: info["return"] for year, info in yearly.items()}
    best_year = max(year_returns, key=year_returns.get) if year_returns else None
    worst_year = min(year_returns, key=year_returns.get) if year_returns else None
    best_ret = year_returns.get(best_year, 0.0) if best_year else 0.0
    remaining_factor = (1.0 + total_return) / (1.0 + best_ret) if best_ret > -0.999999 else 0.0
    return {
        "top1_trade": round(_share(1), 4),
        "top5_trade": round(_share(5), 4),
        "top10_trade": round(_share(10), 4),
        "top1_symbol": round(_sym(1), 4),
        "top5_symbol": round(_sym(5), 4),
        "top10_symbol": round(_sym(10), 4),
        "best_year": best_year,
        "worst_year": worst_year,
        "worst_year_return": year_returns.get(worst_year) if worst_year else None,
        "remove_top5_still_profitable": bool((total - top5) > 0),
        "remove_best_year_still_profitable": bool(remaining_factor > 1.0),
    }

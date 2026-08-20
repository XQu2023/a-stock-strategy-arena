"""Trading-arena NAV, risk, year, and trade-distribution diagnostics."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from app.research.arena.trading_spec import INITIAL_CAPITAL, MAX_DD


def _curve_values(curve: list[dict]) -> np.ndarray:
    return np.array([row["value"] for row in curve], dtype=np.float64)


def max_drawdown(values: np.ndarray) -> tuple[float, int]:
    if values.size == 0:
        return 0.0, 0
    peak = np.maximum.accumulate(values)
    dd = values / np.where(peak > 0, peak, np.nan) - 1.0
    dd = np.where(np.isfinite(dd), dd, 0.0)
    trough = int(np.argmin(dd))
    return float(-dd.min()) if dd.size else 0.0, trough


def longest_drawdown_days(values: np.ndarray) -> int:
    if values.size == 0:
        return 0
    peak = np.maximum.accumulate(values)
    under = values < peak - 1e-12
    longest = current = 0
    for flag in under:
        if flag:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return int(longest)


def summarize_portfolio(
    curve: list[dict],
    trades: list,
    *,
    initial: float = INITIAL_CAPITAL,
    same_bar_ambiguity: int = 0,
    execution: dict[str, int] | None = None,
) -> dict[str, Any]:
    values = _curve_values(curve)
    nav = float(values[-1]) if values.size else float(initial)
    rets = np.diff(values) / np.where(values[:-1] > 0, values[:-1], np.nan)
    rets = rets[np.isfinite(rets)]
    mdd, _trough = max_drawdown(values)
    years = 0.0
    if curve:
        start = np.datetime64(curve[0]["date"])
        end = np.datetime64(curve[-1]["date"])
        years = max((end - start).astype("timedelta64[D]").astype(float) / 365.25, 1e-9)
    cagr = (nav / initial) ** (1.0 / years) - 1.0 if nav > 0 else -1.0
    vol = float(np.std(rets)) if rets.size > 1 else 0.0
    sharpe = float(np.mean(rets) / vol * np.sqrt(242)) if vol > 0 else 0.0
    downside = rets[rets < 0]
    dvol = float(np.std(downside)) if downside.size > 1 else 0.0
    sortino = float(np.mean(rets) / dvol * np.sqrt(242)) if dvol > 0 else 0.0
    calmar = (cagr / mdd) if mdd > 1e-12 else None
    pnls = np.array([float(t.pnl_pct) for t in trades], dtype=np.float64) if trades else np.array([])
    amounts = np.array([float(t.pnl_amount) for t in trades], dtype=np.float64) if trades else np.array([])
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    avg_win = float(np.mean(wins)) if wins.size else None
    avg_loss = float(np.mean(losses)) if losses.size else None
    payoff = None if avg_win is None or avg_loss is None or avg_loss == 0 else abs(avg_win / avg_loss)
    profit_factor = None
    if amounts.size:
        gp = float(amounts[amounts > 0].sum())
        gl = float(-amounts[amounts < 0].sum())
        profit_factor = (gp / gl) if gl > 1e-12 else None
    order = np.argsort(amounts)[::-1] if amounts.size else np.array([], dtype=int)
    top1 = float(amounts[order[0]]) if order.size else 0.0
    top5 = float(amounts[order[:5]].sum()) if order.size else 0.0
    top10 = float(amounts[order[:10]].sum()) if order.size else 0.0
    rest5 = float(amounts.sum() - top5)
    year_rows = _year_rows(curve, trades)
    best_year = max(year_rows, key=lambda y: y["return"]) if year_rows else None
    remaining = [y["return"] for y in year_rows if best_year is None or y["year"] != best_year["year"]]
    prod = 1.0
    for ret in remaining:
        prod *= 1.0 + ret
    pos_years = sum(1 for y in year_rows if y["return"] > 0)
    exposure = float(np.mean([row["exposure"] for row in curve])) if curve else 0.0
    cash_ratio = float(np.mean([row["cash"] / row["value"] if row["value"] else 1.0 for row in curve])) if curve else 1.0
    qualified = bool(mdd <= MAX_DD + 1e-12 and nav > initial)
    return {
        "final_nav": nav,
        "cagr": cagr,
        "mdd": mdd,
        "calmar": calmar,
        "sharpe": sharpe,
        "sortino": sortino,
        "trades": len(trades),
        "win_rate": None if pnls.size == 0 else float(np.mean(pnls > 0)),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff": payoff,
        "profit_factor": profit_factor,
        "median_trade": None if pnls.size == 0 else float(np.median(pnls)),
        "p10": _pct(pnls, 10),
        "p50": _pct(pnls, 50),
        "p90": _pct(pnls, 90),
        "p95": _pct(pnls, 95),
        "p99": _pct(pnls, 99),
        "top1_pnl": top1,
        "top5_pnl": top5,
        "top10_pnl": top10,
        "remove_top5_profitable": rest5 > 0,
        "remove_best_year_profitable": prod > 1.0,
        "positive_years": pos_years,
        "years": len(year_rows),
        "year_rows": year_rows,
        "exposure": exposure,
        "cash_ratio": cash_ratio,
        "longest_drawdown_days": longest_drawdown_days(values),
        "same_bar_ambiguity": same_bar_ambiguity,
        "execution": execution or {},
        "qualified": qualified,
        "status": "QUALIFIED" if qualified else "DISQUALIFIED",
    }


def _pct(values: np.ndarray, q: float) -> float | None:
    if values.size == 0:
        return None
    return float(np.percentile(values, q))


def _year_rows(curve: list[dict], trades: list) -> list[dict[str, Any]]:
    if not curve:
        return []
    by_year: dict[int, list[dict]] = defaultdict(list)
    for row in curve:
        by_year[int(row["date"][:4])].append(row)
    trades_by_year: dict[int, list] = defaultdict(list)
    for trade in trades:
        trades_by_year[int(str(trade.entry_date)[:4])].append(trade)
    out = []
    for year in range(2017, 2027):
        rows = by_year.get(year) or []
        if not rows:
            continue
        start = float(rows[0]["value"])
        end = float(rows[-1]["value"])
        year_trades = trades_by_year.get(year) or []
        pnls = [float(t.pnl_pct) for t in year_trades]
        mdd, _ = max_drawdown(np.array([r["value"] for r in rows], dtype=np.float64))
        out.append({
            "year": year,
            "return": (end / start - 1.0) if start > 0 else 0.0,
            "mdd": mdd,
            "trades": len(year_trades),
            "win_rate": None if not pnls else float(np.mean(np.array(pnls) > 0)),
            "exposure": float(np.mean([r["exposure"] for r in rows])),
            "pnl": float(sum(float(t.pnl_amount) for t in year_trades)),
        })
    return out


def regime_returns(curve: list[dict], regimes: np.ndarray, dates) -> dict[str, float | None]:
    if not curve:
        return {"BULL": None, "NEUTRAL": None, "BEAR": None}
    date_index = {day.isoformat(): i for i, day in enumerate(dates)}
    names = {0: "BEAR", 1: "NEUTRAL", 2: "BULL"}
    buckets: dict[str, list[float]] = {name: [] for name in names.values()}
    prev = None
    for row in curve:
        idx = date_index.get(row["date"])
        if idx is None or prev is None or prev <= 0:
            prev = float(row["value"])
            continue
        ret = float(row["value"]) / prev - 1.0
        label = names.get(int(regimes[idx]), "NEUTRAL")
        buckets[label].append(ret)
        prev = float(row["value"])
    out: dict[str, float | None] = {}
    for name, rets in buckets.items():
        if not rets:
            out[name] = None
            continue
        prod = 1.0
        for ret in rets:
            prod *= 1.0 + ret
        out[name] = prod - 1.0
    return out

"""Trading Arena V2 concentration, robustness, and drawdown forensics."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from app.research.arena.trading_metrics import summarize_portfolio
from app.research.arena.trading_spec_v2 import INITIAL_CAPITAL, MAX_DD


def _pct(values: np.ndarray, q: float) -> float | None:
    if values.size == 0:
        return None
    return float(np.percentile(values, q))


def concentration_metrics(curve: list[dict], trades: list) -> dict[str, Any]:
    positions = np.array([int(row.get("n_positions") or 0) for row in curve], dtype=np.float64)
    exposure = np.array([float(row.get("exposure") or 0.0) for row in curve], dtype=np.float64)
    by_symbol: dict[str, float] = defaultdict(float)
    by_day: dict[str, float] = defaultdict(float)
    for trade in trades:
        by_symbol[str(trade.symbol)] += float(trade.pnl_amount)
        by_day[str(trade.exit_date)] += float(trade.pnl_amount)
    symbol_pnls = np.array(list(by_symbol.values()), dtype=np.float64) if by_symbol else np.array([])
    abs_sum = float(np.abs(symbol_pnls).sum()) if symbol_pnls.size else 0.0
    if abs_sum > 0:
        shares = np.abs(symbol_pnls) / abs_sum
        hhi = float(np.sum(shares * shares))
    else:
        hhi = None
    order = np.argsort(symbol_pnls)[::-1] if symbol_pnls.size else np.array([], dtype=int)
    top1 = float(symbol_pnls[order[0]]) if order.size else 0.0
    top5 = float(symbol_pnls[order[:5]].sum()) if order.size else 0.0
    top10 = float(symbol_pnls[order[:10]].sum()) if order.size else 0.0
    day_vals = np.array(list(by_day.values()), dtype=np.float64) if by_day else np.array([])
    largest_day = float(day_vals[np.argmax(np.abs(day_vals))]) if day_vals.size else 0.0
    return {
        "average_positions": float(positions.mean()) if positions.size else 0.0,
        "median_positions": float(np.median(positions)) if positions.size else 0.0,
        "p90_positions": _pct(positions, 90),
        "maximum_positions": int(positions.max()) if positions.size else 0,
        "average_exposure": float(exposure.mean()) if exposure.size else 0.0,
        "median_exposure": float(np.median(exposure)) if exposure.size else 0.0,
        "p90_exposure": _pct(exposure, 90),
        "maximum_exposure": float(exposure.max()) if exposure.size else 0.0,
        "cash_ratio": float(np.mean([
            row["cash"] / row["value"] if row.get("value") else 1.0 for row in curve
        ])) if curve else 1.0,
        "days_holdings_gt_20": int(np.sum(positions > 20)) if positions.size else 0,
        "days_holdings_gt_10": int(np.sum(positions > 10)) if positions.size else 0,
        "largest_single_name_pnl_contribution": top1,
        "top5_pnl_contribution": top5,
        "top10_pnl_contribution": top10,
        "largest_single_day_pnl_contribution": largest_day,
        "hhi_trade_pnl_by_symbol": hhi,
    }


def half_sample_profitability(curve: list[dict]) -> dict[str, Any]:
    by_year: dict[int, list[dict]] = defaultdict(list)
    for row in curve:
        by_year[int(row["date"][:4])].append(row)

    def _period(years: range) -> dict[str, Any]:
        rows: list[dict] = []
        for year in years:
            rows.extend(by_year.get(year) or [])
        if len(rows) < 2:
            return {"return": None, "profitable": False, "start_nav": None, "end_nav": None}
        start = float(rows[0]["value"])
        end = float(rows[-1]["value"])
        ret = (end / start - 1.0) if start > 0 else 0.0
        return {"return": ret, "profitable": bool(end > start), "start_nav": start, "end_nav": end}

    first = _period(range(2017, 2022))
    second = _period(range(2022, 2027))
    return {
        "first_half": first,
        "second_half": second,
        "first_half_profitable": bool(first["profitable"]),
        "second_half_profitable": bool(second["profitable"]),
        "both_halves_profitable": bool(first["profitable"] and second["profitable"]),
    }


def remove_top_trades_profitable(trades: list, n: int) -> bool:
    amounts = np.array([float(t.pnl_amount) for t in trades], dtype=np.float64) if trades else np.array([])
    if amounts.size == 0:
        return False
    order = np.argsort(amounts)[::-1]
    keep = order[n:] if amounts.size > n else np.array([], dtype=int)
    return bool(float(amounts[keep].sum()) > 0) if keep.size else False


def s1_bucket_fills(fill_buckets: list[int]) -> dict[str, int]:
    out = {f"B{i}": 0 for i in range(1, 6)}
    for raw in fill_buckets:
        if 0 <= int(raw) <= 4:
            out[f"B{int(raw) + 1}"] += 1
    return out


def regime_trade_stats(trades: list, regimes: np.ndarray, dates) -> dict[str, dict[str, Any]]:
    names = {0: "BEAR", 1: "NEUTRAL", 2: "BULL"}
    date_index = {day.isoformat(): i for i, day in enumerate(dates)}
    buckets: dict[str, list] = {name: [] for name in names.values()}
    for trade in trades:
        idx = date_index.get(str(trade.entry_date))
        if idx is None:
            continue
        label = names.get(int(regimes[idx]), "NEUTRAL")
        buckets[label].append(trade)
    out: dict[str, dict[str, Any]] = {}
    for name, rows in buckets.items():
        amounts = np.array([float(t.pnl_amount) for t in rows], dtype=np.float64) if rows else np.array([])
        pnls = np.array([float(t.pnl_pct) for t in rows], dtype=np.float64) if rows else np.array([])
        gp = float(amounts[amounts > 0].sum()) if amounts.size else 0.0
        gl = float(-amounts[amounts < 0].sum()) if amounts.size else 0.0
        out[name] = {
            "return_contribution": float(amounts.sum()) if amounts.size else 0.0,
            "trade_count": len(rows),
            "win_rate": None if pnls.size == 0 else float(np.mean(pnls > 0)),
            "profit_factor": None if gl <= 1e-12 else gp / gl,
        }
    return out


def drawdown_forensic(
    curve: list[dict],
    trades: list,
    *,
    regimes: np.ndarray,
    dates,
    cluster: dict[str, Any] | None = None,
) -> dict[str, Any]:
    values = np.array([row["value"] for row in curve], dtype=np.float64)
    if values.size == 0:
        return {"cause": "E", "flags": []}
    peak = np.maximum.accumulate(values)
    dd = values / np.where(peak > 0, peak, np.nan) - 1.0
    dd = np.where(np.isfinite(dd), dd, 0.0)
    trough_i = int(np.argmin(dd))
    peak_i = int(np.argmax(values[: trough_i + 1])) if trough_i >= 0 else 0
    recovery_i = None
    peak_val = float(values[peak_i])
    for i in range(trough_i + 1, values.size):
        if values[i] >= peak_val - 1e-9:
            recovery_i = i
            break
    peak_date = curve[peak_i]["date"]
    trough_date = curve[trough_i]["date"]
    recovery_date = None if recovery_i is None else curve[recovery_i]["date"]
    date_index = {day.isoformat(): i for i, day in enumerate(dates)}
    trough_idx = date_index.get(trough_date)
    names = {0: "BEAR", 1: "NEUTRAL", 2: "BULL"}
    trough_regime = names.get(int(regimes[trough_idx]), "NEUTRAL") if trough_idx is not None else None

    window_trades = [
        t for t in trades
        if str(t.entry_date) <= trough_date and str(t.exit_date) >= peak_date
    ]
    amounts = np.array([float(t.pnl_amount) for t in window_trades], dtype=np.float64) if window_trades else np.array([])
    abs_sum = float(np.abs(amounts).sum()) if amounts.size else 0.0
    order = np.argsort(amounts) if amounts.size else np.array([], dtype=int)
    losers = [window_trades[int(i)] for i in order[:5]] if order.size else []
    top1_loss_share = None
    top5_loss_share = None
    if abs_sum > 0 and amounts.size:
        sorted_abs = np.sort(np.abs(amounts))[::-1]
        top1_loss_share = float(sorted_abs[0] / abs_sum)
        top5_loss_share = float(sorted_abs[:5].sum() / abs_sum)
    blocked_in_window = [t for t in window_trades if int(getattr(t, "blocked_exit_days", 0) or 0) >= 1]
    blocked_in_losers = any(int(getattr(t, "blocked_exit_days", 0) or 0) >= 1 for t in losers)
    mean_pnl = float(np.mean(amounts)) if amounts.size else 0.0
    max_positions = int(max((row.get("n_positions") or 0) for row in curve[peak_i: trough_i + 1])) if curve else 0
    positions_at_trough = int(curve[trough_i].get("n_positions") or 0)
    blocked_at_trough = int(curve[trough_i].get("n_blocked") or 0)

    cluster_on_trough = None
    rolling_prev_5 = None
    p90_cluster = None
    median_cluster = None
    if cluster is not None and trough_idx is not None:
        counts = cluster["counts"]
        cluster_on_trough = int(counts[trough_idx])
        rolling_prev_5 = int(cluster["prev5"][trough_idx])
        positive = counts[counts > 0]
        if positive.size:
            p90_cluster = float(np.percentile(positive, 90))
            median_cluster = float(np.median(positive))

    flags: list[str] = []
    if (
        (top1_loss_share is not None and top1_loss_share >= 0.40)
        or (top5_loss_share is not None and top5_loss_share >= 0.80)
        or max_positions <= 2
    ):
        flags.append("B")
    if trough_regime == "BEAR" and p90_cluster is not None and median_cluster is not None:
        if (cluster_on_trough or 0) >= p90_cluster or (rolling_prev_5 or 0) >= 3 * median_cluster:
            flags.append("C")
    elif trough_regime == "BEAR" and cluster is None:
        flags.append("C")
    if blocked_in_window and blocked_in_losers:
        flags.append("D")
    if mean_pnl < 0 and "B" not in flags and "C" not in flags and "D" not in flags:
        flags.append("A")
    bcd = [flag for flag in flags if flag in {"B", "C", "D"}]
    cause = "E" if len(bcd) >= 2 or not flags else flags[0]

    return {
        "mdd_start_peak_date": peak_date,
        "trough_date": trough_date,
        "recovery_date": recovery_date,
        "positions_held_at_trough": positions_at_trough,
        "blocked_exits_at_trough": blocked_at_trough,
        "blocked_exit_trades_in_window": len(blocked_in_window),
        "largest_losing_positions": [
            {"symbol": t.symbol, "pnl_amount": float(t.pnl_amount), "blocked_exit_days": int(t.blocked_exit_days or 0)}
            for t in losers
        ],
        "market_regime": trough_regime,
        "cluster_density": {
            "signals_on_trough": cluster_on_trough,
            "prev5": rolling_prev_5,
            "p90_cluster": p90_cluster,
            "median_cluster": median_cluster,
        },
        "top1_loss_share": top1_loss_share,
        "top5_loss_share": top5_loss_share,
        "mean_window_pnl": mean_pnl,
        "maximum_positions_in_dd": max_positions,
        "flags": flags,
        "cause": cause,
    }


def summarize_v2(
    curve: list[dict],
    trades: list,
    *,
    capacity: dict[str, int] | None = None,
    fill_buckets: list[int] | None = None,
    same_bar_ambiguity: int = 0,
    execution: dict[str, int] | None = None,
    regimes: np.ndarray | None = None,
    dates=None,
    cluster: dict[str, Any] | None = None,
    reentry_after_exit: int = 0,
    initial: float = INITIAL_CAPITAL,
) -> dict[str, Any]:
    stats = summarize_portfolio(
        curve,
        trades,
        initial=initial,
        same_bar_ambiguity=same_bar_ambiguity,
        execution=execution,
    )
    conc = concentration_metrics(curve, trades)
    halves = half_sample_profitability(curve)
    stats.update(conc)
    stats.update(halves)
    stats["remove_top10_profitable"] = remove_top_trades_profitable(trades, 10)
    stats["capacity"] = capacity or {}
    stats["s1_fills_by_bucket"] = s1_bucket_fills(fill_buckets or [])
    stats["reentry_after_exit"] = reentry_after_exit
    stats["avg_holding"] = (
        None if not trades else float(np.mean([float(t.duration) for t in trades]))
    )
    if regimes is not None and dates is not None:
        stats["regime_trades"] = regime_trade_stats(trades, regimes, dates)
        stats["drawdown_forensic"] = drawdown_forensic(
            curve, trades, regimes=regimes, dates=dates, cluster=cluster,
        )
    stats["qualified"] = bool(stats["mdd"] <= MAX_DD + 1e-12 and stats["final_nav"] > initial)
    stats["status"] = "QUALIFIED" if stats["qualified"] else "DISQUALIFIED"
    return stats

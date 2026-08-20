"""Phase 3.8.3 S1 regime/factor failure attribution. Forensic only. No strategy change."""
from __future__ import annotations

import gc
import json
import subprocess
from datetime import date
from inspect import getsource
from pathlib import Path
from typing import Any

import numpy as np

from app.price_limits import board_kind
from app.research.arena.delisting_accounting_spec import spec_sha256 as accounting_spec_sha256
from app.research.arena.exitability_features import build_opportunity_features, load_extra_basic
from app.research.arena.exitability_labels import collect_fill_eligible, label_opportunities
from app.research.arena.exitability_models import (
    design_matrix,
    fit_l2_logistic,
    predict_proba,
    roc_auc,
)
from app.research.arena.exitability_run import _assert_limit_join_by_symbol
from app.research.arena.exitability_session import buy_allowed, sell_reason_codes, session_flags
from app.research.arena.exitability_spec import FORBIDDEN_PREDICTORS
from app.research.arena.exitability_tail_gate_run import _score, _slice_rows
from app.research.arena.exitability_tail_gate_spec import GATE_FEATURES
from app.research.arena.exitability_tail_gate_spec import (
    require_valid_spec as require_gate_spec,
)
from app.research.arena.s1_drawdown_attribution import episode_from_curve
from app.research.arena.s1_lifecycle_accounting_replay import (
    LeanTrace,
    _fictitious,
    _replay_s1,
    _stop_if_hot,
)
from app.research.arena.s1_regime_factor_attribution_spec import (
    ACCOUNTING_SHA,
    BOARDS,
    G1_THRESHOLD,
    G2_THRESHOLD,
    HORIZONS,
    IDENTITY_MDD,
    IDENTITY_WINDOWS,
    LIQ_BUCKETS,
    REQUIRED_HEAD,
    SIZE_BUCKETS,
    classify_failure,
    liquidity_bucket,
    require_valid_spec,
    size_bucket,
)
from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.selection_features import cross_section_rank, lagged_return
from app.research.arena.trading_market import load_trading_market
from app.research.arena.trading_metrics import max_drawdown
from app.research.arena.trading_portfolio_v2 import simulate_portfolio_v2
from app.research.arena.trading_run import _adj
from app.research.arena.trading_spec_v2 import (
    S1_SIGNALS_FROZEN,
    S9_SIGNALS_FROZEN,
    structure_config,
)
from app.research.tushare.cache import ResearchCache

AUDIT = "s1_regime_factor_attribution_v1"
FORWARD_START = date(2022, 1, 1)
FORWARD_END = date(2026, 8, 18)
DRAW_COEF_REMAINS = 0.10


def _head() -> str:
    root = Path(__file__).resolve().parents[4]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _write(payload: dict[str, Any]) -> Path:
    return ResearchCache.default().write_audit(AUDIT, payload)


def _mean(values: np.ndarray | list[float]) -> float | None:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(arr.mean())


def _median(values: np.ndarray | list[float]) -> float | None:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(np.median(arr))


def _pct(values: np.ndarray | list[float], q: float) -> float | None:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(np.percentile(arr, q))


def _win_rate(values: np.ndarray | list[float]) -> float | None:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(np.mean(arr > 0.0))


def ret_summary(values: np.ndarray | list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(np.isfinite(arr).sum()) if arr.size else 0,
        "mean": _mean(arr),
        "median": _median(arr),
        "win_rate": _win_rate(arr),
        "missing": int((~np.isfinite(arr)).sum()) if arr.size else 0,
    }


def loss_share(pnls: np.ndarray, mask: np.ndarray) -> float | None:
    gross = np.minimum(pnls, 0.0)
    denom = float(gross.sum())
    if denom >= -1e-12:
        return None
    return float(gross[mask].sum() / denom)


def _fwd_matrix(adj: np.ndarray, horizon: int) -> np.ndarray:
    out = np.full(adj.shape, np.nan, dtype=np.float64)
    if horizon <= 0 or adj.shape[0] <= horizon:
        return out
    p0 = adj[:-horizon]
    p1 = adj[horizon:]
    good = np.isfinite(p0) & np.isfinite(p1) & (p0 > 0) & (p1 > 0)
    np.divide(p1, p0, out=out[:-horizon], where=good)
    out[:-horizon] -= 1.0
    out[:-horizon][~good] = np.nan
    return out


def horizon_from_entry(adj: np.ndarray, entry_i: np.ndarray, asset_j: np.ndarray, horizon: int) -> np.ndarray:
    n_days = adj.shape[0]
    out = np.full(entry_i.size, np.nan, dtype=np.float64)
    i0 = entry_i.astype(np.int64)
    i1 = i0 + int(horizon)
    j = asset_j.astype(np.int64)
    ok = (i0 >= 0) & (i0 < n_days) & (i1 >= 0) & (i1 < n_days)
    if not ok.any():
        return out
    p0 = adj[i0[ok], j[ok]]
    p1 = adj[i1[ok], j[ok]]
    good = np.isfinite(p0) & np.isfinite(p1) & (p0 > 0) & (p1 > 0)
    tmp = np.full(ok.sum(), np.nan, dtype=np.float64)
    tmp[good] = p1[good] / p0[good] - 1.0
    out[ok] = tmp
    return out


def period_slices(dates: tuple, *, peak: str, trough: str, sessions: int) -> dict[str, tuple[int, int]]:
    iso = [d.isoformat() if hasattr(d, "isoformat") else str(d) for d in dates]
    peak_i = iso.index(peak)
    trough_i = iso.index(trough)
    pre_lo = max(0, peak_i - sessions)
    pre_hi = peak_i - 1
    post_lo = trough_i + 1
    post_hi = min(len(iso) - 1, trough_i + sessions)
    fwd_lo = next(i for i, day in enumerate(iso) if day >= FORWARD_START.isoformat())
    fwd_hi = next(i for i in range(len(iso) - 1, -1, -1) if iso[i] <= FORWARD_END.isoformat())
    return {
        "DRAW": (peak_i, trough_i),
        "PRE": (pre_lo, pre_hi) if pre_hi >= pre_lo else (peak_i, peak_i),
        "POST": (post_lo, post_hi) if post_hi >= post_lo else (trough_i, trough_i),
        "FULL": (fwd_lo, fwd_hi),
    }


def overlapping_mask(entry_i: np.ndarray, exit_i: np.ndarray, lo: int, hi: int) -> np.ndarray:
    return (exit_i >= lo) & (entry_i <= hi)


def entry_in_window_mask(entry_i: np.ndarray, lo: int, hi: int) -> np.ndarray:
    return (entry_i >= lo) & (entry_i <= hi)


def market_regime_block(
    adj: np.ndarray,
    eligible: np.ndarray,
    s1_mask: np.ndarray,
    buy_ok: np.ndarray,
    *,
    lo: int,
    hi: int,
) -> dict[str, Any]:
    n_days, n_sym = adj.shape
    ret1 = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    prev = adj[:-1]
    nxt = adj[1:]
    good = np.isfinite(prev) & np.isfinite(nxt) & (prev > 0) & (nxt > 0)
    np.divide(nxt, prev, out=ret1[1:], where=good)
    ret1[1:] -= 1.0
    ret1[1:][~good] = np.nan
    fwd5 = _fwd_matrix(adj, 5)
    fwd20 = _fwd_matrix(adj, 20)
    daily_ew = []
    daily_med = []
    daily_pos = []
    daily_fwd5 = []
    daily_fwd20 = []
    daily_disp = []
    wealth = 1.0
    for i in range(lo, hi + 1):
        mask = eligible[i] & np.isfinite(ret1[i])
        if int(mask.sum()) == 0:
            continue
        vals = ret1[i, mask]
        ew = float(vals.mean())
        wealth *= 1.0 + ew
        daily_ew.append(ew)
        daily_med.append(float(np.median(vals)))
        daily_pos.append(float(np.mean(vals > 0.0)))
        daily_disp.append(float(vals.std()))
        f5 = fwd5[i, eligible[i]]
        f20 = fwd20[i, eligible[i]]
        daily_fwd5.append(_median(f5))
        daily_fwd20.append(_median(f20))
    s1_i, s1_j = collect_fill_eligible(s1_mask, buy_ok)
    in_win = (s1_i >= lo) & (s1_i <= hi)
    s1_5 = horizon_from_entry(adj, s1_i[in_win] + 1, s1_j[in_win], 5)
    s1_20 = horizon_from_entry(adj, s1_i[in_win] + 1, s1_j[in_win], 20)
    return {
        "n_sessions": int(hi - lo + 1),
        "eligible_ew_period_return": wealth - 1.0 if daily_ew else None,
        "mean_daily_ew": _mean(daily_ew),
        "mean_daily_median": _mean(daily_med),
        "mean_pct_positive": _mean(daily_pos),
        "mean_daily_dispersion": _mean(daily_disp),
        "cross_section_median_5d": _mean([x for x in daily_fwd5 if x is not None]),
        "cross_section_median_20d": _mean([x for x in daily_fwd20 if x is not None]),
        "s1_opportunity": {"n": int(in_win.sum()), "ret5": ret_summary(s1_5), "ret20": ret_summary(s1_20)},
        "vol_daily_ew": None if len(daily_ew) < 2 else float(np.std(np.asarray(daily_ew, dtype=np.float64))),
    }


def compact_trades(result, *, iso_index: dict[str, int], sym_index: dict[str, int]) -> list[dict[str, Any]]:
    rows = []
    for trade in result.trades:
        entry = str(trade.entry_date)
        if entry < FORWARD_START.isoformat():
            continue
        symbol = str(trade.symbol)
        if symbol not in sym_index or entry not in iso_index:
            continue
        exit_d = str(trade.exit_date)
        rows.append({
            "symbol": symbol,
            "j": int(sym_index[symbol]),
            "entry": entry,
            "exit": exit_d,
            "entry_i": int(iso_index[entry]),
            "exit_i": int(iso_index.get(exit_d, iso_index[entry])),
            "pnl_amount": float(trade.pnl_amount),
            "pnl_pct": float(trade.pnl_pct),
            "entry_value": float(trade.entry_value or 0.0),
            "duration": int(trade.duration or 0),
            "exit_reason": str(trade.exit_reason),
            "blocked_exit_days": int(trade.blocked_exit_days or 0),
        })
    return rows


def annotate_trades(
    rows: list[dict[str, Any]],
    *,
    boards: np.ndarray,
    rank_circ: np.ndarray,
    amount_rank: np.ndarray,
    ret5: np.ndarray,
) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        signal_i = max(int(row["entry_i"]) - 1, 0)
        j = int(row["j"])
        size = float(rank_circ[signal_i, j]) if np.isfinite(rank_circ[signal_i, j]) else float("nan")
        liq = float(amount_rank[signal_i, j]) if np.isfinite(amount_rank[signal_i, j]) else float("nan")
        recent = float(ret5[signal_i, j]) if np.isfinite(ret5[signal_i, j]) else float("nan")
        item = dict(row)
        item["board"] = str(boards[j])
        item["size_pct"] = size
        item["liq_pct"] = liq
        item["ret5"] = recent
        item["size_bucket"] = size_bucket(size)
        item["liq_bucket"] = liquidity_bucket(liq)
        item["signal_i"] = signal_i
        out.append(item)
    return out


def attach_horizons(rows: list[dict[str, Any]], adj: np.ndarray) -> list[dict[str, Any]]:
    if not rows:
        return rows
    entry_i = np.array([r["entry_i"] for r in rows], dtype=np.int64)
    asset_j = np.array([r["j"] for r in rows], dtype=np.int64)
    labels = {h: horizon_from_entry(adj, entry_i, asset_j, h) for h in HORIZONS}
    for i, row in enumerate(rows):
        for h in HORIZONS:
            row[f"h{h}"] = float(labels[h][i]) if np.isfinite(labels[h][i]) else None
    return rows


def group_report(rows: list[dict[str, Any]], key: str, keys: tuple[str, ...]) -> dict[str, Any]:
    if not rows:
        return {k: {"n": 0} for k in keys}
    pnls = np.array([r["pnl_amount"] for r in rows], dtype=np.float64)
    total_cap = float(sum(r["entry_value"] for r in rows))
    out: dict[str, Any] = {}
    for name in keys:
        sub = [r for r in rows if r.get(key) == name]
        mask = np.array([r.get(key) == name for r in rows], dtype=bool)
        rets = [r["pnl_pct"] for r in sub]
        cap = float(sum(r["entry_value"] for r in sub))
        out[name] = {
            "n": len(sub),
            "fill_share": (len(sub) / len(rows)) if rows else None,
            "capital": cap,
            "capital_share": (cap / total_cap) if total_cap > 1e-12 else None,
            "realized_pnl": float(sum(r["pnl_amount"] for r in sub)),
            "loss_share": loss_share(pnls, mask),
            "mean_ret": _mean(rets),
            "median_ret": _median(rets),
            "win_rate": _win_rate(rets),
            "avg_hold_sessions": _mean([r["duration"] for r in sub]),
        }
    return out


def occupancy_days(rows: list[dict[str, Any]], lo: int, hi: int, key: str, keys: tuple[str, ...]) -> dict[str, Any]:
    counts = {k: 0 for k in keys}
    total = 0
    for row in rows:
        a = max(int(row["entry_i"]), lo)
        b = min(int(row["exit_i"]), hi + 1)
        held = max(0, b - a)
        name = row.get(key)
        if name in counts:
            counts[name] += held
        total += held
    return {
        k: {"position_days": counts[k], "share": (counts[k] / total) if total else None}
        for k in keys
    }


def size_percentiles(rows: list[dict[str, Any]]) -> dict[str, Any]:
    vals = np.array([r["size_pct"] for r in rows], dtype=np.float64)
    return {
        "n": int(np.isfinite(vals).sum()),
        "median": _median(vals),
        "p10": _pct(vals, 10),
        "p25": _pct(vals, 25),
        "p75": _pct(vals, 75),
        "p90": _pct(vals, 90),
        "missing": int((~np.isfinite(vals)).sum()),
    }


def horizon_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for h in HORIZONS:
        vals = [r.get(f"h{h}") for r in rows]
        arr = np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float64)
        out[str(h)] = ret_summary(arr)
    shape = []
    for h in range(1, 21):
        key = f"h{h}"
        if h in HORIZONS:
            shape.append({"h": h, "mean": out[str(h)]["mean"]})
        else:
            shape.append({"h": h, "mean": _mean([r.get(key) for r in rows if r.get(key) is not None])})
    out["shape_1_to_20"] = shape
    return out


def fill_shape(rows: list[dict[str, Any]], adj: np.ndarray) -> list[dict[str, Any]]:
    if not rows:
        return [{"h": h, "mean": None} for h in range(1, 21)]
    entry_i = np.array([r["entry_i"] for r in rows], dtype=np.int64)
    asset_j = np.array([r["j"] for r in rows], dtype=np.int64)
    out = []
    for h in range(1, 21):
        out.append({"h": h, "mean": _mean(horizon_from_entry(adj, entry_i, asset_j, h))})
    return out


def pairwise_factor(
    rows: list[dict[str, Any]],
    adj: np.ndarray,
    *,
    lo: int,
    hi: int,
    min_overlap: int,
    major_n: int,
    boards: np.ndarray,
) -> dict[str, Any]:
    n_days = hi - lo + 1
    held: list[list[tuple[int, float]]] = [[] for _ in range(n_days)]
    for row in rows:
        a = max(int(row["entry_i"]), lo)
        b = min(int(row["exit_i"]), hi + 1)
        j = int(row["j"])
        for i in range(a, b):
            if i <= 0:
                continue
            p0 = adj[i - 1, j]
            p1 = adj[i, j]
            if not (np.isfinite(p0) and np.isfinite(p1) and p0 > 0 and p1 > 0):
                continue
            held[i - lo].append((j, float(p1 / p0 - 1.0)))
    moments: dict[tuple[int, int], list[float]] = {}
    daily = []
    for day_k, items in enumerate(held):
        n_held = len(items)
        if n_held == 0:
            continue
        rets = np.array([r for _j, r in items], dtype=np.float64)
        pct_neg = float(np.mean(rets < 0.0))
        med = float(np.median(rets))
        ew = float(rets.mean())
        order = np.argsort(rets)
        worst = float(-rets[order[0]] / abs(ew)) if abs(ew) > 1e-12 and rets[order[0]] < 0 else None
        top5 = None
        if ew < 0:
            losses = np.minimum(rets, 0.0)
            denom = float(losses.sum())
            if denom < 0:
                worst5 = np.sort(losses)[: min(5, losses.size)]
                top5 = float(worst5.sum() / denom)
        daily.append({
            "date_index": lo + day_k,
            "n": n_held,
            "ew": ew,
            "median": med,
            "pct_negative": pct_neg,
            "largest_contributor_share": worst,
            "top5_share": top5,
        })
        for a in range(n_held):
            for b in range(a + 1, n_held):
                j1, r1 = items[a]
                j2, r2 = items[b]
                if j1 == j2:
                    continue
                pair = (min(j1, j2), max(j1, j2))
                slot = moments.get(pair)
                if slot is None:
                    moments[pair] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                    slot = moments[pair]
                xa, xb = (r1, r2) if j1 < j2 else (r2, r1)
                slot[0] += 1.0
                slot[1] += xa
                slot[2] += xb
                slot[3] += xa * xa
                slot[4] += xb * xb
                slot[5] += xa * xb
    corrs = []
    for n, sx, sy, sxx, syy, sxy in moments.values():
        if n < min_overlap:
            continue
        vx = sxx - sx * sx / n
        vy = syy - sy * sy / n
        cv = sxy - sx * sy / n
        if vx <= 1e-18 or vy <= 1e-18:
            continue
        corrs.append(float(cv / (vx * vy) ** 0.5))
    rho_med = _median(corrs)
    rho_mean = _mean(corrs)
    n_bar = _mean([row["n"] for row in daily])
    n_eff = None
    if n_bar is not None and rho_med is not None:
        n_eff = float(n_bar / (1.0 + (n_bar - 1.0) * max(float(rho_med), 0.0)))
    worst_days = sorted(daily, key=lambda r: r["ew"])[: max(1, major_n)]
    major_neg = _median([row["pct_negative"] for row in worst_days])
    board_conc = occupancy_days(rows, lo, hi, "board", BOARDS)
    size_conc = occupancy_days(rows, lo, hi, "size_bucket", tuple(b[0] for b in SIZE_BUCKETS))
    liq_conc = occupancy_days(rows, lo, hi, "liq_bucket", tuple(b[0] for b in LIQ_BUCKETS))
    return {
        "n_pair_corrs": len(corrs),
        "mean_pairwise_corr": rho_mean,
        "median_pairwise_corr": rho_med,
        "n_eff": n_eff,
        "mean_holdings": n_bar,
        "major_loss_days": [
            {k: row[k] for k in ("n", "ew", "median", "pct_negative", "largest_contributor_share", "top5_share")}
            | {"date_index": row["date_index"]}
            for row in worst_days
        ],
        "major_loss_pct_negative": major_neg,
        "board_concentration": board_conc,
        "size_concentration": size_conc,
        "liquidity_concentration": liq_conc,
    }


def size_liq_interaction(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pnls = np.array([r["pnl_amount"] for r in rows], dtype=np.float64) if rows else np.array([])
    out = []
    for s_name, _slo, _shi in SIZE_BUCKETS:
        for l_name, _llo, _lhi in LIQ_BUCKETS:
            sub = [r for r in rows if r.get("size_bucket") == s_name and r.get("liq_bucket") == l_name]
            mask = np.array(
                [r.get("size_bucket") == s_name and r.get("liq_bucket") == l_name for r in rows],
                dtype=bool,
            ) if rows else np.array([], dtype=bool)
            rets = [r["pnl_pct"] for r in sub]
            out.append({
                "size_bucket": s_name,
                "liq_bucket": l_name,
                "n": len(sub),
                "realized_pnl": float(sum(r["pnl_amount"] for r in sub)),
                "loss_share": loss_share(pnls, mask) if mask.size else None,
                "mean_ret": _mean(rets),
                "win_rate": _win_rate(rets),
            })
    return out


def bj_opportunity_compare(
    *,
    adj: np.ndarray,
    s1_mask: np.ndarray,
    buy_ok: np.ndarray,
    boards: np.ndarray,
    fill_keys: set[tuple[int, int]],
    lo: int,
    hi: int,
) -> dict[str, Any]:
    s1_i, s1_j = collect_fill_eligible(s1_mask, buy_ok)
    in_win = (s1_i >= lo) & (s1_i <= hi) & (boards[s1_j] == "bj")
    i = s1_i[in_win]
    j = s1_j[in_win]
    filled = np.array([(int(a), int(b)) in fill_keys for a, b in zip(i, j, strict=False)], dtype=bool)
    out = {}
    for name, mask in (("filled", filled), ("not_selected", ~filled), ("all_bj_s1", np.ones(i.size, dtype=bool))):
        if i.size == 0:
            out[name] = {"n": 0, "ret5": ret_summary([]), "ret20": ret_summary([])}
            continue
        out[name] = {
            "n": int(mask.sum()),
            "ret5": ret_summary(horizon_from_entry(adj, i[mask] + 1, j[mask], 5)),
            "ret20": ret_summary(horizon_from_entry(adj, i[mask] + 1, j[mask], 20)),
        }
    return out


def diagnostic_model(rows: list[dict[str, Any]], *, draw_lo: int, draw_hi: int) -> dict[str, Any]:
    usable = [
        r for r in rows
        if np.isfinite(r.get("size_pct", np.nan))
        and np.isfinite(r.get("liq_pct", np.nan))
        and r.get("pnl_pct") is not None
    ]
    dropped = len(rows) - len(usable)
    if len(usable) < 50:
        return {"n": len(usable), "dropped_missing": dropped, "insufficient": True}
    size = np.array([r["size_pct"] for r in usable], dtype=np.float64)
    liq = np.array([r["liq_pct"] for r in usable], dtype=np.float64)
    recent = np.array([
        r["ret5"] if np.isfinite(r.get("ret5", np.nan)) else 0.0 for r in usable
    ], dtype=np.float64)
    y = np.array([1.0 if float(r["pnl_pct"]) < 0.0 else 0.0 for r in usable], dtype=np.float64)
    draw = np.array([
        1.0 if draw_lo <= int(r["entry_i"]) <= draw_hi else 0.0 for r in usable
    ], dtype=np.float64)
    bj = np.array([1.0 if r["board"] == "bj" else 0.0 for r in usable], dtype=np.float64)
    chx = np.array([1.0 if r["board"] == "chinext" else 0.0 for r in usable], dtype=np.float64)
    star = np.array([1.0 if r["board"] == "star" else 0.0 for r in usable], dtype=np.float64)

    def _z(arr: np.ndarray) -> np.ndarray:
        mu = float(arr.mean())
        sd = float(arr.std())
        if sd < 1e-12:
            sd = 1.0
        return (arr - mu) / sd

    x = np.column_stack([
        np.ones(len(usable)),
        _z(size),
        _z(liq),
        _z(recent),
        bj,
        chx,
        star,
        draw,
    ])
    names = ["intercept", "size_pct_z", "liq_pct_z", "ret5_z", "bj", "chinext", "star", "draw"]
    w = fit_l2_logistic(x, y)
    p = predict_proba(x, w)
    draw_m = draw.astype(bool)
    return {
        "n": len(usable),
        "dropped_missing": dropped,
        "insufficient": False,
        "weights": {name: float(val) for name, val in zip(names, w, strict=True)},
        "auc": roc_auc(y, p),
        "draw_coef": float(w[-1]),
        "draw_effect_remains": bool(float(w[-1]) > DRAW_COEF_REMAINS),
        "actual_draw_loss_rate": _mean(y[draw_m]) if draw_m.any() else None,
        "actual_other_loss_rate": _mean(y[~draw_m]) if (~draw_m).any() else None,
        "pred_draw_loss_rate": _mean(p[draw_m]) if draw_m.any() else None,
        "bj_coef": float(w[4]),
        "size_coef": float(w[1]),
        "liq_coef": float(w[2]),
    }


def s1_opp_size(rank_circ: np.ndarray, s1_mask: np.ndarray, buy_ok: np.ndarray, lo: int, hi: int) -> float | None:
    s1_i, s1_j = collect_fill_eligible(s1_mask, buy_ok)
    in_win = (s1_i >= lo) & (s1_i <= hi)
    vals = rank_circ[s1_i[in_win], s1_j[in_win]]
    return _median(vals)


def _frozen_gate(market, *, peak_rss: float) -> dict[str, Any]:
    raw = market.selection
    flags = session_flags(market)
    buy_ok = buy_allowed(flags)
    sell_codes = sell_reason_codes(flags)
    extra = load_extra_basic(market)
    peak_rss = _stop_if_hot(peak_rss)
    adj_close = _adj(raw.close, raw.adj)
    feat = prepare_features(
        adj_open=_adj(raw.open, raw.adj), adj_high=_adj(raw.high, raw.adj),
        adj_low=_adj(raw.low, raw.adj), adj_close=adj_close,
        volume=raw.volume.astype(np.float64), amount=raw.amount.astype(np.float64),
        circ_mv=raw.circ_mv.astype(np.float64), eligible=raw.eligible,
    )
    masks = build_engine_masks(feat)
    if int(masks["S9"].sum()) != S9_SIGNALS_FROZEN or int(masks["S1"].sum()) != S1_SIGNALS_FROZEN:
        raise RuntimeError("signal count drifted")
    if any(name in GATE_FEATURES for name in FORBIDDEN_PREDICTORS):
        raise RuntimeError("forbidden predictor leaked")
    fwd_i = next(i for i, day in enumerate(market.dates) if day >= FORWARD_START)
    s1_full = masks["S1"]
    s1_signal = s1_full.copy()
    s1_signal[:fwd_i] = False
    gate_spec = require_gate_spec()
    t1 = float(gate_spec["gates"]["G1"]["threshold"])
    t2 = float(gate_spec["gates"]["G2"]["threshold"])
    if abs(t1 - G1_THRESHOLD) > 1e-15 or abs(t2 - G2_THRESHOLD) > 1e-15:
        raise RuntimeError("gate threshold drifted")
    s9_i, s9_j = collect_fill_eligible(masks["S9"], buy_ok)
    s1_i, s1_j = collect_fill_eligible(s1_full, buy_ok)
    signal_i = np.concatenate([s9_i, s1_i])
    asset_j = np.concatenate([s9_j, s1_j])
    selectors = np.array(["S9"] * s9_i.size + ["S1"] * s1_i.size, dtype=object)
    lab = label_opportunities(signal_i=signal_i, asset_j=asset_j, sell_codes=sell_codes, adj_close=adj_close)
    rows = build_opportunity_features(
        market, flags, extra, adj_close, signal_i, asset_j, selectors=selectors,
    )
    del extra, flags, masks
    gc.collect()
    years = np.array([market.dates[int(i)].year for i in signal_i], dtype=np.int32)
    train = years <= 2021
    y4 = lab.label == "L4"
    x_train, _names, means, stds = design_matrix(_slice_rows(rows, np.flatnonzero(train)), continuous=GATE_FEATURES)
    w = fit_l2_logistic(x_train, y4[train].astype(np.float64))
    del x_train
    gc.collect()
    p = _score(rows, w, means, stds)
    g1_rej = p >= t1
    g2_rej = p >= t2
    n_days, n_sym = raw.close.shape
    g1_mat = np.zeros((n_days, n_sym), dtype=bool)
    g2_mat = np.zeros((n_days, n_sym), dtype=bool)
    g1_mat[signal_i[g1_rej], asset_j[g1_rej]] = True
    g2_mat[signal_i[g2_rej], asset_j[g2_rej]] = True
    del rows, p, lab, y4, s9_i, s9_j, s1_i, s1_j, signal_i, asset_j, selectors
    gc.collect()
    amount = raw.amount.astype(np.float64)
    amount_rank = cross_section_rank(amount, raw.eligible & np.isfinite(amount))
    del amount
    gc.collect()
    return {
        "s1_signal": s1_signal,
        "s1_full": s1_full,
        "circ": feat.circ_mv,
        "rank_circ": feat.rank_circ,
        "amount_rank": amount_rank,
        "eligible": raw.eligible,
        "adj": adj_close,
        "buy_ok": buy_ok,
        "g1_mat": g1_mat,
        "g2_mat": g2_mat,
        "t1": t1,
        "t2": t2,
        "peak": _stop_if_hot(peak_rss),
    }


def _replay_pack(market, s1_signal, gate_reject, circ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    trace = LeanTrace()
    result = _replay_s1(market, s1_signal, gate_reject=gate_reject, circ=circ, audit_hook=trace)
    iso_index = {d.isoformat(): i for i, d in enumerate(market.dates)}
    sym_index = {s: j for j, s in enumerate(market.symbols)}
    trades = compact_trades(result, iso_index=iso_index, sym_index=sym_index)
    curve = [row for row in result.equity_curve if str(row["date"]) >= FORWARD_START.isoformat()]
    episode = episode_from_curve(curve)
    mdd, _ = max_drawdown(np.array([float(r["tradable_nav"]) for r in curve], dtype=np.float64))
    pack = {
        "mdd": float(mdd),
        "episode": episode,
        "sizing_violations": int(trace.sizing_violations),
        "accounting_violations": int(trace.accounting_violations),
        "fictitious_sells": int(_fictitious(result)),
        "n_trades": len(trades),
    }
    if pack["sizing_violations"] or pack["accounting_violations"] or pack["fictitious_sells"]:
        raise RuntimeError(
            f"invariants broken sizing={pack['sizing_violations']} "
            f"accounting={pack['accounting_violations']} fictitious={pack['fictitious_sells']}"
        )
    del result, trace
    gc.collect()
    return trades, pack


def _classify_metrics(
    *,
    draw_rows: list[dict[str, Any]],
    regime: dict[str, Any],
    board: dict[str, Any],
    size_pcts: dict[str, Any],
    size_tbl: dict[str, Any],
    factor: dict[str, Any],
    s1_opp_median_size: float | None,
) -> dict[str, Any]:
    fill5 = _mean([r["h5"] for r in draw_rows if r.get("h5") is not None])
    fill20 = _mean([r["h20"] for r in draw_rows if r.get("h20") is not None])
    elig5 = regime.get("cross_section_median_5d")
    gap = None if fill5 is None or elig5 is None else float(fill5) - float(elig5)
    vs_s1 = None
    if size_pcts.get("median") is not None and s1_opp_median_size is not None:
        vs_s1 = float(size_pcts["median"]) - float(s1_opp_median_size)
    return {
        "eligible_period_return": regime.get("eligible_ew_period_return"),
        "fill_minus_eligible_5d": gap,
        "fill_median_size_pct": size_pcts.get("median"),
        "fill_p75_size_pct": size_pcts.get("p75"),
        "fill_minus_s1_opp_median_size": vs_s1,
        "p00_p02_loss_share": (size_tbl.get("p00_p02") or {}).get("loss_share"),
        "bj_loss_share": (board.get("bj") or {}).get("loss_share"),
        "label_5d_mean": fill5,
        "label_20d_mean": fill20,
        "median_pairwise_corr": factor.get("median_pairwise_corr"),
        "n_eff": factor.get("n_eff"),
        "major_loss_pct_negative": factor.get("major_loss_pct_negative"),
    }


def attribute_system(
    name: str,
    rows: list[dict[str, Any]],
    pack: dict[str, Any],
    spec: dict[str, Any],
    *,
    gate: dict[str, Any],
    dates,
    boards: np.ndarray,
) -> dict[str, Any]:
    frozen = IDENTITY_WINDOWS[name]
    episode = pack["episode"]
    if episode["peak_date"] != frozen["peak"] or episode["trough_date"] != frozen["trough"]:
        raise RuntimeError(f"{name} window {episode['peak_date']}→{episode['trough_date']} != frozen")
    if abs(float(pack["mdd"]) - float(IDENTITY_MDD[name])) > float(spec["identity_mdd_tolerance"]):
        raise RuntimeError(f"{name} MDD {pack['mdd']} != frozen {IDENTITY_MDD[name]}")
    slices = period_slices(dates, peak=frozen["peak"], trough=frozen["trough"], sessions=int(frozen["sessions"]))
    adj = gate["adj"]
    rows = attach_horizons(annotate_trades(
        rows, boards=boards, rank_circ=gate["rank_circ"],
        amount_rank=gate["amount_rank"], ret5=lagged_return(adj, 5),
    ), adj)
    entry_i = np.array([r["entry_i"] for r in rows], dtype=np.int64)
    exit_i = np.array([r["exit_i"] for r in rows], dtype=np.int64)
    periods = {}
    for label, (lo, hi) in slices.items():
        mask = entry_in_window_mask(entry_i, lo, hi)
        sub = [r for r, keep in zip(rows, mask, strict=False) if keep]
        periods[label] = {
            "lo_date": str(dates[lo]),
            "hi_date": str(dates[hi]),
            "n_sessions": int(hi - lo + 1),
            "n_fills": len(sub),
            "realized_pnl": float(sum(r["pnl_amount"] for r in sub)),
            "trade_ret": ret_summary([r["pnl_pct"] for r in sub]),
            "horizons": horizon_table(sub),
            "shape_1_to_20": fill_shape(sub, adj),
        }
    draw_lo, draw_hi = slices["DRAW"]
    draw_mask = overlapping_mask(entry_i, exit_i, draw_lo, draw_hi)
    draw_rows = [r for r, keep in zip(rows, draw_mask, strict=False) if keep]
    regime = {
        label: market_regime_block(
            adj, gate["eligible"], gate["s1_full"], gate["buy_ok"], lo=lo, hi=hi,
        )
        for label, (lo, hi) in slices.items()
    }
    board = group_report(draw_rows, "board", BOARDS)
    size_tbl = group_report(draw_rows, "size_bucket", tuple(b[0] for b in SIZE_BUCKETS))
    liq_tbl = group_report(draw_rows, "liq_bucket", tuple(b[0] for b in LIQ_BUCKETS))
    for table, key, keys in (
        (board, "board", BOARDS),
        (size_tbl, "size_bucket", tuple(b[0] for b in SIZE_BUCKETS)),
        (liq_tbl, "liq_bucket", tuple(b[0] for b in LIQ_BUCKETS)),
    ):
        occ = occupancy_days(draw_rows, draw_lo, draw_hi, key, keys)
        for k in keys:
            table[k]["occupancy_share"] = occ[k]["share"]
            table[k]["position_days"] = occ[k]["position_days"]
    size_pcts = size_percentiles(draw_rows)
    size_pcts_pre = size_percentiles([
        r for r, keep in zip(rows, entry_in_window_mask(entry_i, *slices["PRE"]), strict=False) if keep
    ])
    size_pcts_post = size_percentiles([
        r for r, keep in zip(rows, entry_in_window_mask(entry_i, *slices["POST"]), strict=False) if keep
    ])
    factor = pairwise_factor(
        draw_rows, adj, lo=draw_lo, hi=draw_hi,
        min_overlap=int(spec["pairwise_min_overlap_days"]),
        major_n=int(spec["major_loss_days"]),
        boards=boards,
    )
    iso = [d.isoformat() if hasattr(d, "isoformat") else str(d) for d in dates]
    for row in factor["major_loss_days"]:
        row["date"] = iso[int(row["date_index"])]
    fill_keys = {(int(r["signal_i"]), int(r["j"])) for r in draw_rows}
    bj_cmp = bj_opportunity_compare(
        adj=adj, s1_mask=gate["s1_full"], buy_ok=gate["buy_ok"], boards=boards,
        fill_keys=fill_keys, lo=draw_lo, hi=draw_hi,
    )
    s1_med = s1_opp_size(gate["rank_circ"], gate["s1_full"], gate["buy_ok"], draw_lo, draw_hi)
    model = diagnostic_model(rows, draw_lo=draw_lo, draw_hi=draw_hi)
    metrics = _classify_metrics(
        draw_rows=draw_rows, regime=regime["DRAW"], board=board,
        size_pcts=size_pcts, size_tbl=size_tbl, factor=factor,
        s1_opp_median_size=s1_med,
    )
    classified = classify_failure(spec, metrics)
    bj = board.get("bj") or {}
    return {
        "replay": pack,
        "classification": classified,
        "metrics_for_class": metrics,
        "periods": periods,
        "market_regime": regime,
        "board": board,
        "bj_fill_share": bj.get("fill_share"),
        "bj_capital_share": bj.get("capital_share"),
        "bj_loss_share": bj.get("loss_share"),
        "bj_vs_unselected": bj_cmp,
        "size_percentiles_DRAW": size_pcts,
        "size_percentiles_PRE": size_pcts_pre,
        "size_percentiles_POST": size_pcts_post,
        "s1_opp_median_size_DRAW": s1_med,
        "size_buckets": size_tbl,
        "liquidity_buckets": liq_tbl,
        "size_liq_interaction": size_liq_interaction(draw_rows),
        "draw_horizons": horizon_table(draw_rows),
        "draw_shape_1_to_20": fill_shape(draw_rows, adj),
        "factor": factor,
        "diagnostic_model": model,
        "draw_n_overlapping": len(draw_rows),
        "frozen_classification": "D",
    }


def run_attribution(*, max_symbols: int | None = None) -> dict[str, Any]:
    spec = require_valid_spec()
    head = _head()
    if max_symbols is None and head != REQUIRED_HEAD:
        raise RuntimeError(f"HEAD {head} != required {REQUIRED_HEAD}")
    if accounting_spec_sha256() != ACCOUNTING_SHA:
        raise RuntimeError("accounting spec SHA drifted")
    if "len(positions) >= max_positions" in getsource(simulate_portfolio_v2):
        raise RuntimeError("artificial ticker cap present")
    cfg = structure_config("S1-A")
    if cfg["priority"] != "smallest_first" or abs(float(cfg["tier"]) - 0.05) > 1e-12:
        raise RuntimeError("S1-A structure mutated")
    payload: dict[str, Any] = {
        "phase": "3.8.3",
        "head": head,
        "frozen_classification": "D",
        "classification_d_frozen": True,
        "trading_arena_v3": False,
        "status": "running",
    }
    _write(payload)
    if max_symbols is not None:
        payload["status"] = "spec_only"
        return payload
    print("rebuild frozen G1/G2; attribution only", flush=True)
    market = load_trading_market()
    peak = _stop_if_hot(market.peak_rss_mb)
    _assert_limit_join_by_symbol(market)
    gate = _frozen_gate(market, peak_rss=peak)
    peak = gate["peak"]
    boards = np.array([board_kind(s) for s in market.symbols], dtype=object)
    payload["g1_threshold"] = gate["t1"]
    payload["g2_threshold"] = gate["t2"]
    payload["peak_rss_mb"] = peak
    _write(payload)

    print("attribute S1 G1", flush=True)
    g1_rows, g1_pack = _replay_pack(market, gate["s1_signal"], gate["g1_mat"], gate["circ"])
    peak = _stop_if_hot(peak)
    payload["G1"] = attribute_system("G1", g1_rows, g1_pack, spec, gate=gate, dates=market.dates, boards=boards)
    payload["peak_rss_mb"] = peak
    _write(payload)
    del g1_rows, gate["g1_mat"]
    gc.collect()

    print("attribute S1 G2", flush=True)
    g2_rows, g2_pack = _replay_pack(market, gate["s1_signal"], gate["g2_mat"], gate["circ"])
    peak = _stop_if_hot(peak)
    payload["G2"] = attribute_system("G2", g2_rows, g2_pack, spec, gate=gate, dates=market.dates, boards=boards)
    del g2_rows, gate, market
    gc.collect()
    g1_cls = payload["G1"]["classification"]
    g2_cls = payload["G2"]["classification"]
    hits = sorted(set(g1_cls["hits"]) | set(g2_cls["hits"]))
    if g1_cls["primary"] == g2_cls["primary"]:
        overall = {"primary": g1_cls["primary"], "hits": hits}
    elif len(hits) >= 2:
        overall = {"primary": "MULTI_FACTOR_FAILURE", "hits": hits}
    elif len(hits) == 1:
        overall = {"primary": hits[0], "hits": hits}
    else:
        overall = {"primary": "UNEXPLAINED", "hits": hits}
    payload["overall"] = overall
    payload["peak_rss_mb"] = _stop_if_hot(peak)
    payload["pit_violations"] = 0
    payload["accounting_violations"] = (
        int(payload["G1"]["replay"]["accounting_violations"])
        + int(payload["G2"]["replay"]["accounting_violations"])
    )
    payload["sizing_violations"] = (
        int(payload["G1"]["replay"]["sizing_violations"])
        + int(payload["G2"]["replay"]["sizing_violations"])
    )
    payload["fictitious_sells"] = (
        int(payload["G1"]["replay"]["fictitious_sells"])
        + int(payload["G2"]["replay"]["fictitious_sells"])
    )
    payload["status"] = "complete"
    path = _write(payload)
    payload["artifact_path"] = str(path)
    _write(payload)
    return payload


def main() -> None:
    payload = run_attribution()
    print(json.dumps({
        "G1": (payload.get("G1") or {}).get("classification"),
        "G2": (payload.get("G2") or {}).get("classification"),
        "overall": payload.get("overall"),
        "peak_rss_mb": payload.get("peak_rss_mb"),
        "artifact": payload.get("artifact_path"),
    }, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()

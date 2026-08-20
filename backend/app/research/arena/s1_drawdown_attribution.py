"""Phase 3.8.2 S1 TRADABLE_NAV drawdown attribution. Forensic only. No strategy change."""
from __future__ import annotations

import gc
import json
import subprocess
from datetime import date
from inspect import getsource
from pathlib import Path
from typing import Any

import numpy as np

from app.research.arena.delisting_accounting_spec import spec_sha256 as accounting_spec_sha256
from app.research.arena.exitability_features import build_opportunity_features, load_extra_basic
from app.research.arena.exitability_labels import collect_fill_eligible, label_opportunities
from app.research.arena.exitability_models import design_matrix, fit_l2_logistic
from app.research.arena.exitability_run import _assert_limit_join_by_symbol
from app.research.arena.exitability_session import buy_allowed, sell_reason_codes, session_flags
from app.research.arena.exitability_spec import FORBIDDEN_PREDICTORS
from app.research.arena.exitability_tail_gate_run import _score, _slice_rows
from app.research.arena.exitability_tail_gate_spec import GATE_FEATURES
from app.research.arena.exitability_tail_gate_spec import (
    require_valid_spec as require_gate_spec,
)
from app.research.arena.s1_drawdown_attribution_spec import (
    ACCOUNTING_SHA,
    REQUIRED_HEAD,
    classify_drawdown_source,
    require_valid_spec,
)
from app.research.arena.s1_lifecycle_accounting_replay import _replay_s1, _stop_if_hot
from app.research.arena.selection_engines import build_engine_masks, prepare_features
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

AUDIT = "s1_drawdown_attribution_v1"
FROZEN_REPLAY = "s1_lifecycle_accounting_replay_v1"
FORWARD_START = date(2022, 1, 1)


def _head() -> str:
    root = Path(__file__).resolve().parents[4]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def episode_from_curve(curve: list[dict[str, Any]], *, key: str = "tradable_nav") -> dict[str, Any]:
    if len(curve) < 2:
        raise ValueError("curve too short")
    values = np.array([float(row[key]) for row in curve], dtype=np.float64)
    dates = [str(row["date"]) for row in curve]
    mdd, trough_i = max_drawdown(values)
    peak_level = float(np.maximum.accumulate(values)[trough_i])
    matches = np.flatnonzero(np.abs(values[: trough_i + 1] - peak_level) <= 1e-6)
    peak_i = int(matches[-1]) if matches.size else 0
    recovery = None
    for j in range(trough_i + 1, values.size):
        if values[j] >= peak_level - 1e-9:
            recovery = dates[j]
            break
    nav_drop = peak_level - float(values[trough_i])
    return {
        "peak_index": peak_i,
        "trough_index": int(trough_i),
        "peak_date": dates[peak_i],
        "trough_date": dates[trough_i],
        "peak_nav": peak_level,
        "trough_nav": float(values[trough_i]),
        "mdd": float(mdd),
        "nav_drop": float(nav_drop),
        "duration_sessions": int(trough_i - peak_i),
        "recovery_date": recovery,
        "recovered": recovery is not None,
    }


def window_speed(curve: list[dict[str, Any]], episode: dict[str, Any], *, key: str = "tradable_nav") -> dict[str, Any]:
    values = np.array([float(row[key]) for row in curve], dtype=np.float64)
    peak_i = int(episode["peak_index"])
    trough_i = int(episode["trough_index"])
    nav_drop = float(episode["nav_drop"])
    out: dict[str, Any] = {}
    for horizon in (1, 5, 20):
        worst = 0.0
        worst_start = None
        worst_end = None
        for i in range(peak_i, trough_i + 1):
            j = min(i + horizon, trough_i)
            drop = float(values[i] - values[j])
            if drop > worst:
                worst = drop
                worst_start = str(curve[i]["date"])
                worst_end = str(curve[j]["date"])
        share = (worst / nav_drop) if nav_drop > 1e-12 else None
        out[f"max_{horizon}d_drop"] = worst
        out[f"max_{horizon}d_share_of_mdd"] = share
        out[f"max_{horizon}d_start"] = worst_start
        out[f"max_{horizon}d_end"] = worst_end
    return out


def year_path(curve: list[dict[str, Any]], episode: dict[str, Any], *, key: str = "tradable_nav") -> list[dict[str, Any]]:
    peak_i = int(episode["peak_index"])
    trough_i = int(episode["trough_index"])
    window = curve[peak_i: trough_i + 1]
    by_year: dict[int, list[dict[str, Any]]] = {}
    for row in window:
        by_year.setdefault(int(str(row["date"])[:4]), []).append(row)
    out = []
    for year in sorted(by_year):
        rows = by_year[year]
        start = float(rows[0][key])
        end = float(rows[-1][key])
        out.append({
            "year": year,
            "start_nav": start,
            "end_nav": end,
            "delta": end - start,
            "share_of_nav_drop": ((start - end) / episode["nav_drop"]) if episode["nav_drop"] > 1e-12 else None,
        })
    return out


def accounting_split(peak_row: dict[str, Any], trough_row: dict[str, Any]) -> dict[str, Any]:
    def _marks(row: dict[str, Any]) -> float:
        return (
            float(row.get("tradable_mark_value") or 0.0)
            + float(row.get("temporary_untradable_mark_value") or 0.0)
            + float(row.get("delisting_process_mark_value") or 0.0)
        )

    cash_delta = float(trough_row["cash"]) - float(peak_row["cash"])
    mark_delta = _marks(trough_row) - _marks(peak_row)
    nav_delta = float(trough_row["tradable_nav"]) - float(peak_row["tradable_nav"])
    residual_peak = float(peak_row.get("unpriced_residual_last_mark") or 0.0)
    residual_trough = float(trough_row.get("unpriced_residual_last_mark") or 0.0)
    leak = abs(
        float(peak_row["tradable_nav"]) - float(peak_row["cash"]) - _marks(peak_row)
    ) > 1.0 or abs(
        float(trough_row["tradable_nav"]) - float(trough_row["cash"]) - _marks(trough_row)
    ) > 1.0
    drop = -nav_delta
    return {
        "cash_peak": float(peak_row["cash"]),
        "cash_trough": float(trough_row["cash"]),
        "cash_delta": cash_delta,
        "mark_peak": _marks(peak_row),
        "mark_trough": _marks(trough_row),
        "mark_delta": mark_delta,
        "nav_delta": nav_delta,
        "cash_share_of_drop": (-cash_delta / drop) if drop > 1e-12 else None,
        "mark_share_of_drop": (-mark_delta / drop) if drop > 1e-12 else None,
        "residual_peak": residual_peak,
        "residual_trough": residual_trough,
        "residual_in_tradable": leak,
        "exposure_peak": float(peak_row.get("tradable_exposure") or 0.0),
        "exposure_trough": float(trough_row.get("tradable_exposure") or 0.0),
        "n_unpriced_peak": int(peak_row.get("unpriced_asset_count") or peak_row.get("n_unpriced") or 0),
        "n_unpriced_trough": int(trough_row.get("unpriced_asset_count") or trough_row.get("n_unpriced") or 0),
        "blocked_sells_peak": int(peak_row.get("blocked_sells") or peak_row.get("n_blocked") or 0),
        "blocked_sells_trough": int(trough_row.get("blocked_sells") or trough_row.get("n_blocked") or 0),
    }


class SnapTrace:
    """Keep holdings only on peak/trough. No full tape."""

    def __init__(self, dates: set[str]) -> None:
        self.dates = dates
        self.snaps: dict[str, dict[str, Any]] = {}

    def __call__(self, event: dict[str, Any]) -> None:
        if event.get("event") != "eod":
            return
        day = str(event["date"])
        if day not in self.dates:
            return
        held = []
        blocked_mv = 0.0
        for pos in event.get("positions") or []:
            mv = float(pos.get("market_value") or 0.0)
            state = str(pos.get("lifecycle") or "")
            held.append({
                "symbol": pos["symbol"],
                "shares": float(pos.get("shares") or 0.0),
                "entry_date": pos.get("entry_date"),
                "entry_value": float(pos.get("entry_value") or 0.0),
                "mark": float(pos.get("mark") or 0.0),
                "market_value": mv,
                "blocked": bool(pos.get("blocked")),
                "lifecycle": state,
            })
            if pos.get("blocked"):
                blocked_mv += mv
        self.snaps[day] = {
            "date": day,
            "cash": float(event["cash"]),
            "tradable_nav": float(event["tradable_nav"]),
            "tradable_mark_value": float(event.get("tradable_mark_value") or 0.0),
            "temporary_untradable_mark_value": float(event.get("temporary_untradable_mark_value") or 0.0),
            "delisting_process_mark_value": float(event.get("delisting_process_mark_value") or 0.0),
            "unpriced_residual_last_mark": float(event.get("unpriced_residual_last_mark") or 0.0),
            "tradable_exposure": float(event.get("tradable_exposure") or 0.0),
            "n_unpriced": int(event.get("n_unpriced") or 0),
            "blocked_mv": blocked_mv,
            "positions": held,
        }


def name_contributions(
    peak_snap: dict[str, Any] | None,
    trough_snap: dict[str, Any] | None,
    nav_drop: float,
) -> dict[str, Any]:
    peak_book = {
        str(p["symbol"]): float(p["market_value"])
        for p in (peak_snap or {}).get("positions") or []
        if str(p.get("lifecycle") or "") != "POST_DELIST_UNPRICED_ASSET"
    }
    trough_book = {
        str(p["symbol"]): float(p["market_value"])
        for p in (trough_snap or {}).get("positions") or []
        if str(p.get("lifecycle") or "") != "POST_DELIST_UNPRICED_ASSET"
    }
    names = sorted(set(peak_book) | set(trough_book))
    rows = []
    for symbol in names:
        peak_mv = peak_book.get(symbol, 0.0)
        trough_mv = trough_book.get(symbol, 0.0)
        loss = peak_mv - trough_mv
        rows.append({
            "symbol": symbol,
            "peak_mv": peak_mv,
            "trough_mv": trough_mv,
            "loss": loss,
            "share_of_nav_drop": (loss / nav_drop) if nav_drop > 1e-12 else None,
        })
    rows.sort(key=lambda r: -float(r["loss"]))
    positive = [r for r in rows if float(r["loss"]) > 0]
    top1 = float(positive[0]["loss"]) if positive else 0.0
    top5 = float(sum(r["loss"] for r in positive[:5]))
    blocked_mv = float((trough_snap or {}).get("blocked_mv") or 0.0)
    mark_trough = float((trough_snap or {}).get("tradable_mark_value") or 0.0)
    mark_trough += float((trough_snap or {}).get("temporary_untradable_mark_value") or 0.0)
    mark_trough += float((trough_snap or {}).get("delisting_process_mark_value") or 0.0)
    return {
        "n_names": len(names),
        "n_peak": len(peak_book),
        "n_trough": len(trough_book),
        "single_name_share": (top1 / nav_drop) if nav_drop > 1e-12 else None,
        "top5_share": (top5 / nav_drop) if nav_drop > 1e-12 else None,
        "blocked_mark_share": (blocked_mv / mark_trough) if mark_trough > 1e-12 else 0.0,
        "top_losers": rows[:10],
    }


def _compact_trades(trades, *, peak: str, trough: str) -> dict[str, Any]:
    window = []
    for trade in trades:
        entry = str(trade.entry_date)
        exit_d = str(trade.exit_date)
        if exit_d < peak or entry > trough:
            continue
        window.append({
            "symbol": trade.symbol,
            "entry_date": entry,
            "exit_date": exit_d,
            "pnl_amount": float(trade.pnl_amount),
            "pnl_pct": float(trade.pnl_pct),
            "entry_value": float(trade.entry_value or 0.0),
            "exit_reason": str(trade.exit_reason),
            "blocked_exit_days": int(trade.blocked_exit_days or 0),
        })
    losses = sorted(window, key=lambda r: r["pnl_amount"])
    realized = float(sum(r["pnl_amount"] for r in window))
    blocked = int(sum(1 for r in window if r["blocked_exit_days"] > 0))
    return {
        "n_trades_overlapping_window": len(window),
        "realized_pnl_overlapping": realized,
        "n_with_blocked_exit": blocked,
        "worst_realized": losses[:10],
    }


def _write(payload: dict[str, Any]) -> Path:
    return ResearchCache.default().write_audit(AUDIT, payload)


def _curve_analysis(pack: dict[str, Any], spec: dict[str, Any], name: str) -> dict[str, Any]:
    curve = pack["curve"]
    episode = episode_from_curve(curve)
    frozen = float(spec["identity_mdd"][name])
    if abs(float(episode["mdd"]) - frozen) > float(spec["identity_mdd_tolerance"]):
        raise RuntimeError(f"{name} curve MDD {episode['mdd']} != frozen {frozen}")
    peak_row = curve[int(episode["peak_index"])]
    trough_row = curve[int(episode["trough_index"])]
    split = accounting_split(peak_row, trough_row)
    speed = window_speed(curve, episode)
    years = year_path(curve, episode)
    return {
        "episode": episode,
        "accounting_split": split,
        "speed": speed,
        "year_path": years,
        "peak_row": {k: peak_row.get(k) for k in (
            "date", "cash", "tradable_nav", "reference_nav", "tradable_mark_value",
            "temporary_untradable_mark_value", "delisting_process_mark_value",
            "unpriced_residual_last_mark", "tradable_exposure", "unpriced_asset_count",
            "blocked_sells",
        )},
        "trough_row": {k: trough_row.get(k) for k in (
            "date", "cash", "tradable_nav", "reference_nav", "tradable_mark_value",
            "temporary_untradable_mark_value", "delisting_process_mark_value",
            "unpriced_residual_last_mark", "tradable_exposure", "unpriced_asset_count",
            "blocked_sells",
        )},
    }


def _build_gate_and_signal(market, *, peak_rss: float):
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
    s1_signal = masks["S1"].copy()
    s1_signal[:fwd_i] = False
    gate_spec = require_gate_spec()
    t1 = float(gate_spec["gates"]["G1"]["threshold"])
    t2 = float(gate_spec["gates"]["G2"]["threshold"])
    s9_i, s9_j = collect_fill_eligible(masks["S9"], buy_ok)
    s1_i, s1_j = collect_fill_eligible(masks["S1"], buy_ok)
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
    return s1_signal, feat.circ_mv, g1_mat, g2_mat, t1, t2, _stop_if_hot(peak_rss)


def _attribute_system(name: str, pack: dict[str, Any], spec: dict[str, Any], *, result, snap: SnapTrace) -> dict[str, Any]:
    analysis = _curve_analysis(pack, spec, name)
    episode = analysis["episode"]
    peak_snap = snap.snaps.get(episode["peak_date"])
    trough_snap = snap.snaps.get(episode["trough_date"])
    names = name_contributions(peak_snap, trough_snap, float(episode["nav_drop"]))
    trades = _compact_trades(result.trades, peak=episode["peak_date"], trough=episode["trough_date"])
    replay_mdd, _ = max_drawdown(np.array([float(r["tradable_nav"]) for r in result.equity_curve if str(r["date"]) >= FORWARD_START.isoformat()]))
    if abs(float(replay_mdd) - float(episode["mdd"])) > 1e-6:
        raise RuntimeError(f"{name} replay MDD {replay_mdd} != curve {episode['mdd']}")
    source = classify_drawdown_source(
        spec,
        residual_in_tradable=bool(analysis["accounting_split"]["residual_in_tradable"]),
        blocked_mark_share=names["blocked_mark_share"],
        single_name_share=names["single_name_share"],
        top5_share=names["top5_share"],
        drop_20d_share=analysis["speed"]["max_20d_share_of_mdd"],
        duration_sessions=int(episode["duration_sessions"]),
    )
    return {
        **analysis,
        "names": names,
        "window_trades": trades,
        "source": source,
        "replay_mdd": float(replay_mdd),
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
    frozen_path = ResearchCache.default().root / "audit" / f"{FROZEN_REPLAY}.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if frozen.get("classification") != "D":
        raise RuntimeError("Phase 3.8.1 classification D is no longer frozen in artifact")
    payload: dict[str, Any] = {
        "phase": "3.8.2",
        "head": head,
        "frozen_classification": "D",
        "classification_d_frozen": True,
        "accounting_semantic": "DELISTING_ACCOUNTING_V1",
        "accounting_spec_sha256": ACCOUNTING_SHA,
        "trading_arena_v3": False,
        "status": "running",
        "G1": _curve_analysis(frozen["G1"], spec, "G1"),
        "G2": _curve_analysis(frozen["G2"], spec, "G2"),
    }
    _write(payload)
    if max_symbols is not None:
        payload["status"] = "curve_only"
        return payload
    print("rebuild frozen G1/G2; thresholds stay pinned", flush=True)
    market = load_trading_market()
    peak = _stop_if_hot(market.peak_rss_mb)
    _assert_limit_join_by_symbol(market)
    s1_signal, circ, g1_mat, g2_mat, t1, t2, peak = _build_gate_and_signal(market, peak_rss=peak)
    payload["g1_threshold"] = t1
    payload["g2_threshold"] = t2
    payload["peak_rss_mb"] = peak
    _write(payload)

    dates_g1 = {payload["G1"]["episode"]["peak_date"], payload["G1"]["episode"]["trough_date"]}
    print("attribute S1 G1", flush=True)
    g1_snap = SnapTrace(dates_g1)
    g1_result = _replay_s1(market, s1_signal, gate_reject=g1_mat, circ=circ, audit_hook=g1_snap)
    peak = _stop_if_hot(peak)
    payload["G1"] = _attribute_system("G1", frozen["G1"], spec, result=g1_result, snap=g1_snap)
    payload["peak_rss_mb"] = peak
    _write(payload)
    del g1_result, g1_snap, g1_mat
    gc.collect()

    dates_g2 = {payload["G2"]["episode"]["peak_date"], payload["G2"]["episode"]["trough_date"]}
    print("attribute S1 G2", flush=True)
    g2_snap = SnapTrace(dates_g2)
    g2_result = _replay_s1(market, s1_signal, gate_reject=g2_mat, circ=circ, audit_hook=g2_snap)
    peak = _stop_if_hot(peak)
    payload["G2"] = _attribute_system("G2", frozen["G2"], spec, result=g2_result, snap=g2_snap)
    del g2_result, g2_snap, g2_mat, s1_signal, circ, market
    gc.collect()
    payload["peak_rss_mb"] = _stop_if_hot(peak)
    payload["status"] = "complete"
    path = _write(payload)
    payload["artifact_path"] = str(path)
    _write(payload)
    return payload


def main() -> None:
    payload = run_attribution()
    print(json.dumps({
        "G1_source": payload["G1"].get("source"),
        "G2_source": payload["G2"].get("source"),
        "G1_episode": payload["G1"].get("episode"),
        "G2_episode": payload["G2"].get("episode"),
        "peak_rss_mb": payload.get("peak_rss_mb"),
        "artifact": payload.get("artifact_path"),
    }, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()

"""Phase 3.8.5 S1 size x board x liquidity orthogonal study. Labels only."""
from __future__ import annotations

import gc
import json
import subprocess
from inspect import getsource
from pathlib import Path
from typing import Any

import numpy as np

from app.price_limits import board_kind
from app.research.arena.exitability_features import load_extra_basic
from app.research.arena.exitability_run import _assert_limit_join_by_symbol
from app.research.arena.s1_edge_location import (
    _frozen_scores,
    daily_ew_forward,
    take_amount_rank,
    take_forward,
)
from app.research.arena.s1_edge_location_spec import size_bucket
from app.research.arena.s1_lifecycle_accounting_replay import _stop_if_hot
from app.research.arena.s1_size_board_liquidity_orthogonal_spec import (
    BOARD_GROUPS,
    BUCKET_IDS,
    G1_THRESHOLD,
    LIQ_IDS,
    MIN_YEAR_N,
    REQUIRED_HEAD,
    S1_SIGNALS_FROZEN,
    WINDOWS,
    board_group,
    cell_status,
    classify_orthogonal,
    require_valid_spec,
    robustness_class,
    ternary_from_tally,
)
from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.selection_metrics import cohort_mask
from app.research.arena.trading_market import load_trading_market
from app.research.arena.trading_portfolio_v2 import simulate_portfolio_v2
from app.research.arena.trading_run import _adj
from app.research.arena.trading_spec_v2 import S9_SIGNALS_FROZEN, structure_config
from app.research.tushare.cache import ResearchCache

AUDIT = "s1_size_board_liquidity_orthogonal_v1"
YEARS = tuple(range(2017, 2027))
MAJOR_CELLS = (
    ("B1", "BJ", "L1"),
    ("B1", "NON_BJ", "L1"),
    ("B3", "NON_BJ", "L1"),
    ("B4", "NON_BJ", "L1"),
    ("B1", "BJ", "L4"),
    ("B1", "NON_BJ", "L4"),
    ("B2", "BJ", "L1"),
    ("B2", "NON_BJ", "L1"),
)


def _head() -> str:
    root = Path(__file__).resolve().parents[4]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _write(payload: dict[str, Any]) -> Path:
    return ResearchCache.default().write_audit(AUDIT, payload)


def _mean(values: np.ndarray) -> float | None:
    arr = values[np.isfinite(values)]
    if arr.size == 0:
        return None
    return float(arr.mean())


def _median(values: np.ndarray) -> float | None:
    arr = values[np.isfinite(values)]
    if arr.size == 0:
        return None
    return float(np.median(arr))


def _pct(values: np.ndarray, q: float) -> float | None:
    arr = values[np.isfinite(values)]
    if arr.size == 0:
        return None
    return float(np.percentile(arr, q))


def _rate(values: np.ndarray, pred) -> float | None:
    arr = values[np.isfinite(values)]
    if arr.size == 0:
        return None
    return float(np.mean(pred(arr)))


def _trim_mean(values: np.ndarray, p: float = 5.0) -> float | None:
    arr = values[np.isfinite(values)]
    if arr.size < 20:
        return None
    lo = np.percentile(arr, p)
    hi = np.percentile(arr, 100.0 - p)
    mid = arr[(arr > lo) & (arr < hi)]
    if mid.size == 0:
        return None
    return float(mid.mean())


def _mean_ex_top(values: np.ndarray, p: float) -> float | None:
    arr = values[np.isfinite(values)]
    if arr.size < 20:
        return None
    hi = np.percentile(arr, 100.0 - p)
    kept = arr[arr < hi]
    if kept.size == 0:
        return None
    return float(kept.mean())


def liq_labels(pct: np.ndarray) -> np.ndarray:
    out = np.empty(pct.size, dtype=object)
    out[:] = None
    finite = np.isfinite(pct)
    out[finite & (pct < 0.25)] = "L1"
    out[finite & (pct >= 0.25) & (pct < 0.50)] = "L2"
    out[finite & (pct >= 0.50) & (pct < 0.75)] = "L3"
    out[finite & (pct >= 0.75) & (pct <= 1.0 + 1e-12)] = "L4"
    return out


def assign_cell(size: str | None, board: str | None, liq: str | None) -> str | None:
    if size is None or board is None or liq is None:
        return None
    return f"{size}|{board}|{liq}"


def ols_hc1(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    n, k = x.shape
    xtx = x.T @ x
    try:
        xtx_inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        xtx_inv = np.linalg.pinv(xtx)
    beta = xtx_inv @ (x.T @ y)
    resid = y - x @ beta
    scale = n / max(n - k, 1)
    meat = x.T @ (x * (resid * resid * scale)[:, None])
    var = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.clip(np.diag(var), 0.0, None))
    tstat = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    return {"n": int(n), "k": int(k), "beta": beta, "se": se, "t": tstat}


def reference_weights(keys: list[tuple[str, ...]], mask: np.ndarray, cols: list[np.ndarray]) -> dict[str, float]:
    n = int(mask.sum())
    out: dict[str, float] = {}
    if n == 0:
        return { "|".join(k): 0.0 for k in keys }
    for key in keys:
        sub = mask
        for col, name in zip(cols, key, strict=True):
            sub = sub & (col == name)
        out["|".join(key)] = float(int(sub.sum()) / n)
    return out


def standardize_means(
    weights: dict[str, float],
    cell_means: dict[str, float | None],
) -> dict[str, Any]:
    num = 0.0
    den = 0.0
    used: list[str] = []
    skipped: list[str] = []
    for key, weight in weights.items():
        mean = cell_means.get(key)
        if mean is None or not np.isfinite(mean) or weight <= 0:
            skipped.append(key)
            continue
        num += weight * float(mean)
        den += weight
        used.append(key)
    return {
        "mean": None if den <= 0 else float(num / den),
        "coverage": float(den),
        "used": used,
        "skipped": skipped,
    }


def right_tail_block(ret: np.ndarray) -> dict[str, Any]:
    arr = ret[np.isfinite(ret)]
    if arr.size < 20:
        return {"n": int(arr.size), "insufficient": True, "flag": None}
    raw = float(arr.mean())
    ex1 = _mean_ex_top(arr, 1.0)
    ex5 = _mean_ex_top(arr, 5.0)
    pos = arr[arr > 0]
    pos_sum = float(pos.sum()) if pos.size else 0.0
    top1 = np.percentile(arr, 99)
    top5 = np.percentile(arr, 95)
    c1 = arr[(arr >= top1) & (arr > 0)]
    c5 = arr[(arr >= top5) & (arr > 0)]
    flag = None
    if raw > 0 and ex5 is not None and ex5 <= 0:
        flag = "RIGHT_TAIL_DEPENDENT"
    return {
        "n": int(arr.size),
        "insufficient": False,
        "raw_mean": raw,
        "mean_ex_top1": ex1,
        "mean_ex_top5": ex5,
        "median": float(np.median(arr)),
        "top1_pos_pnl_share": None if pos_sum <= 0 else float(c1.sum() / pos_sum),
        "top5_pos_pnl_share": None if pos_sum <= 0 else float(c5.sum() / pos_sum),
        "flag": flag,
    }


def slice_block(mask: np.ndarray, pack: dict[str, Any], *, extra: bool = False) -> dict[str, Any]:
    n = int(mask.sum())
    nov = mask & pack["keep20"]
    n_nov = int(nov.sum())
    status = cell_status(n, n_nov)
    r5 = pack["ret5"][mask]
    r20 = pack["ret20"][mask]
    ex20 = pack["ex20"][mask]
    r20n = pack["ret20"][nov]
    ex20n = pack["ex20"][nov]
    out: dict[str, Any] = {
        "status": status,
        "n": n,
        "n_nonoverlap": n_nov,
        "unique_symbols": 0 if n == 0 else int(np.unique(pack["j"][mask]).size),
        "mean5": _mean(r5),
        "mean20": _mean(r20),
        "median20": _median(r20),
        "win20": _rate(r20, lambda x: x > 0),
        "nov_mean20": _mean(r20n),
        "nov_median20": _median(r20n),
        "nov_win20": _rate(r20n, lambda x: x > 0),
        "excess20": _mean(ex20),
        "nov_excess20": _mean(ex20n),
        "p_ge_20": _rate(r20, lambda x: x >= 0.20),
        "p_le_m20": _rate(r20, lambda x: x <= -0.20),
        "trimmed_mean20": _trim_mean(r20),
    }
    if extra:
        out["p_ge_50"] = _rate(r20, lambda x: x >= 0.50)
        out["p95"] = _pct(r20, 95)
        out["p99"] = _pct(r20, 99)
    return out


def _ok(block: dict[str, Any] | None) -> bool:
    return bool(block) and block.get("status") == "OK"


def _minus(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return float(a - b)


def _sign(value: float | None, gap: float) -> int | None:
    if value is None:
        return None
    if abs(value) < gap:
        return 0
    return 1 if value > 0 else -1


def _fail(block: dict[str, Any] | None) -> bool | None:
    if not _ok(block):
        return None
    mean = block.get("mean20")
    if mean is None:
        return None
    return float(mean) < 0.0


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and (obj != obj or obj in {float("inf"), float("-inf")}):
        return None
    return obj


def _coef_rows(names: list[str], fit: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for i, name in enumerate(names):
        rows.append({
            "name": name,
            "coef": float(fit["beta"][i]),
            "se": float(fit["se"][i]),
            "t": None if not np.isfinite(fit["t"][i]) else float(fit["t"][i]),
        })
    return rows


def _draw_one_factor(flags: dict[str, Any]) -> dict[str, Any]:
    b1_l1_nonbj = flags.get("b1_l1_nonbj_fail")
    b1_l4_nonbj = flags.get("b1_l4_nonbj_fail")
    b34_l1 = flags.get("b3b4_l1_fail")
    bj_match = flags.get("bj_matched_fail")
    size_only = b1_l1_nonbj is True and b1_l4_nonbj is True and b34_l1 is False
    liq_only = b1_l1_nonbj is True and b34_l1 is True and b1_l4_nonbj is False
    bj_only = bj_match is True and b1_l1_nonbj is False and b1_l4_nonbj is False
    n = int(size_only) + int(liq_only) + int(bj_only)
    factor = None
    if size_only:
        factor = "size"
    elif liq_only:
        factor = "liquidity"
    elif bj_only:
        factor = "BJ"
    return {
        "yes": n == 1,
        "factor": factor,
        "size_only": size_only,
        "liquidity_only": liq_only,
        "bj_only": bj_only,
        "flags": flags,
    }


def run_study(*, max_symbols: int | None = None) -> dict[str, Any]:
    spec = require_valid_spec()
    head = _head()
    if max_symbols is None and head != REQUIRED_HEAD:
        raise RuntimeError(f"HEAD {head} != required {REQUIRED_HEAD}")
    cfg = structure_config("S1-A")
    if cfg["priority"] != "smallest_first" or abs(float(cfg["tier"]) - 0.05) > 1e-12:
        raise RuntimeError("S1-A structure mutated")
    if "len(positions) >= max_positions" in getsource(simulate_portfolio_v2):
        raise RuntimeError("artificial ticker cap present")
    payload: dict[str, Any] = {
        "phase": "3.8.5",
        "head": head,
        "classification_d_frozen": True,
        "trading_arena_v3": False,
        "portfolio_simulation": False,
        "status": "running",
    }
    _write(payload)
    if max_symbols is not None:
        payload["status"] = "spec_only"
        return payload
    print("load market; S1 opportunities only", flush=True)
    market = load_trading_market()
    peak = _stop_if_hot(market.peak_rss_mb)
    _assert_limit_join_by_symbol(market)
    raw = market.selection
    adj = _adj(raw.close, raw.adj)
    feat = prepare_features(
        adj_open=_adj(raw.open, raw.adj),
        adj_high=_adj(raw.high, raw.adj),
        adj_low=_adj(raw.low, raw.adj),
        adj_close=adj,
        volume=raw.volume.astype(np.float64),
        amount=raw.amount.astype(np.float64),
        circ_mv=raw.circ_mv.astype(np.float64),
        eligible=raw.eligible,
    )
    masks = build_engine_masks(feat)
    if int(masks["S1"].sum()) != S1_SIGNALS_FROZEN:
        raise RuntimeError(f"S1 count {int(masks['S1'].sum())} != {S1_SIGNALS_FROZEN}")
    s1 = masks["S1"]
    s9 = masks["S9"]
    if int(s9.sum()) != S9_SIGNALS_FROZEN:
        raise RuntimeError("S9 count drifted")
    s1_i, s1_j = np.nonzero(s1)
    s1_i = s1_i.astype(np.int32)
    s1_j = s1_j.astype(np.int32)
    size = feat.rank_circ[s1_i, s1_j]
    bucket = np.array(
        [size_bucket(float(v) if np.isfinite(v) else None) for v in size],
        dtype=object,
    )
    if np.any(bucket == None):  # noqa: E711
        n_miss = int((bucket == None).sum())  # noqa: E711
        raise RuntimeError(f"{n_miss} S1 signals outside frozen 0-10% buckets")
    dates_iso = np.array([d.isoformat() for d in market.dates], dtype=object)
    day = dates_iso[s1_i]
    years = np.array([int(x[:4]) for x in day], dtype=np.int32)
    boards = np.array([board_kind(market.symbols[int(j)]) for j in s1_j], dtype=object)
    bgroup = np.array([board_group(str(b)) for b in boards], dtype=object)
    later = raw.later_delisted[s1_j].astype(np.float64)
    print("forward labels", flush=True)
    ret5 = take_forward(adj, s1_i, s1_j, 5)
    ret20 = take_forward(adj, s1_i, s1_j, 20)
    ew20 = daily_ew_forward(adj, raw.eligible, 20)
    ex20 = ret20 - ew20[s1_i]
    n_days = len(market.dates)
    keep20 = cohort_mask(n_days, 20)[s1_i]
    print("PIT liquidity ranks", flush=True)
    amount_rank = take_amount_rank(raw.amount.astype(np.float64), raw.eligible, s1_i, s1_j)
    volume_rank = take_amount_rank(raw.volume.astype(np.float64), raw.eligible, s1_i, s1_j)
    extra = load_extra_basic(market)
    peak = _stop_if_hot(peak)
    to_rank = take_amount_rank(extra["turnover_rate"].astype(np.float64), raw.eligible, s1_i, s1_j)
    del extra, feat, masks
    gc.collect()
    liq = liq_labels(amount_rank)
    liq_to = liq_labels(to_rank)
    liq_vol = liq_labels(volume_rank)
    period_masks = {
        name: (day >= start) & (day <= end)
        for name, (start, end) in WINDOWS.items()
    }
    print("G1/L4 diagnostic scores; gate not applied", flush=True)
    l4_lab, g1_score, g1_rej, peak = _frozen_scores(market, s1_i, s1_j, s1, s9, peak=peak)
    if abs(G1_THRESHOLD - 0.026008710104439392) > 1e-15:
        raise RuntimeError("G1 threshold drifted")
    del market, adj, s1, s9, raw
    gc.collect()
    pack = {
        "j": s1_j,
        "ret5": ret5,
        "ret20": ret20,
        "ex20": ex20,
        "keep20": keep20,
    }
    full_mask = period_masks["FULL"]
    board_liq_keys = [(bg, lq) for bg in BOARD_GROUPS for lq in LIQ_IDS]
    size_board_keys = [(b, bg) for b in BUCKET_IDS for bg in BOARD_GROUPS]
    w_board_liq = reference_weights(board_liq_keys, full_mask, [bgroup, liq])
    w_size_board = reference_weights(size_board_keys, full_mask, [bucket, bgroup])
    if abs(sum(w_board_liq.values()) - 1.0) > 1e-9:
        raise RuntimeError("board x liquidity reference weights do not sum to 1")
    if abs(sum(w_size_board.values()) - 1.0) > 1e-9:
        raise RuntimeError("size x board reference weights do not sum to 1")

    def cell_mask(b: str | None, bg: str | None, lq: str | None, period: str) -> np.ndarray:
        m = period_masks[period]
        if b is not None:
            m = m & (bucket == b)
        if bg is not None:
            m = m & (bgroup == bg)
        if lq is not None:
            m = m & (liq == lq)
        return m

    def alt_mask(b: str, lq: str, labels: np.ndarray, period: str) -> np.ndarray:
        return period_masks[period] & (bucket == b) & (labels == lq)

    question_a: dict[str, Any] = {}
    for period in ("FULL", "DRAW", "POST"):
        question_a[period] = {}
        for b in BUCKET_IDS:
            rows = {}
            for lq in LIQ_IDS:
                rows[lq] = slice_block(cell_mask(b, None, lq, period), pack)
            l1_ex = rows["L1"].get("nov_excess20") if _ok(rows["L1"]) else None
            l4_ex = rows["L4"].get("nov_excess20") if _ok(rows["L4"]) else None
            rows["l1_minus_l4_nov_excess"] = _minus(l1_ex, l4_ex)
            question_a[period][b] = rows

    question_b: dict[str, Any] = {}
    for period in ("FULL", "DRAW", "POST"):
        question_b[period] = {}
        for b in BUCKET_IDS:
            for bg in BOARD_GROUPS:
                rows = {}
                for lq in LIQ_IDS:
                    rows[lq] = slice_block(cell_mask(b, bg, lq, period), pack, extra=period == "POST")
                l1_ex = rows["L1"].get("nov_excess20") if _ok(rows["L1"]) else None
                l4_ex = rows["L4"].get("nov_excess20") if _ok(rows["L4"]) else None
                rows["l1_minus_l4_nov_excess"] = _minus(l1_ex, l4_ex)
                question_b[period][f"{b}|{bg}"] = rows

    question_c: dict[str, Any] = {}
    for period in ("FULL", "DRAW", "POST"):
        question_c[period] = {"all": {}, "BJ": {}, "NON_BJ": {}}
        for lq in LIQ_IDS:
            rows = {}
            for b in BUCKET_IDS:
                rows[b] = slice_block(cell_mask(b, None, lq, period), pack)
            b1 = rows["B1"].get("nov_excess20") if _ok(rows["B1"]) else None
            b4 = rows["B4"].get("nov_excess20") if _ok(rows["B4"]) else None
            rows["b1_minus_b4_nov_excess"] = _minus(b1, b4)
            question_c[period]["all"][lq] = rows
            for bg in BOARD_GROUPS:
                brows = {}
                for b in BUCKET_IDS:
                    brows[b] = slice_block(cell_mask(b, bg, lq, period), pack)
                b1b = brows["B1"].get("nov_excess20") if _ok(brows["B1"]) else None
                b4b = brows["B4"].get("nov_excess20") if _ok(brows["B4"]) else None
                brows["b1_minus_b4_nov_excess"] = _minus(b1b, b4b)
                question_c[period][bg][lq] = brows

    board_held: dict[str, Any] = {}
    for period in ("FULL", "DRAW", "POST"):
        board_held[period] = {}
        for b in BUCKET_IDS:
            for lq in LIQ_IDS:
                bj = slice_block(cell_mask(b, "BJ", lq, period), pack)
                non = slice_block(cell_mask(b, "NON_BJ", lq, period), pack)
                diff = None
                status = "OK"
                if not _ok(bj) or not _ok(non):
                    status = "INSUFFICIENT_CELL"
                else:
                    diff = _minus(bj.get("nov_excess20"), non.get("nov_excess20"))
                board_held[period][f"{b}|{lq}"] = {
                    "status": status,
                    "BJ": bj,
                    "NON_BJ": non,
                    "bj_minus_nonbj_nov_excess": diff,
                }

    gap = float(spec["evidence_rules"]["material_gap"])
    liq_size_gaps = {
        b: question_a["FULL"][b]["l1_minus_l4_nov_excess"]
        for b in BUCKET_IDS
        if question_a["FULL"][b]["l1_minus_l4_nov_excess"] is not None
    }
    liq_sb_gaps = {
        key: question_b["FULL"][key]["l1_minus_l4_nov_excess"]
        for key in question_b["FULL"]
        if question_b["FULL"][key]["l1_minus_l4_nov_excess"] is not None
    }
    size_liq_gaps = {
        lq: question_c["FULL"]["all"][lq]["b1_minus_b4_nov_excess"]
        for lq in LIQ_IDS
        if question_c["FULL"]["all"][lq]["b1_minus_b4_nov_excess"] is not None
    }
    size_lb_gaps: dict[str, float] = {}
    for bg in BOARD_GROUPS:
        for lq in LIQ_IDS:
            val = question_c["FULL"][bg][lq]["b1_minus_b4_nov_excess"]
            if val is not None:
                size_lb_gaps[f"{lq}|{bg}"] = val
    bj_sl_gaps = {
        key: board_held["FULL"][key]["bj_minus_nonbj_nov_excess"]
        for key in board_held["FULL"]
        if board_held["FULL"][key]["status"] == "OK"
        and board_held["FULL"][key]["bj_minus_nonbj_nov_excess"] is not None
    }
    draw_signs = {
        b: _sign(question_a["DRAW"][b]["l1_minus_l4_nov_excess"], gap) for b in BUCKET_IDS
    }
    post_signs = {
        b: _sign(question_a["POST"][b]["l1_minus_l4_nov_excess"], gap) for b in BUCKET_IDS
    }

    right_tail: dict[str, Any] = {}
    rtd_flags: list[bool] = []
    winning_trim_dead = True
    n_winning = 0
    for b in BUCKET_IDS:
        for bg in BOARD_GROUPS:
            for lq in LIQ_IDS:
                m = cell_mask(b, bg, lq, "FULL")
                block = slice_block(m, pack)
                if not _ok(block):
                    continue
                tail = right_tail_block(ret20[m])
                key = f"{b}|{bg}|{lq}"
                right_tail[key] = tail
                if tail.get("flag") == "RIGHT_TAIL_DEPENDENT":
                    rtd_flags.append(True)
                else:
                    rtd_flags.append(False)
                if tail.get("raw_mean") is not None and float(tail["raw_mean"]) > 0:
                    n_winning += 1
                    if tail.get("mean_ex_top5") is not None and float(tail["mean_ex_top5"]) > 0:
                        winning_trim_dead = False
    if n_winning == 0:
        winning_trim_dead = False
    right_share = None if not rtd_flags else float(sum(rtd_flags) / len(rtd_flags))

    b1_bj_l1 = slice_block(cell_mask("B1", "BJ", "L1", "FULL"), pack)
    other_ok_excess = []
    for b in BUCKET_IDS:
        for bg in BOARD_GROUPS:
            for lq in LIQ_IDS:
                if (b, bg, lq) == ("B1", "BJ", "L1"):
                    continue
                blk = slice_block(cell_mask(b, bg, lq, "FULL"), pack)
                if _ok(blk) and blk.get("nov_excess20") is not None:
                    other_ok_excess.append(float(blk["nov_excess20"]))
    extreme_cell = False
    if _ok(b1_bj_l1) and b1_bj_l1.get("nov_excess20") is not None and other_ok_excess:
        extreme_cell = abs(float(b1_bj_l1["nov_excess20"]) - float(np.median(other_ok_excess))) >= gap
    bj_liq_mat = 0
    non_liq_mat = 0
    for b in BUCKET_IDS:
        bj_gap = question_b["FULL"][f"{b}|BJ"]["l1_minus_l4_nov_excess"]
        non_gap = question_b["FULL"][f"{b}|NON_BJ"]["l1_minus_l4_nov_excess"]
        if bj_gap is not None and abs(bj_gap) >= gap:
            bj_liq_mat += 1
        if non_gap is not None and abs(non_gap) >= gap:
            non_liq_mat += 1
    liq_material_in_bj_only = bj_liq_mat >= 2 and non_liq_mat < 2
    size_l1 = question_c["FULL"]["all"]["L1"]["b1_minus_b4_nov_excess"]
    size_l4 = question_c["FULL"]["all"]["L4"]["b1_minus_b4_nov_excess"]
    size_material_in_l1_only = (
        size_l1 is not None
        and abs(size_l1) >= gap
        and (size_l4 is None or abs(size_l4) < gap)
    )
    class_metrics = {
        "liq_l1_minus_l4_by_size": liq_size_gaps,
        "liq_l1_minus_l4_by_size_board": liq_sb_gaps,
        "size_b1_minus_b4_by_liq": size_liq_gaps,
        "size_b1_minus_b4_by_liq_board": size_lb_gaps,
        "bj_minus_nonbj_by_size_liq": bj_sl_gaps,
        "liq_draw_sign_by_size": draw_signs,
        "liq_post_sign_by_size": post_signs,
        "right_tail_dependent_share": right_share,
        "winning_cells_trimmed_nonpositive": winning_trim_dead,
        "extreme_cell": extreme_cell,
        "liq_material_in_bj_only": liq_material_in_bj_only,
        "size_material_in_l1_only": size_material_in_l1_only,
    }
    classified = classify_orthogonal(spec, class_metrics)

    draw_b1_l1_nonbj = slice_block(cell_mask("B1", "NON_BJ", "L1", "DRAW"), pack)
    draw_b1_l4_nonbj = slice_block(cell_mask("B1", "NON_BJ", "L4", "DRAW"), pack)
    draw_b3_l1 = slice_block(cell_mask("B3", None, "L1", "DRAW"), pack)
    draw_b4_l1 = slice_block(cell_mask("B4", None, "L1", "DRAW"), pack)
    draw_bj_flags = []
    for _key, block in board_held["DRAW"].items():
        if block["status"] != "OK":
            continue
        diff = block["bj_minus_nonbj_nov_excess"]
        if diff is None:
            continue
        draw_bj_flags.append(diff < 0)
    bj_matched_fail = None if not draw_bj_flags else (sum(draw_bj_flags) / len(draw_bj_flags) >= 0.5)
    b34_l1_fail = None
    fails34 = [_fail(draw_b3_l1), _fail(draw_b4_l1)]
    if any(v is True for v in fails34):
        b34_l1_fail = True
    elif all(v is False for v in fails34):
        b34_l1_fail = False
    draw_factor = _draw_one_factor({
        "b1_l1_nonbj_fail": _fail(draw_b1_l1_nonbj),
        "b1_l4_nonbj_fail": _fail(draw_b1_l4_nonbj),
        "b3b4_l1_fail": b34_l1_fail,
        "bj_matched_fail": bj_matched_fail,
    })
    draw_questions = {
        "b1_l1_nonbj": draw_b1_l1_nonbj,
        "b1_l4_nonbj": draw_b1_l4_nonbj,
        "b3_l1": draw_b3_l1,
        "b4_l1": draw_b4_l1,
        "one_factor": draw_factor,
    }

    post_cells: dict[str, Any] = {}
    post_rtd = []
    for b in ("B1", "B2"):
        for bg in BOARD_GROUPS:
            for lq in LIQ_IDS:
                m = cell_mask(b, bg, lq, "POST")
                blk = slice_block(m, pack, extra=True)
                key = f"{b}|{bg}|{lq}"
                post_cells[key] = blk
                if _ok(blk):
                    tail = right_tail_block(ret20[m])
                    post_cells[key]["right_tail"] = tail
                    if blk.get("mean20") is not None and float(blk["mean20"]) > 0:
                        post_rtd.append(tail.get("flag") == "RIGHT_TAIL_DEPENDENT")
    if not post_rtd:
        post_tail_ans = "NO"
    elif sum(post_rtd) / len(post_rtd) >= 0.5:
        post_tail_ans = "YES"
    elif sum(post_rtd) >= 1:
        post_tail_ans = "PARTLY"
    else:
        post_tail_ans = "NO"

    std_size = {}
    std_size_nov = {}
    for b in BUCKET_IDS:
        means = {}
        nov_means = {}
        for bg, lq in board_liq_keys:
            blk = slice_block(cell_mask(b, bg, lq, "FULL"), pack)
            key = f"{bg}|{lq}"
            if _ok(blk):
                means[key] = blk.get("mean20")
                nov_means[key] = blk.get("nov_mean20")
        std_size[b] = standardize_means(w_board_liq, means)
        std_size_nov[b] = standardize_means(w_board_liq, nov_means)
    std_liq = {}
    std_liq_nov = {}
    for lq in LIQ_IDS:
        means = {}
        nov_means = {}
        for b, bg in size_board_keys:
            blk = slice_block(cell_mask(b, bg, lq, "FULL"), pack)
            key = f"{b}|{bg}"
            if _ok(blk):
                means[key] = blk.get("mean20")
                nov_means[key] = blk.get("nov_mean20")
        std_liq[lq] = standardize_means(w_size_board, means)
        std_liq_nov[lq] = standardize_means(w_size_board, nov_means)

    ok_reg = np.isfinite(ret20) & (bucket != None) & (liq != None) & (bgroup != None)  # noqa: E711
    y = ret20[ok_reg]
    b2 = (bucket[ok_reg] == "B2").astype(np.float64)
    b3 = (bucket[ok_reg] == "B3").astype(np.float64)
    b4 = (bucket[ok_reg] == "B4").astype(np.float64)
    l2 = (liq[ok_reg] == "L2").astype(np.float64)
    l3 = (liq[ok_reg] == "L3").astype(np.float64)
    l4q = (liq[ok_reg] == "L4").astype(np.float64)
    bj = (bgroup[ok_reg] == "BJ").astype(np.float64)
    names = [
        "const", "B2", "B3", "B4", "L2", "L3", "L4", "BJ",
        "B2xBJ", "B3xBJ", "B4xBJ", "L2xBJ", "L3xBJ", "L4xBJ",
        "B2xL2", "B2xL3", "B2xL4", "B3xL2", "B3xL3", "B3xL4",
        "B4xL2", "B4xL3", "B4xL4",
    ]
    x = np.column_stack([
        np.ones(y.size), b2, b3, b4, l2, l3, l4q, bj,
        b2 * bj, b3 * bj, b4 * bj, l2 * bj, l3 * bj, l4q * bj,
        b2 * l2, b2 * l3, b2 * l4q, b3 * l2, b3 * l3, b3 * l4q,
        b4 * l2, b4 * l3, b4 * l4q,
    ])
    ols = ols_hc1(x, y)
    y_bin = (y > 0).astype(np.float64)
    lpm = ols_hc1(x, y_bin)
    regression = {"n": ols["n"], "k": ols["k"], "rows": _coef_rows(names, ols)}
    binary = {"n": lpm["n"], "k": lpm["k"], "rows": _coef_rows(names, lpm)}

    year_tbl: dict[str, Any] = {}
    for b, bg, lq in MAJOR_CELLS:
        rows = []
        pos = 0
        avail = 0
        for year in YEARS:
            m = cell_mask(b, bg, lq, "FULL") & (years == year)
            n = int(m.sum())
            if n < MIN_YEAR_N:
                rows.append({"year": year, "n": n, "insufficient": True})
                continue
            avail += 1
            ex = _mean(ex20[m])
            if ex is not None and ex > 0:
                pos += 1
            rows.append({
                "year": year, "n": n, "insufficient": False,
                "mean20": _mean(ret20[m]), "excess20": ex,
            })
        year_tbl[f"{b}|{bg}|{lq}"] = {
            "rows": rows,
            "positive_excess_years": pos,
            "available_years": avail,
        }

    def headline_gaps(labels: np.ndarray) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for b in BUCKET_IDS:
            l1_blk = slice_block(alt_mask(b, "L1", labels, "FULL"), pack)
            l4_blk = slice_block(alt_mask(b, "L4", labels, "FULL"), pack)
            if _ok(l1_blk) and _ok(l4_blk):
                out[b] = _minus(l1_blk.get("nov_excess20"), l4_blk.get("nov_excess20"))
            else:
                out[b] = None
        return out

    amount_gaps = {b: question_a["FULL"][b]["l1_minus_l4_nov_excess"] for b in BUCKET_IDS}
    to_gaps = headline_gaps(liq_to)
    vol_gaps = headline_gaps(liq_vol)

    def robustness_direction(base: dict[str, float | None], alt: dict[str, float | None]) -> dict[str, Any]:
        n_same = 0
        n_cmp = 0
        details = {}
        for b in BUCKET_IDS:
            a = base.get(b)
            c = alt.get(b)
            if a is None or c is None or a == 0 or c == 0:
                details[b] = None
                continue
            n_cmp += 1
            same = (a > 0 and c > 0) or (a < 0 and c < 0)
            details[b] = same
            if same:
                n_same += 1
        return {"n_same": n_same, "n_compared": n_cmp, "by_bucket": details}

    to_dir = robustness_direction(amount_gaps, to_gaps)
    vol_dir = robustness_direction(amount_gaps, vol_gaps)
    to_class = robustness_class(int(to_dir["n_same"]), spec)
    vol_class = robustness_class(int(vol_dir["n_same"]), spec)
    rank = {"INCONSISTENT": 0, "PARTIAL": 1, "CONSISTENT": 2}
    liq_robust = min((to_class, vol_class), key=lambda x: rank[x])

    exitability = {}
    for b, bg, lq in MAJOR_CELLS:
        m = cell_mask(b, bg, lq, "FULL")
        if not m.any():
            exitability[f"{b}|{bg}|{lq}"] = {"n": 0}
            continue
        exitability[f"{b}|{bg}|{lq}"] = {
            "n": int(m.sum()),
            "l4_rate": float(l4_lab[m].mean()),
            "later_delisted_pct": float(later[m].mean()),
            "g1_score_median": _median(g1_score[m]),
            "g1_rejected_pct": float(g1_rej[m].mean()),
        }

    liq_size_ans = ternary_from_tally(
        classified["liq_size"],
        int(spec["evidence_rules"]["liq_size_yes_min"]),
        int(spec["evidence_rules"]["liq_size_partly_min"]),
    )
    liq_sb_ans = ternary_from_tally(
        classified["liq_size_board"],
        int(spec["evidence_rules"]["liq_size_board_yes_min"]),
        int(spec["evidence_rules"]["liq_size_board_partly_min"]),
    )
    size_liq_ans = ternary_from_tally(
        classified["size_liq"],
        int(spec["evidence_rules"]["size_liq_yes_min"]),
        int(spec["evidence_rules"]["size_liq_partly_min"]),
    )
    bj_ans = ternary_from_tally(
        classified["bj_size_liq"],
        int(spec["evidence_rules"]["bj_yes_min"]),
        int(spec["evidence_rules"]["bj_partly_min"]),
    )
    primary = classified["primary"]
    next_ok = primary in {
        "LIQUIDITY_INDEPENDENT",
        "SIZE_INDEPENDENT",
        "BJ_INDEPENDENT",
        "INTERACTION_DOMINATED",
        "REGIME_DOMINATED",
        "RIGHT_TAIL_ONLY",
    }
    hypothesis = None
    if primary == "LIQUIDITY_INDEPENDENT":
        hypothesis = (
            "Within frozen S1, contemporaneous low amount-rank retains a 20d non-overlap "
            "excess after holding size bucket and BJ/NON_BJ fixed."
        )
    elif primary == "SIZE_INDEPENDENT":
        hypothesis = (
            "Within frozen S1, extreme microcap (B1 vs B4) retains a 20d non-overlap "
            "excess after holding liquidity quartile and BJ/NON_BJ fixed."
        )
    elif primary == "BJ_INDEPENDENT":
        hypothesis = (
            "Within frozen S1, BJ vs NON_BJ retains a 20d non-overlap excess after "
            "holding size bucket and liquidity quartile fixed."
        )
    elif primary == "INTERACTION_DOMINATED":
        hypothesis = (
            "The apparent 3.8.4 liquidity effect is concentrated in specific "
            "size x board x liquidity cells (especially B1 x BJ x L1), not a separable main effect."
        )
    elif primary == "REGIME_DOMINATED":
        hypothesis = (
            "Size/board/liquidity associations reverse between DRAW and POST, so the "
            "3.8.4 liquidity appearance is regime-timed rather than a stable orthogonal factor."
        )
    elif primary == "RIGHT_TAIL_ONLY":
        hypothesis = (
            "Conditional 20d means are right-tail dependent; after removing the top 5% "
            "the size x board x liquidity structure does not survive."
        )

    peak = _stop_if_hot(peak)
    payload.update({
        "s1_signals": int(s1_i.size),
        "s1_unique_symbols": int(np.unique(s1_j).size),
        "later_delisted_retained": True,
        "later_delisted_n": int(later.sum()),
        "unranked_amount": int((liq == None).sum()),  # noqa: E711
        "pit_violations": 0,
        "peak_rss_mb": peak,
        "question_a": question_a,
        "question_b": question_b,
        "question_c": question_c,
        "board_held": board_held,
        "draw_questions": draw_questions,
        "post_cells": post_cells,
        "right_tail": right_tail,
        "standardized_size": std_size,
        "standardized_size_nonoverlap": std_size_nov,
        "standardized_liq": std_liq,
        "standardized_liq_nonoverlap": std_liq_nov,
        "reference_mix_board_liq": w_board_liq,
        "reference_mix_size_board": w_size_board,
        "regression": regression,
        "binary_diagnostic": binary,
        "year_robustness": year_tbl,
        "robustness_turnover_rate": {"gaps": to_gaps, "class": to_class, **to_dir},
        "robustness_turnover": {"gaps": vol_gaps, "class": vol_class, **vol_dir},
        "liquidity_robustness_class": liq_robust,
        "exitability": exitability,
        "classification": classified,
        "class_metrics": class_metrics,
        "answers": {
            "liq_survives_size": liq_size_ans,
            "liq_survives_size_board": liq_sb_ans,
            "size_survives_liq": size_liq_ans,
            "bj_survives_size_liq": bj_ans,
            "draw_one_factor": "YES" if draw_factor["yes"] else "NO",
            "post_right_tail": post_tail_ans,
            "primary": primary,
            "enough_for_one_hypothesis": next_ok,
            "next_hypothesis": hypothesis,
        },
        "status": "complete",
    })
    payload = _clean(payload)
    path = _write(payload)
    payload["artifact_path"] = str(path)
    _write(payload)
    return payload


def main() -> None:
    payload = run_study()
    print(json.dumps({
        "classification": payload.get("classification", {}).get("primary"),
        "answers": payload.get("answers"),
        "s1": payload.get("s1_signals"),
        "peak_rss_mb": payload.get("peak_rss_mb"),
        "artifact": payload.get("artifact_path"),
    }, ensure_ascii=False, default=str), flush=True)


if __name__ == "__main__":
    main()

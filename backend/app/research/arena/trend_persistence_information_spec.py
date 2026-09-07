"""Phase 4.2 liquid NON_BJ trend-persistence spec. Classes frozen before lookup."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from app.research.arena.trading_spec_v2 import S9_SIGNALS_FROZEN, SELECTION_SHA_FROZEN

REQUIRED_HEAD = "97bd52d3d03486aa9b174a25f8b3fabdcf9d2cb6"
SPEC_FILENAME = "trend_persistence_information_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
LOOKBACKS = (20, 60, 120)
PRIMARY_LOOKBACK = 60
HORIZONS = (5, 10, 20, 40, 60)
NOV_HORIZONS = (20, 40, 60)
BUCKET_IDS = ("T5", "T5_10", "T10_20", "MID", "B20")
BUCKET_CODES = {"T5": 4, "T5_10": 3, "T10_20": 2, "MID": 1, "B20": 0}
LIQ_KEEP_MIN = 0.20
FAMILIES = (
    "STRONG_STABLE_TREND",
    "REAL_BUT_REGIME_DEPENDENT",
    "RIGHT_TAIL_DEPENDENT",
    "WEAK_OR_UNSTABLE",
    "NO_TREND_PERSISTENCE",
    "CONTAMINATED_INVALID",
)
WINDOWS = {
    "FULL": ("2017-01-01", "2026-08-18"),
    "Y2022_BEAR": ("2022-01-01", "2022-12-31"),
    "DRAW": ("2022-01-17", "2023-10-23"),
    "POST": ("2023-10-24", "2026-08-18"),
}


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("study_id") != "trend_persistence_information_v1":
        errors.append("study_id mutated")
    if spec.get("required_head") != REQUIRED_HEAD:
        errors.append("required HEAD mutated")
    if spec.get("selection_arena_v1_sha256") != SELECTION_SHA_FROZEN:
        errors.append("selection spec SHA mutated")
    if int(spec.get("s9_signals_frozen") or 0) != S9_SIGNALS_FROZEN:
        errors.append("S9 freeze mutated")
    for key in (
        "parameter_search",
        "portfolio_simulation",
        "cash_timing_rule",
        "s9_mutation",
        "s1_reopen",
        "s9_plus_b_combo",
        "liquidity_cut_search",
        "lookback_search",
        "holding_period_search",
        "nav_optimization",
    ):
        if spec.get(key) != "forbidden":
            errors.append(f"{key} must stay forbidden")
    if spec.get("not_trading_arena_v3") is not True:
        errors.append("V3 must remain forbidden")
    if spec.get("attribution_frozen_before_returns") is not True:
        errors.append("classes must be frozen before returns")
    if spec.get("classification_d_s1_frozen") is not True:
        errors.append("S1 classification D must stay frozen")
    if spec.get("cash_engine_phase_41") != "NO":
        errors.append("Phase 4.1 cash-engine NO must stay frozen")
    if int(spec.get("primary_lookback") or 0) != PRIMARY_LOOKBACK:
        errors.append("primary lookback mutated")
    if tuple(spec.get("lookbacks") or ()) != LOOKBACKS:
        errors.append("lookbacks mutated")
    if tuple(b["id"] for b in (spec.get("buckets") or ())) != BUCKET_IDS:
        errors.append("buckets mutated")
    universe = spec.get("universe") or {}
    if universe.get("exclude_bj") is not True:
        errors.append("BJ exclusion mutated")
    if universe.get("later_delisted_retained") is not True:
        errors.append("later-delisted retention mutated")
    if universe.get("liquidity_feature") != "amount_rank_eligible_d":
        errors.append("liquidity feature mutated")
    if universe.get("extreme_low_liquidity") != "L1_low_amount_rank_lt_0.20":
        errors.append("liquidity cut mutated")
    if tuple(spec.get("families") or ()) != FAMILIES:
        errors.append("families mutated")
    windows = spec.get("windows") or {}
    for name, (start, end) in WINDOWS.items():
        got = windows.get(name) or {}
        if got.get("start") != start or got.get("end") != end:
            errors.append(f"{name} window mutated")
    return errors


def require_valid_spec(path: Path | None = None) -> dict[str, Any]:
    spec = load_spec(path)
    errors = validate_spec(spec)
    if errors:
        raise RuntimeError("; ".join(errors))
    return spec


def assign_trend_bucket(rank: np.ndarray) -> np.ndarray:
    """Partition past-return ranks. Equality at 0.20 goes to B20; 0.95 goes to T5."""
    out = np.full(rank.shape, -1, dtype=np.int8)
    finite = np.isfinite(rank)
    out[finite & (rank <= 0.20)] = 0
    out[finite & (rank > 0.20) & (rank < 0.80)] = 1
    out[finite & (rank >= 0.80) & (rank < 0.90)] = 2
    out[finite & (rank >= 0.90) & (rank < 0.95)] = 3
    out[finite & (rank >= 0.95)] = 4
    return out


def _finite(value: object) -> bool:
    return value is not None and value == value


def classify_trend_persistence(spec: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    """Frozen A-F. Primary: ret60, 20d non-overlap T5 vs B20."""
    if metrics.get("invalid"):
        return {
            "primary": "CONTAMINATED_INVALID",
            "hits": ["CONTAMINATED_INVALID"],
            "mean_info": False,
            "tail_ok": False,
            "year_ok": False,
            "worth_independent_validation": "NO",
        }
    rules = spec["evidence_rules"]
    gap = metrics.get("nov20_t5_minus_b20")
    excess = metrics.get("nov20_t5_excess")
    order_pairs = int(metrics.get("ov20_order_pairs") or 0)
    year_share = metrics.get("year_t5_beats_b20_share")
    tail_gap = metrics.get("ov20_t5_minus_b20_after_drop_top5")
    nov_n_ok = bool(metrics.get("nov_n_ok"))
    draw_ok = bool(metrics.get("draw_t5_beats_b20"))
    y2022_ok = bool(metrics.get("y2022_t5_beats_b20"))
    median_ok = bool(metrics.get("ov20_t5_median_beats_b20"))
    corroborate = bool(metrics.get("ret20_ov20_t5_beats_b20")) and bool(
        metrics.get("ret120_ov20_t5_beats_b20")
    )
    mean_info = nov_n_ok and _finite(gap) and float(gap) >= float(rules["mean_gap_min"])
    excess_ok = _finite(excess) and float(excess) > 0.0
    order_ok = order_pairs >= int(rules["order_pairs_min"])
    year_ok = _finite(year_share) and float(year_share) >= float(rules["year_share_min"])
    tail_ok = _finite(tail_gap) and float(tail_gap) >= float(rules["tail_gap_min"])
    inverted = _finite(gap) and float(gap) <= 0.0
    regime_ok = year_ok and draw_ok and y2022_ok
    hits: list[str] = []
    if inverted:
        hits.append("NO_TREND_PERSISTENCE")
    elif mean_info and not tail_ok:
        hits.append("RIGHT_TAIL_DEPENDENT")
    elif (
        mean_info and excess_ok and order_ok and regime_ok and median_ok and tail_ok and corroborate
    ):
        hits.append("STRONG_STABLE_TREND")
    elif mean_info and tail_ok and not regime_ok:
        hits.append("REAL_BUT_REGIME_DEPENDENT")
    else:
        hits.append("WEAK_OR_UNSTABLE")
    primary = hits[0]
    worth = "YES" if primary in {"STRONG_STABLE_TREND", "REAL_BUT_REGIME_DEPENDENT"} else "NO"
    return {
        "primary": primary,
        "hits": hits,
        "mean_info": mean_info,
        "excess_ok": excess_ok,
        "order_ok": order_ok,
        "year_ok": year_ok,
        "tail_ok": tail_ok,
        "median_ok": median_ok,
        "regime_ok": regime_ok,
        "corroborate": corroborate,
        "worth_independent_validation": worth,
    }

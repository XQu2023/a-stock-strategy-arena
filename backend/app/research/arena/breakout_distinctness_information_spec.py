"""Phase 4.3 breakout distinctness spec. Classes frozen before lookup."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.research.arena.trading_spec_v2 import S9_SIGNALS_FROZEN, SELECTION_SHA_FROZEN
from app.research.arena.trend_persistence_information_spec import (
    LIQ_KEEP_MIN,
)
from app.research.arena.trend_persistence_information_spec import (
    WINDOWS as TREND_WINDOWS,
)

REQUIRED_HEAD = "97bd52d3d03486aa9b174a25f8b3fabdcf9d2cb6"
SPEC_FILENAME = "breakout_distinctness_information_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
COIL_WINDOW = 20
BASE_WINDOW = 60
COMPRESS_RANK_MAX = 0.20
GROUPS = ("C1", "BOC", "MATCHED")
FAMILIES = (
    "DISTINCT_STABLE_BREAKOUT",
    "REAL_BUT_REGIME_DEPENDENT",
    "RIGHT_TAIL_DEPENDENT",
    "COLLAPSES_INTO_TREND",
    "NO_BREAKOUT_EDGE",
    "CONTAMINATED_OR_INVALID",
)
WINDOWS = dict(TREND_WINDOWS)
HORIZONS = (5, 10, 20, 40, 60)
NOV_HORIZONS = (20, 40, 60)
PHASE42_CLASS = "NO_TREND_PERSISTENCE"


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("study_id") != "breakout_distinctness_information_v1":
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
        "s9_plus_c_combo",
        "liquidity_cut_search",
        "window_search",
        "breakout_pct_search",
        "compression_percentile_search",
        "volume_confirmation_search",
        "nav_optimization",
    ):
        if spec.get(key) != "forbidden":
            errors.append(f"{key} must stay forbidden")
    if spec.get("not_trading_arena_v3") is not True:
        errors.append("V3 must remain forbidden")
    if spec.get("attribution_frozen_before_returns") is not True:
        errors.append("classes must be frozen before returns")
    if spec.get("classification_d_s1_frozen") is not True:
        errors.append("S1 D must stay frozen")
    if spec.get("cash_engine_phase_41") != "NO":
        errors.append("cash-engine NO must stay frozen")
    if spec.get("trend_persistence_phase_42") != PHASE42_CLASS:
        errors.append("Phase 4.2 class must stay frozen")
    primary = spec.get("primary") or {}
    if int(primary.get("coil_window") or 0) != COIL_WINDOW:
        errors.append("coil window mutated")
    if int(primary.get("base_window") or 0) != BASE_WINDOW:
        errors.append("base window mutated")
    if abs(float(primary.get("compression_rank_max") or 0) - COMPRESS_RANK_MAX) > 1e-15:
        errors.append("compression percentile mutated")
    if primary.get("break") != "close_gt_prior_high20_excluding_d":
        errors.append("break definition mutated")
    if spec.get("corroboration", {}).get("not_used_for_classification") is not True:
        errors.append("corroboration must not classify")
    if tuple(spec.get("groups") or ()) != GROUPS:
        errors.append("groups mutated")
    if tuple(spec.get("families") or ()) != FAMILIES:
        errors.append("families mutated")
    universe = spec.get("universe") or {}
    if universe.get("same_as_phase_42") is not True:
        errors.append("universe must stay Phase 4.2")
    if universe.get("extreme_low_liquidity") != "L1_low_amount_rank_lt_0.20":
        errors.append("liquidity cut mutated")
    if abs(LIQ_KEEP_MIN - 0.20) > 1e-15:
        errors.append("L1_low cut mutated")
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


def _finite(value: object) -> bool:
    return value is not None and value == value


def classify_breakout_distinctness(spec: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    """Frozen A-F. Primary only. Corroboration never selects the class."""
    if metrics.get("invalid"):
        return {
            "primary": "CONTAMINATED_OR_INVALID",
            "hits": ["CONTAMINATED_OR_INVALID"],
            "worth_independent_validation": "NO",
        }
    rules = spec["evidence_rules"]
    gap_t = metrics.get("nov20_c1_minus_matched_excess")
    gap_c = metrics.get("nov20_c1_minus_boc_excess")
    c1_ex = metrics.get("nov20_c1_excess")
    tail_gap = metrics.get("ov20_c1_minus_matched_excess_after_drop_top5")
    year_share = metrics.get("year_c1_beats_matched_share")
    nov_n_ok = bool(metrics.get("nov_n_ok"))
    min_gap = float(rules["incr_gap_min"])
    vs_trend = nov_n_ok and _finite(gap_t) and float(gap_t) >= min_gap
    vs_boc = nov_n_ok and _finite(gap_c) and float(gap_c) >= min_gap
    c1_pos = _finite(c1_ex) and float(c1_ex) > 0.0
    tail_ok = _finite(tail_gap) and float(tail_gap) >= 0.0
    year_ok = _finite(year_share) and float(year_share) >= float(rules["year_share_min"])
    draw_ok = bool(metrics.get("draw_c1_beats_matched"))
    y2022_ok = bool(metrics.get("y2022_c1_beats_matched"))
    median_ok = bool(metrics.get("ov20_c1_median_beats_matched"))
    trimmed_ok = bool(metrics.get("ov20_c1_trimmed_beats_matched"))
    regime_ok = year_ok and draw_ok and y2022_ok
    body_ok = median_ok and trimmed_ok
    if vs_trend and not tail_ok:
        primary = "RIGHT_TAIL_DEPENDENT"
    elif vs_trend and vs_boc and c1_pos and tail_ok and body_ok and regime_ok:
        primary = "DISTINCT_STABLE_BREAKOUT"
    elif vs_trend and vs_boc and c1_pos and tail_ok and body_ok:
        primary = "REAL_BUT_REGIME_DEPENDENT"
    elif not vs_trend:
        primary = "NO_BREAKOUT_EDGE" if not c1_pos else "COLLAPSES_INTO_TREND"
    else:
        primary = "COLLAPSES_INTO_TREND"
    worth = "YES" if primary in {"DISTINCT_STABLE_BREAKOUT", "REAL_BUT_REGIME_DEPENDENT"} else "NO"
    return {
        "primary": primary,
        "hits": [primary],
        "vs_trend": vs_trend,
        "vs_boc": vs_boc,
        "c1_pos": c1_pos,
        "tail_ok": tail_ok,
        "year_ok": year_ok,
        "regime_ok": regime_ok,
        "worth_independent_validation": worth,
    }

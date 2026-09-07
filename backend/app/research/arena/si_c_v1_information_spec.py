"""SI-C V1 frozen formula and classification. Classes frozen before lookup."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.research.arena.trading_spec_v2 import S9_SIGNALS_FROZEN, SELECTION_SHA_FROZEN
from app.research.arena.trend_persistence_information_spec import WINDOWS as TREND_WINDOWS

REQUIRED_HEAD = "97bd52d3d03486aa9b174a25f8b3fabdcf9d2cb6"
SPEC_FILENAME = "si_c_v1_information_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
N_WINDOW = 60
BASE_WINDOW = 20
LOWPOS_MAX = 0.82
BASE_MAX = 1.25
VOL_MA = 5
VOL_MULT = 1.5
STRONG_MIN = 1.04
CLOSESTRONG_MIN = 0.65
CLOSESTRONG_EPS = 0.01
NOTCHASE_MAX = 1.15
TDX_AMOUNT_YUAN = 50_000_000
TUSHARE_AMOUNT_THRESHOLD = 50_000
HORIZONS = (1, 3, 5, 10, 20, 40)
NOV_HORIZONS = (20, 40)
PRIMARY_HORIZON = 20
WINDOWS = dict(TREND_WINDOWS)
PHASE42_CLASS = "NO_TREND_PERSISTENCE"
PHASE43_CLASS = "NO_BREAKOUT_EDGE"
FAMILIES = (
    "STRONG_STABLE_EDGE",
    "REAL_BUT_REGIME_DEPENDENT",
    "RIGHT_TAIL_DEPENDENT",
    "WEAK_OR_UNSTABLE",
    "NO_SELECTION_EDGE",
    "CONTAMINATED_OR_INVALID",
)
FORBIDDEN_KEYS = (
    "parameter_search",
    "portfolio_simulation",
    "holding_period_search",
    "nav_optimization",
    "cagr_mdd_optimization",
    "s9_mutation",
    "s1_reopen",
    "b_mutation",
    "c_mutation",
    "h_mutation",
    "s9_plus_sic_combo",
    "lowpos_search",
    "base_window_search",
    "volup_search",
    "strong_search",
    "amount_cut_search",
)


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("study_id") != "si_c_v1_information_v1":
        errors.append("study_id mutated")
    if spec.get("required_head") != REQUIRED_HEAD:
        errors.append("required HEAD mutated")
    if spec.get("selection_arena_v1_sha256") != SELECTION_SHA_FROZEN:
        errors.append("selection spec SHA mutated")
    if int(spec.get("s9_signals_frozen") or 0) != S9_SIGNALS_FROZEN:
        errors.append("S9 freeze mutated")
    for key in FORBIDDEN_KEYS:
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
    if spec.get("breakout_phase_43") != PHASE43_CLASS:
        errors.append("Phase 4.3 class must stay frozen")
    formula = spec.get("formula") or {}
    if int(formula.get("n") or 0) != N_WINDOW:
        errors.append("N mutated")
    if abs(float(formula.get("lowpos_max") or 0) - LOWPOS_MAX) > 1e-15:
        errors.append("LOWPOS mutated")
    if int(formula.get("base_window") or 0) != BASE_WINDOW:
        errors.append("BASE window mutated")
    if abs(float(formula.get("base_max") or 0) - BASE_MAX) > 1e-15:
        errors.append("BASE mutated")
    if int(formula.get("vol_ma") or 0) != VOL_MA:
        errors.append("VOL MA mutated")
    if abs(float(formula.get("vol_mult") or 0) - VOL_MULT) > 1e-15:
        errors.append("VOLUP mutated")
    if abs(float(formula.get("strong_min") or 0) - STRONG_MIN) > 1e-15:
        errors.append("STRONG mutated")
    if abs(float(formula.get("closestrong_min") or 0) - CLOSESTRONG_MIN) > 1e-15:
        errors.append("CLOSESTRONG mutated")
    if abs(float(formula.get("notchase_max") or 0) - NOTCHASE_MAX) > 1e-15:
        errors.append("NOTCHASE mutated")
    if int(formula.get("tushare_amount_threshold") or 0) != TUSHARE_AMOUNT_THRESHOLD:
        errors.append("LIQ tushare threshold mutated")
    if int(formula.get("tdx_amount_yuan") or 0) != TDX_AMOUNT_YUAN:
        errors.append("LIQ yuan threshold mutated")
    if formula.get("hhv_includes_d") is not True or formula.get("ma_includes_d") is not True:
        errors.append("Tongdaxin HHV/MA must include D")
    execution = spec.get("execution") or {}
    if execution.get("entry") != "D+1_OPEN":
        errors.append("entry must stay D+1 OPEN")
    if execution.get("d_day_fill_forbidden") is not True:
        errors.append("D-day fill must stay forbidden")
    universe = spec.get("universe") or {}
    if universe.get("exclude_bj") is not False:
        errors.append("must not add a BJ filter")
    if universe.get("later_delisted_retained") is not True:
        errors.append("later-delisted must stay retained")
    if universe.get("no_new_liquidity_filter") is not True:
        errors.append("must not add a liquidity filter beyond LIQ")
    if int(spec.get("primary_horizon") or 0) != PRIMARY_HORIZON:
        errors.append("primary horizon mutated")
    if tuple(spec.get("horizons") or ()) != HORIZONS:
        errors.append("horizons mutated")
    if tuple(spec.get("nov_horizons") or ()) != NOV_HORIZONS:
        errors.append("nov horizons mutated")
    if tuple(spec.get("families") or ()) != FAMILIES:
        errors.append("families mutated")
    windows = spec.get("windows") or {}
    for name, (start, end) in WINDOWS.items():
        got = windows.get(name) or {}
        if got.get("start") != start or got.get("end") != end:
            errors.append(f"{name} window mutated")
    if spec.get("classification_uses_primary_20d_nov_only") is not True:
        errors.append("must classify on frozen 20d non-overlap only")
    return errors


def require_valid_spec(path: Path | None = None) -> dict[str, Any]:
    spec = load_spec(path)
    errors = validate_spec(spec)
    if errors:
        raise RuntimeError("; ".join(errors))
    return spec


def _finite(value: object) -> bool:
    return value is not None and value == value


def classify_si_c(spec: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    """Frozen A-F. Primary: 20d non-overlap excess vs same-day tradable eligible EW."""
    if metrics.get("invalid") or not bool(metrics.get("nov_n_ok")):
        return {
            "primary": "CONTAMINATED_OR_INVALID",
            "hits": ["CONTAMINATED_OR_INVALID"],
            "worth_portfolio_validation": "NO",
        }
    rules = spec["evidence_rules"]
    nov_ex = metrics.get("nov20_excess")
    ov_ex = metrics.get("ov20_excess")
    tail_ex = metrics.get("ov20_excess_after_drop_top5")
    year_share = metrics.get("year_positive_excess_share")
    mean_info = _finite(nov_ex) and float(nov_ex) >= float(rules["excess_min"])
    pos_nov = _finite(nov_ex) and float(nov_ex) > 0.0
    tail_ok = _finite(tail_ex) and float(tail_ex) > 0.0
    year_ok = _finite(year_share) and float(year_share) >= float(rules["year_share_min"])
    median_ok = bool(metrics.get("ov20_median_positive")) and bool(
        metrics.get("ov20_excess_median_positive")
    )
    trimmed_ok = bool(metrics.get("ov20_trimmed_positive"))
    draw_ok = bool(metrics.get("draw_excess_positive"))
    y2022_ok = bool(metrics.get("y2022_excess_positive"))
    post_only = bool(metrics.get("edge_only_in_post"))
    regime_ok = year_ok and draw_ok and y2022_ok and not post_only
    body_ok = median_ok and trimmed_ok
    if mean_info and not tail_ok:
        primary = "RIGHT_TAIL_DEPENDENT"
    elif mean_info and tail_ok and body_ok and regime_ok:
        primary = "STRONG_STABLE_EDGE"
    elif mean_info and tail_ok and body_ok:
        primary = "REAL_BUT_REGIME_DEPENDENT"
    elif not pos_nov:
        primary = "NO_SELECTION_EDGE"
    else:
        primary = "WEAK_OR_UNSTABLE"
    worth = "YES" if primary in {"STRONG_STABLE_EDGE", "REAL_BUT_REGIME_DEPENDENT"} else "NO"
    return {
        "primary": primary,
        "hits": [primary],
        "mean_info": mean_info,
        "pos_nov": pos_nov,
        "tail_ok": tail_ok,
        "year_ok": year_ok,
        "median_ok": median_ok,
        "trimmed_ok": trimmed_ok,
        "regime_ok": regime_ok,
        "ov20_excess": ov_ex,
        "worth_portfolio_validation": worth,
    }

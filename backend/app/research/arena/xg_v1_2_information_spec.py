"""XG V1.2 frozen formula and classification. Classes frozen before lookup."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.research.arena.trading_spec_v2 import S9_SIGNALS_FROZEN, SELECTION_SHA_FROZEN
from app.research.arena.trend_persistence_information_spec import WINDOWS as TREND_WINDOWS

REQUIRED_HEAD = "97bd52d3d03486aa9b174a25f8b3fabdcf9d2cb6"
SPEC_FILENAME = "xg_v1_2_information_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
BARS_MIN = 120
RAW_CLOSE_MIN = 3.0
TDX_AMOUNT_YUAN = 100_000_000
TUSHARE_AMOUNT_THRESHOLD = 100_000
D20_MIN = 1.0
D20_MAX = 9.0
R20_MIN = 0.0
R20_MAX = 22.0
R10_MAX = 14.0
RG5_MAX = 8.0
MA5_TOUCH_MULT = 1.02
MA5_TOUCH_MIN = 2
UP55_MAX = 1
DOWN_DAY_MIN = 1
E1_H20_MULT = 0.94
E2_H20_MULT = 1.025
BRK2_UP_MAX = 1.045
ZD_MIN = 1.0
ZD_MAX = 5.5
POS_MIN = 0.68
POS_EPS = 0.01
VOL_MIN_MULT = 0.80
VOL_MAX_MULT = 2.00
AMOUNT_MIN_MULT = 0.80
HORIZONS = (1, 2, 3, 5, 10, 20)
NOV_HORIZONS = (2, 3, 5, 10, 20)
PRIMARY_HORIZON = 5
MFE_MAE_HORIZONS = (2, 3, 5)
WINDOWS = dict(TREND_WINDOWS)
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
    "minute_approximation",
    "restore_1430",
    "s9_mutation",
    "s1_reopen",
    "b_mutation",
    "c_mutation",
    "h_mutation",
    "s9_plus_xg_combo",
    "threshold_neighborhood_search",
)


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("study_id") != "xg_v1_2_information_v1":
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
    formula = spec.get("formula") or {}
    checks = (
        ("bars_min", BARS_MIN),
        ("tushare_amount_threshold", TUSHARE_AMOUNT_THRESHOLD),
        ("tdx_amount_yuan", TDX_AMOUNT_YUAN),
        ("d20_min", D20_MIN),
        ("d20_max", D20_MAX),
        ("r20_max", R20_MAX),
        ("r10_max", R10_MAX),
        ("rg5_max", RG5_MAX),
        ("e1_h20_mult", E1_H20_MULT),
        ("e2_h20_mult", E2_H20_MULT),
        ("brk2_up_max", BRK2_UP_MAX),
        ("zd_max", ZD_MAX),
        ("pos_min", POS_MIN),
        ("vol_min_mult", VOL_MIN_MULT),
        ("vol_max_mult", VOL_MAX_MULT),
    )
    for key, expected in checks:
        got = formula.get(key)
        if got is None or abs(float(got) - float(expected)) > 1e-15:
            errors.append(f"{key} mutated")
    if abs(float(formula.get("raw_close_min") or 0) - RAW_CLOSE_MIN) > 1e-15:
        errors.append("C>3 mutated")
    if formula.get("hhv_includes_d") is not True or formula.get("ma_includes_d") is not True:
        errors.append("Tongdaxin HHV/MA must include D")
    if formula.get("count_includes_d") is not True:
        errors.append("COUNT must include D")
    if formula.get("section_5_through_8_present") is not True:
        errors.append("sections 5-8 must stay present")
    execution = spec.get("execution") or {}
    if execution.get("entry") != "D+1_OPEN":
        errors.append("entry must stay D+1 OPEN")
    if execution.get("restore_1430") is not False:
        errors.append("14:30 must not be restored")
    if spec.get("universe", {}).get("later_delisted_retained") is not True:
        errors.append("later-delisted must stay retained")
    if spec.get("universe", {}).get("exclude_bj") is not False:
        errors.append("must not add a BJ filter")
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
    if spec.get("classification_uses_primary_5d_nov_only") is not True:
        errors.append("must classify on frozen 5d non-overlap only")
    return errors


def require_valid_spec(path: Path | None = None) -> dict[str, Any]:
    spec = load_spec(path)
    errors = validate_spec(spec)
    if errors:
        raise RuntimeError("; ".join(errors))
    return spec


def _finite(value: object) -> bool:
    return value is not None and value == value


def classify_xg(spec: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    """Frozen A-F. Primary: 5d non-overlap excess. 2d/3d cannot reclassify."""
    if metrics.get("invalid") or not bool(metrics.get("nov_n_ok")):
        return {
            "primary": "CONTAMINATED_OR_INVALID",
            "hits": ["CONTAMINATED_OR_INVALID"],
            "worth_portfolio_validation": "NO",
        }
    rules = spec["evidence_rules"]
    nov_ex = metrics.get("nov5_excess")
    ov_ex = metrics.get("ov5_excess")
    tail_ex = metrics.get("ov5_excess_after_drop_top5")
    year_share = metrics.get("year_positive_excess_share")
    mean_info = _finite(nov_ex) and float(nov_ex) >= float(rules["excess_min"])
    pos_nov = _finite(nov_ex) and float(nov_ex) > 0.0
    tail_ok = _finite(tail_ex) and float(tail_ex) > 0.0
    year_ok = _finite(year_share) and float(year_share) >= float(rules["year_share_min"])
    median_ok = bool(metrics.get("ov5_median_positive")) and bool(
        metrics.get("ov5_excess_median_positive")
    )
    trimmed_ok = bool(metrics.get("ov5_trimmed_positive"))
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
        "ov5_excess": ov_ex,
        "worth_portfolio_validation": worth,
    }

"""Phase 4.1 frozen market-regime information spec. Classes frozen before lookup."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.research.arena.trading_spec_v2 import S9_SIGNALS_FROZEN, SELECTION_SHA_FROZEN

REQUIRED_HEAD = "97bd52d3d03486aa9b174a25f8b3fabdcf9d2cb6"
SPEC_FILENAME = "market_regime_information_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
FAMILIES = (
    "STRONG_REGIME_INFORMATION",
    "DOWNSIDE_ONLY",
    "RETURN_ONLY",
    "S9_SPECIFIC",
    "WEAK_OR_UNSTABLE",
    "INVALID",
)
WINDOWS = {
    "FULL": ("2017-01-01", "2026-08-18"),
    "DRAW": ("2022-01-17", "2023-10-23"),
    "POST": ("2023-10-24", "2026-08-18"),
}
REGIME_NAMES = ("BEAR", "NEUTRAL", "BULL")
MA120 = 120


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("study_id") != "market_regime_information_v1":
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
        "regime_mutation",
        "ma120_mutation",
        "ret20_mutation",
        "nav_optimization",
    ):
        if spec.get(key) != "forbidden":
            errors.append(f"{key} must stay forbidden")
    if spec.get("not_trading_arena_v3") is not True:
        errors.append("V3 must remain forbidden")
    if spec.get("attribution_frozen_before_returns") is not True:
        errors.append("classes must be frozen before returns")
    regime = spec.get("regime") or {}
    if int(regime.get("ma") or 0) != MA120:
        errors.append("MA120 mutated")
    if regime.get("used_as_filter") is not False:
        errors.append("regime must remain unused as a filter")
    if regime.get("bull") != "ew_close_gt_ma120_and_ew_ret20_gt_0":
        errors.append("bull definition mutated")
    if regime.get("bear") != "ew_close_lt_ma120_and_ew_ret20_lt_0":
        errors.append("bear definition mutated")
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


def _finite(value: object) -> bool:
    return value is not None and value == value


def classify_regime_information(spec: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    """Frozen A-F. Primary mean uses 20d non-overlap. Downside uses overlapping tails."""
    if metrics.get("invalid"):
        return {
            "primary": "INVALID",
            "hits": ["INVALID"],
            "mean_info": False,
            "downside_info": False,
            "s9_info": False,
            "year_ok": False,
            "cash_engine_enough": "INCONCLUSIVE",
        }
    rules = spec["evidence_rules"]
    mean_gap = metrics.get("nov_bull_minus_bear_mean20")
    p5_gap = metrics.get("ov_bear_minus_bull_p_le_m5")
    p10_gap = metrics.get("ov_bear_minus_bull_p_le_m10")
    dd_gap = metrics.get("ov_bear_minus_bull_worst_dd")
    year_share = metrics.get("year_bear_worse_mean_share")
    reverse_draw = bool(metrics.get("draw_mean_reverses"))
    reverse_post = bool(metrics.get("post_mean_reverses"))
    nov_n_ok = bool(metrics.get("nov_n_ok"))
    s9_gap = metrics.get("s9_bull_minus_bear_mean20")
    mean_info = (
        nov_n_ok
        and _finite(mean_gap)
        and float(mean_gap) >= float(rules["mean_gap_min"])
    )
    downside_info = False
    if _finite(p5_gap) and float(p5_gap) >= float(rules["downside_p5_gap_min"]):
        downside_info = True
    if _finite(p10_gap) and float(p10_gap) >= float(rules["downside_p10_gap_min"]):
        downside_info = True
    if _finite(dd_gap) and float(dd_gap) <= -float(rules["dd_gap_min"]):
        downside_info = True
    year_ok = _finite(year_share) and float(year_share) >= float(rules["year_share_min"])
    unstable = reverse_draw and reverse_post
    s9_info = _finite(s9_gap) and abs(float(s9_gap)) >= float(rules["s9_mean_gap_min"])
    hits: list[str] = []
    if mean_info and downside_info and year_ok and not unstable:
        hits.append("STRONG_REGIME_INFORMATION")
    if (not mean_info) and downside_info and not unstable:
        hits.append("DOWNSIDE_ONLY")
    if mean_info and (not downside_info) and year_ok and not unstable:
        hits.append("RETURN_ONLY")
    if s9_info and not mean_info and not downside_info:
        hits.append("S9_SPECIFIC")
    if unstable or (mean_info and not year_ok):
        hits.append("WEAK_OR_UNSTABLE")
    if not hits:
        hits.append("WEAK_OR_UNSTABLE")
    if "STRONG_REGIME_INFORMATION" in hits:
        primary = "STRONG_REGIME_INFORMATION"
    elif "DOWNSIDE_ONLY" in hits:
        primary = "DOWNSIDE_ONLY"
    elif "RETURN_ONLY" in hits:
        primary = "RETURN_ONLY"
    elif "S9_SPECIFIC" in hits:
        primary = "S9_SPECIFIC"
    else:
        primary = "WEAK_OR_UNSTABLE"
    cash = "NO"
    if primary in {"STRONG_REGIME_INFORMATION", "DOWNSIDE_ONLY"}:
        cash = "YES"
    elif primary == "RETURN_ONLY":
        cash = "INCONCLUSIVE"
    return {
        "primary": primary,
        "hits": hits,
        "mean_info": mean_info,
        "downside_info": downside_info,
        "s9_info": s9_info,
        "year_ok": year_ok,
        "cash_engine_enough": cash,
    }

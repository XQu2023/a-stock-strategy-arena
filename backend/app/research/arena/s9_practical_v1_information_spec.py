"""S9-PRACTICAL-V1 frozen A/B spec. Original S9 stays untouched."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.research.arena.trading_spec_v2 import S9_SIGNALS_FROZEN, SELECTION_SHA_FROZEN
from app.research.arena.trend_persistence_information_spec import WINDOWS as TREND_WINDOWS

REQUIRED_HEAD = "97bd52d3d03486aa9b174a25f8b3fabdcf9d2cb6"
SPEC_FILENAME = "s9_practical_v1_information_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
BARS_MIN = 120
RAW_CLOSE_MIN = 3.0
TDX_AMOUNT_YUAN = 50_000_000
TUSHARE_AMOUNT_THRESHOLD = 50_000
HORIZONS = (1, 2, 3, 5, 10, 20)
NOV_HORIZONS = (1, 2, 3, 5, 10, 20)
PRIMARY_HORIZON = 20
SECONDARY_HORIZON = 5
MFE_MAE_HORIZONS = (2, 3, 5, 10)
CROWD_HORIZONS = (2, 3, 5, 10)
WINDOWS = dict(TREND_WINDOWS)
WATERFALL_ORDER = ("bars120", "raw_close_gt3", "amount50m")
CROWD_QUINTILES = ("Q1", "Q2", "Q3", "Q4", "Q5")
IDENTITY_DAY = "2026-08-20"
IDENTITY_CASES = (
    ("300368.SZ", "汇金股份"),
    ("600821.SH", "金开新能"),
)
FORBIDDEN_KEYS = (
    "parameter_search",
    "portfolio_simulation",
    "holding_period_search",
    "nav_optimization",
    "cagr_mdd_optimization",
    "restore_1430",
    "s9_mutation",
    "s1_reopen",
    "b_mutation",
    "c_mutation",
    "h_mutation",
    "s9_plus_other_combo",
    "amount_cut_search",
    "price_cut_search",
    "bars_cut_search",
    "notld_approximation",
    "namelike_filter",
    "st_filter",
    "bj_filter",
    "board_filter",
    "mktcap_filter",
    "extra_liquidity_filter",
    "exit_rule_search",
    "position_sizing",
)
MASK_FALSE_KEYS = (
    "namelike_in_mask",
    "notld_in_mask",
    "st_in_mask",
    "bj_in_mask",
    "board_in_mask",
    "mktcap_in_mask",
    "extra_liquidity_in_mask",
)


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("study_id") != "s9_practical_v1_information_v1":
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
        errors.append("attribution must stay frozen before returns")
    original = spec.get("original_s9") or {}
    if original.get("must_not_mutate") is not True:
        errors.append("Original S9 must stay frozen")
    practical = spec.get("practical_v1") or {}
    if practical.get("overlay_only") is not True:
        errors.append("Practical must stay an overlay")
    if practical.get("subset_of_original_s9") is not True:
        errors.append("Practical must stay a subset of S9")
    if int(practical.get("bars_min") or 0) != BARS_MIN:
        errors.append("bars_min mutated")
    if abs(float(practical.get("raw_close_min") or 0) - RAW_CLOSE_MIN) > 1e-15:
        errors.append("C>3 mutated")
    if int(practical.get("tushare_amount_threshold") or 0) != TUSHARE_AMOUNT_THRESHOLD:
        errors.append("amount threshold mutated")
    if int(practical.get("tdx_amount_yuan") or 0) != TDX_AMOUNT_YUAN:
        errors.append("AMOUNT yuan mutated")
    if practical.get("raw_close_uses_unadjusted") is not True:
        errors.append("C>3 must use raw close")
    if practical.get("later_delisted_not_a_filter") is not True:
        errors.append("later_delisted must not be a filter")
    for key in MASK_FALSE_KEYS:
        if practical.get(key) is not False:
            errors.append(f"{key} must stay false")
    if tuple(practical.get("waterfall_order") or ()) != WATERFALL_ORDER:
        errors.append("waterfall order mutated")
    if spec.get("notld", {}).get("entered_ab") is not False:
        errors.append("NOTLD must not enter A/B")
    execution = spec.get("execution") or {}
    if execution.get("entry") != "D+1_OPEN":
        errors.append("entry must stay D+1 OPEN")
    if execution.get("restore_1430") is not False:
        errors.append("14:30 must not be restored")
    if spec.get("universe", {}).get("later_delisted_retained") is not True:
        errors.append("later-delisted must stay retained")
    if int(spec.get("primary_descriptive_horizon") or 0) != PRIMARY_HORIZON:
        errors.append("primary descriptive horizon mutated")
    if tuple(spec.get("horizons") or ()) != HORIZONS:
        errors.append("horizons mutated")
    if tuple(spec.get("mfe_mae_horizons") or ()) != MFE_MAE_HORIZONS:
        errors.append("mfe/mae horizons mutated")
    windows = spec.get("windows") or {}
    for name, (start, end) in WINDOWS.items():
        got = windows.get(name) or {}
        if got.get("start") != start or got.get("end") != end:
            errors.append(f"{name} window mutated")
    crowding = spec.get("crowding") or {}
    if crowding.get("method") != "average_rank_quintiles":
        errors.append("crowding quintile method mutated")
    if tuple(crowding.get("quintiles") or ()) != CROWD_QUINTILES:
        errors.append("crowding quintiles mutated")
    if crowding.get("extreme_rule") != "daily_n >= p95_of_signal_days":
        errors.append("extreme crowding rule mutated")
    if crowding.get("not_a_market_filter") is not True:
        errors.append("crowding must not become a market filter")
    ident = spec.get("identity_check") or {}
    if ident.get("calendar_day") != IDENTITY_DAY:
        errors.append("identity day mutated")
    names = tuple(
        (row.get("symbol"), row.get("name")) for row in (ident.get("names") or [])
    )
    if names != IDENTITY_CASES:
        errors.append("identity names mutated")
    if ident.get("must_not_change_parameters") is not True:
        errors.append("identity check must not change parameters")
    return errors


def require_valid_spec(path: Path | None = None) -> dict[str, Any]:
    spec = load_spec(path)
    errors = validate_spec(spec)
    if errors:
        raise RuntimeError("; ".join(errors))
    return spec

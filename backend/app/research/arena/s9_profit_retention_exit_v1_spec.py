"""S9 profit-retention exit V1. Rules frozen before returns. No grid."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.research.arena.s9_practical_v1_information_spec import WINDOWS as PRACTICAL_WINDOWS
from app.research.arena.trading_spec_v2 import S9_SIGNALS_FROZEN, SELECTION_SHA_FROZEN

REQUIRED_HEAD = "97bd52d3d03486aa9b174a25f8b3fabdcf9d2cb6"
SPEC_FILENAME = "s9_profit_retention_exit_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
MAX_HORIZON = 20
MFE_MARKS = (1, 2, 3, 5, 10, 20)
ARM = 0.05
GB_HALF = 0.5
GB_TWOTHIRDS = 2.0 / 3.0
KEEP_HALF = 0.5
TOP10_KEEP_MIN = 0.70
WINDOWS = {
    **dict(PRACTICAL_WINDOWS),
    "Y2017_2020": ("2017-01-01", "2020-12-31"),
    "Y2021_2023": ("2021-01-01", "2023-12-31"),
    "Y2024_2026": ("2024-01-01", "2026-08-18"),
}
RULE_IDS = (
    "BASE_D2_CLOSE",
    "BASE_D3_CLOSE",
    "BASE_D5_CLOSE",
    "BASE_D10_CLOSE",
    "BASE_D20_CLOSE",
    "GB_ARM5_HALF",
    "GB_ARM5_TWOTHIRDS",
    "STRUCT_ARM5_BREAK_LOW",
    "FAIL_KEEP_HALF",
    "STATE_D2_ARM5_ELSE_D5",
    "STATE_D3_ARM5_ELSE_D10",
)
FAMILIES = (
    "A_BASELINE",
    "B_GIVEBACK",
    "C_STRUCTURE",
    "D_FAILED_STRENGTH",
    "E_TIME_STATE",
)
FORBIDDEN_KEYS = (
    "parameter_search",
    "exit_rule_search",
    "holding_period_search",
    "portfolio_simulation",
    "position_sizing",
    "nav_optimization",
    "cagr_mdd_optimization",
    "s9_mutation",
    "practical_threshold_search",
    "restore_1430",
    "s9_plus_other_combo",
)


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("study_id") != "s9_profit_retention_exit_v1":
        errors.append("study_id mutated")
    if spec.get("required_head") != REQUIRED_HEAD:
        errors.append("required HEAD mutated")
    if spec.get("selection_arena_v1_sha256") != SELECTION_SHA_FROZEN:
        errors.append("selection SHA mutated")
    if int(spec.get("s9_signals_frozen") or 0) != S9_SIGNALS_FROZEN:
        errors.append("S9 freeze mutated")
    for key in FORBIDDEN_KEYS:
        if spec.get(key) != "forbidden":
            errors.append(f"{key} must stay forbidden")
    if spec.get("not_maximize_return_or_win_rate") is not True:
        errors.append("must not maximize return/win rate")
    if spec.get("entry") != "D+1_OPEN":
        errors.append("entry must stay D+1 OPEN")
    if abs(float(spec.get("meaningful_profit") or 0) - ARM) > 1e-15:
        errors.append("meaningful profit mutated")
    if spec.get("pcr_undefined_if_mfe_le_0") is not True:
        errors.append("PCR undefined rule mutated")
    if int(spec.get("path", {}).get("max_horizon") or 0) != MAX_HORIZON:
        errors.append("path horizon mutated")
    if tuple(spec.get("path", {}).get("mfe_marks") or ()) != MFE_MARKS:
        errors.append("mfe marks mutated")
    rules = spec.get("rules") or []
    got_ids = tuple(row.get("id") for row in rules)
    if got_ids != RULE_IDS:
        errors.append("rule set mutated")
    if len(rules) != len(RULE_IDS):
        errors.append("rule count mutated")
    if tuple(spec.get("families") or ()) != FAMILIES:
        errors.append("families mutated")
    practical = spec.get("practical_v1") or {}
    if int(practical.get("tushare_amount_threshold") or 0) != 50_000:
        errors.append("Practical amount mutated")
    if spec.get("universe", {}).get("no_new_filters") is not True:
        errors.append("must not add universe filters")
    gates = spec.get("oos_freeze_gates") or {}
    if abs(float(gates.get("top10_keep_min") or 0) - TOP10_KEEP_MIN) > 1e-15:
        errors.append("top10 keep min mutated")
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

"""S9 Forward OOS V1 spec. Recording system only. Frozen strategy untouched."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from app.research.arena.s9_practical_v1_information_spec import (
    BARS_MIN,
    RAW_CLOSE_MIN,
    TDX_AMOUNT_YUAN,
    TUSHARE_AMOUNT_THRESHOLD,
)
from app.research.arena.trading_spec_v2 import S9_SIGNALS_FROZEN, SELECTION_SHA_FROZEN

REQUIRED_HEAD = "97bd52d3d03486aa9b174a25f8b3fabdcf9d2cb6"
SPEC_FILENAME = "s9_forward_oos_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
STUDY_ID = "s9_forward_oos_v1"
FROZEN_HISTORICAL_END = date(2026, 8, 18)
ENTRY = "D+1_OPEN"
BASELINE = "D+20_CLOSE"
HORIZONS = (2, 5, 10, 20)
N_CUT = 50
EPISODE_GAP = 5
N50_H1 = "frozen_candidate_hypothesis_only"
HISTORICAL_N50_EPISODES = 16
HISTORICAL_N50_DAYS = 36
HISTORICAL_LAST_N50_T0 = date(2026, 7, 9)
PROBE_SYMBOLS = (
    "600000.SH",
    "000001.SZ",
    "300750.SZ",
    "601318.SH",
    "000858.SZ",
)
FORBIDDEN_KEYS = (
    "parameter_search",
    "threshold_search",
    "n50_h1_reoptimization",
    "exit_optimization",
    "position_sizing",
    "portfolio_simulation",
    "nav_optimization",
    "cagr_mdd_optimization",
    "s9_mutation",
    "practical_v1_mutation",
    "new_filters",
    "leverage",
    "commit",
    "push",
)


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("study_id") != STUDY_ID:
        errors.append("study_id mutated")
    if spec.get("required_head") != REQUIRED_HEAD:
        errors.append("required HEAD mutated")
    if spec.get("selection_arena_v1_sha256") != SELECTION_SHA_FROZEN:
        errors.append("selection spec SHA mutated")
    if int(spec.get("s9_signals_frozen") or 0) != S9_SIGNALS_FROZEN:
        errors.append("S9 freeze mutated")
    if spec.get("s9") != "UNCHANGED":
        errors.append("S9 must stay unchanged")
    if spec.get("recording_and_validation_only") is not True:
        errors.append("must stay a recording system")
    if spec.get("not_trading_arena_v3") is not True:
        errors.append("V3 must remain forbidden")
    if spec.get("dynamic_exit_research") != "closed":
        errors.append("dynamic exit research must stay closed")
    if spec.get("same_day_ranking_research") != "closed":
        errors.append("same-day ranking must stay closed")
    if spec.get("entry") != ENTRY:
        errors.append("entry must stay D+1 OPEN")
    if spec.get("baseline") != BASELINE:
        errors.append("baseline must stay D+20 CLOSE")
    if tuple(spec.get("horizons") or ()) != HORIZONS:
        errors.append("horizons mutated")
    if int(spec.get("n_cut") or 0) != N_CUT:
        errors.append("N>50 cut mutated")
    if int(spec.get("episode_gap") or 0) != EPISODE_GAP:
        errors.append("episode gap mutated")
    if spec.get("n_gt_50_h1") != N50_H1:
        errors.append("N>50 H1 must stay frozen")
    if spec.get("frozen_historical_end") != FROZEN_HISTORICAL_END.isoformat():
        errors.append("frozen historical end mutated")
    if spec.get("do_not_mock_missing_bars") is not True:
        errors.append("must not mock missing bars")
    if spec.get("do_not_rewrite_signal_records") is not True:
        errors.append("must not rewrite signal records")
    if spec.get("matured_observations_only") is not True:
        errors.append("scoreboard must stay matured-only")
    if spec.get("no_early_judgment") is not True:
        errors.append("no early judgment must stay on")
    hist = spec.get("historical_development") or {}
    if hist.get("label") != "NOT_FORWARD_OOS":
        errors.append("historical development must stay labeled separate")
    if int(hist.get("n50_g5_episodes") or 0) != HISTORICAL_N50_EPISODES:
        errors.append("historical episode count mutated")
    if hist.get("last_n50_t0") != HISTORICAL_LAST_N50_T0.isoformat():
        errors.append("historical last N>50 T0 mutated")
    if hist.get("do_not_mix_with_forward_scoreboard") is not True:
        errors.append("must not mix historical with forward")
    practical = spec.get("practical_v1") or {}
    if int(practical.get("bars_min") or 0) != BARS_MIN:
        errors.append("bars_min mutated")
    if abs(float(practical.get("raw_close_min") or 0) - RAW_CLOSE_MIN) > 1e-15:
        errors.append("C>3 mutated")
    if int(practical.get("tushare_amount_threshold") or 0) != TUSHARE_AMOUNT_THRESHOLD:
        errors.append("amount threshold mutated")
    if int(practical.get("tdx_amount_yuan") or 0) != TDX_AMOUNT_YUAN:
        errors.append("AMOUNT yuan mutated")
    for key in FORBIDDEN_KEYS:
        if spec.get(key) != "forbidden":
            errors.append(f"{key} must stay forbidden")
    return errors


def require_valid_spec(path: Path | None = None) -> dict[str, Any]:
    spec = load_spec(path)
    errors = validate_spec(spec)
    if errors:
        raise RuntimeError("; ".join(errors))
    return spec

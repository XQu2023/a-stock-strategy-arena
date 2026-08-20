"""Frozen Exitability Risk Study V1 specification. Do not mutate after the discovery run."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from app.research.arena.selection_spec import spec_sha256 as selection_spec_sha256
from app.research.arena.trading_spec import spec_sha256 as trading_v1_spec_sha256
from app.research.arena.trading_spec_v2 import (
    SELECTION_SHA_FROZEN,
    TRADING_V1_SHA_FROZEN,
)
from app.research.arena.trading_spec_v2 import spec_sha256 as trading_v2_spec_sha256

SPEC_FILENAME = "exitability_risk_study_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
REQUIRED_HEAD = "dfd9b00482623bb12a9d1e77fb398cab764fd1ad"
TRADING_V2_SHA_FROZEN = "2900c36a39342ea3b8b06393b69a7d998afa5985377e1ca4335687b9f62cb770"
PRIMARY_HORIZON = 120
HORIZONS = (20, 60, 120)
TRAIN_YEARS = frozenset(range(2017, 2022))
FORWARD_YEARS = frozenset(range(2022, 2027))
MAX_RSS_STOP_MB = 4096.0
PEAK_RSS_TARGET_MB = 2048.0
LOT_SIZE = 100
INITIAL_CAPITAL = 100_000.0
KNOWN_CASES = ("002827.SZ", "002296.SZ")
LABELS = ("L0", "L1", "L2", "L3", "L4")
BOARDS = ("main", "chinext", "star", "bj")
CONTINUOUS_FEATURES = (
    "amount_d", "volume_d", "turnover_rate_d", "turnover_rate_f_d",
    "amount_med5", "amount_med20", "turnover_med5", "turnover_med20",
    "amount_d_over_med20", "amount_med5_over_med20",
    "ret_d_raw", "ret5_adj", "ret20_adj",
    "dist_limit_up", "dist_limit_down",
    "n_limit_up_5", "n_limit_up_20", "n_limit_down_5", "n_limit_down_20",
    "n_one_price_5", "n_one_price_20",
    "range_mean_5", "range_mean_20", "mdd_20",
    "n_suspend_events_20", "n_suspend_events_60", "n_suspend_events_120",
    "n_suspend_sessions_20", "n_suspend_sessions_60", "n_suspend_sessions_120",
    "sessions_since_suspend",
    "n_st_sessions_20", "n_st_sessions_60", "n_st_sessions_120",
    "st_enter_20", "st_exit_20",
    "circ_mv_d", "total_mv_d", "circ_mv_pct_d", "total_mv_pct_d",
    "close_d", "open_d", "lot_value_d", "lot_value_over_100k",
    "sessions_listed",
)
CATEGORICAL_FEATURES = ("st_status_d", "board", "selector")
FORBIDDEN_PREDICTORS = (
    "later_delisted", "future_delist", "future_st", "future_suspend",
    "blocked_sell_sessions", "label", "root_cause",
)

REASON_LIMIT_DOWN = 1
REASON_SUSPENSION = 2
REASON_ST = 3
REASON_DELISTING = 4
REASON_LIFECYCLE = 5
REASON_DATA_UNKNOWN = 6
REASON_TRADABLE = 0


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def spec_sha256(path: Path | None = None) -> str:
    return hashlib.sha256((path or SPEC_PATH).read_bytes()).hexdigest()


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("study_id") != "exitability_risk_study_v1":
        errors.append("study_id mutated")
    if spec.get("parameter_search") != "forbidden":
        errors.append("parameter_search must be forbidden")
    if spec.get("strategy_filter") != "forbidden":
        errors.append("strategy_filter must be forbidden")
    if spec.get("portfolio_rerun") != "forbidden":
        errors.append("portfolio_rerun must be forbidden")
    if spec.get("required_head") != REQUIRED_HEAD:
        errors.append("required HEAD mutated")
    if spec.get("selection_arena_v1_sha256") != SELECTION_SHA_FROZEN:
        errors.append("selection SHA mutated")
    if spec.get("trading_arena_v1_sha256") != TRADING_V1_SHA_FROZEN:
        errors.append("trading V1 SHA mutated")
    if spec.get("trading_arena_v2_spec_sha256") != TRADING_V2_SHA_FROZEN:
        errors.append("trading V2 SHA mutated")
    labels = spec.get("labels") or {}
    if labels.get("primary_horizon") != PRIMARY_HORIZON:
        errors.append("primary horizon mutated")
    if tuple(labels.get("horizons_sessions") or ()) != HORIZONS:
        errors.append("horizons mutated")
    classes = labels.get("classes") or {}
    if (classes.get("L4_EXTREME_BLOCK") or {}).get("blocked_sell_sessions_min") != 61:
        errors.append("L4 threshold mutated")
    if spec.get("population", {}).get("survivorship_filter") != "forbidden":
        errors.append("survivorship filter enabled")
    return errors


def require_valid_spec(path: Path | None = None) -> dict[str, Any]:
    spec = load_spec(path)
    errors = validate_spec(spec)
    if errors:
        raise RuntimeError("; ".join(errors))
    if selection_spec_sha256() != SELECTION_SHA_FROZEN:
        raise RuntimeError("selection spec SHA drifted")
    if trading_v1_spec_sha256() != TRADING_V1_SHA_FROZEN:
        raise RuntimeError("trading V1 spec SHA drifted")
    if trading_v2_spec_sha256() != TRADING_V2_SHA_FROZEN:
        raise RuntimeError("trading V2 spec SHA drifted")
    return spec


def label_from_blocked(blocked: int, *, unresolved: bool) -> str:
    if unresolved or blocked >= 61:
        return "L4"
    if blocked >= 21:
        return "L3"
    if blocked >= 6:
        return "L2"
    if blocked >= 1:
        return "L1"
    return "L0"

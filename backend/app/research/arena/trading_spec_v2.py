"""Frozen Trading Arena V2 specification. Do not mutate after the discovery run."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from app.research.arena.selection_spec import SPEC_PATH as SELECTION_SPEC_PATH
from app.research.arena.selection_spec import spec_sha256 as selection_spec_sha256
from app.research.arena.trading_spec import (
    FEES_PCT,
    INITIAL_CAPITAL,
    LOT_SIZE,
    MAX_DD,
    MAX_EXPOSURE,
    SLIPPAGE_BPS,
)
from app.research.arena.trading_spec import SPEC_PATH as TRADING_V1_SPEC_PATH
from app.research.arena.trading_spec import spec_sha256 as trading_v1_spec_sha256

SPEC_FILENAME = "trading_arena_v2_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
SELECTION_SHA_FROZEN = "96ee738e43886dd79199b15bc6c966022f8ce53b615726d5115d15cfb77c1cb2"
TRADING_V1_SHA_FROZEN = "209ae5a9194ff992694eecd57766509ed269baa8cde006b17bbc993985d4e8e1"
S9_SIGNALS_FROZEN = 28140
S1_SIGNALS_FROZEN = 990977
HASH_SEED = 20170103
ALLOWED_TIERS = (0.05, 0.10)
MAX_RSS_STOP_MB = 4096.0
PEAK_RSS_TARGET_MB = 2048.0
CAPACITY_REASONS = (
    "NO_CASH",
    "MAX_POSITIONS",
    "THROTTLE",
    "ALREADY_HELD",
    "LIMIT_UP",
    "INELIGIBLE",
)

S9_STRUCTURES = ("S9-A", "S9-B", "S9-C", "S9-D", "S9-E")
S1_STRUCTURES = ("S1-A", "S1-B", "S1-C", "S1-D", "S1-E")
MATCHED_PAIRS = (("S9-B", "S9-D"), ("S9-C", "S9-E"), ("S1-B", "S1-D"), ("S1-C", "S1-E"))

__all__ = [
    "ALLOWED_TIERS",
    "CAPACITY_REASONS",
    "FEES_PCT",
    "HASH_SEED",
    "INITIAL_CAPITAL",
    "LOT_SIZE",
    "MATCHED_PAIRS",
    "MAX_DD",
    "MAX_EXPOSURE",
    "MAX_RSS_STOP_MB",
    "PEAK_RSS_TARGET_MB",
    "S1_SIGNALS_FROZEN",
    "S1_STRUCTURES",
    "S9_SIGNALS_FROZEN",
    "S9_STRUCTURES",
    "SELECTION_SHA_FROZEN",
    "SLIPPAGE_BPS",
    "SPEC_PATH",
    "TRADING_V1_SHA_FROZEN",
    "load_spec",
    "require_valid_spec",
    "spec_sha256",
    "structure_config",
    "validate_spec",
]


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def spec_sha256(path: Path | None = None) -> str:
    return hashlib.sha256((path or SPEC_PATH).read_bytes()).hexdigest()


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("arena_id") != "trading_arena_v2":
        errors.append("arena_id mutated")
    if spec.get("parameter_search") != "forbidden":
        errors.append("parameter_search must be forbidden")
    if spec.get("regime_filter") != "forbidden":
        errors.append("regime filter enabled")
    if spec.get("selection_mutation") != "forbidden":
        errors.append("selection mutation allowed")
    if spec.get("threshold_optimization_against_nav_mdd") != "forbidden":
        errors.append("NAV/MDD optimization allowed")
    if spec.get("selectors") != ["S9", "S1"]:
        errors.append("selector set mutated")
    if spec.get("selection_arena_v1_sha256") != SELECTION_SHA_FROZEN:
        errors.append("selection spec SHA mutated")
    if spec.get("trading_arena_v1_sha256") != TRADING_V1_SHA_FROZEN:
        errors.append("trading V1 spec SHA mutated")
    if selection_spec_sha256(SELECTION_SPEC_PATH) != SELECTION_SHA_FROZEN:
        errors.append("selection spec file SHA drifted")
    if trading_v1_spec_sha256(TRADING_V1_SPEC_PATH) != TRADING_V1_SHA_FROZEN:
        errors.append("trading V1 spec file SHA drifted")
    frozen = spec.get("frozen_signals") or {}
    if int(frozen.get("S9") or 0) != S9_SIGNALS_FROZEN:
        errors.append("S9 frozen count mutated")
    if int(frozen.get("S1") or 0) != S1_SIGNALS_FROZEN:
        errors.append("S1 frozen count mutated")
    costs = spec.get("costs") or {}
    if costs.get("stamp_tax_pct") is not None:
        errors.append("stamp tax invented")
    if costs.get("fees_pct") != FEES_PCT:
        errors.append("commission mutated")
    if costs.get("slippage_bps") != SLIPPAGE_BPS:
        errors.append("slippage mutated")
    if costs.get("unchanged_from_v1") is not True:
        errors.append("V1 cost freeze missing")
    sizes = spec.get("position_sizes") or {}
    if sizes.get("allowed") != ["P5", "P10"]:
        errors.append("position size set mutated")
    if float((sizes.get("P5") or {}).get("tier") or 0) != 0.05:
        errors.append("P5 mutated")
    if float((sizes.get("P10") or {}).get("tier") or 0) != 0.10:
        errors.append("P10 mutated")
    if int((sizes.get("P5") or {}).get("max_simultaneous_positions") or 0) != 20:
        errors.append("P5 max positions mutated")
    if int((sizes.get("P10") or {}).get("max_simultaneous_positions") or 0) != 10:
        errors.append("P10 max positions mutated")
    if (spec.get("s9") or {}).get("selection") != "exact Selection Arena V1 S9 mask":
        errors.append("S9 selection unfrozen")
    if (spec.get("s1") or {}).get("selection") != "exact Selection Arena V1 S1 mask":
        errors.append("S1 selection unfrozen")
    if (spec.get("s9") or {}).get("entry") != "E1":
        errors.append("S9 entry mutated")
    if (spec.get("s1") or {}).get("entry") != "E1":
        errors.append("S1 entry mutated")
    if (spec.get("s9") or {}).get("primary_exit") != "X7":
        errors.append("S9 primary exit mutated")
    if (spec.get("s9") or {}).get("control_exit") != "X3":
        errors.append("S9 control exit mutated")
    if (spec.get("s1") or {}).get("exit") != "X1":
        errors.append("S1 exit mutated")
    if spec.get("hash_seed") != HASH_SEED:
        errors.append("hash seed mutated")
    if (spec.get("execution") or {}).get("no_d2_chase") is not True:
        errors.append("D+2 chase enabled")
    structures = spec.get("portfolio_structures") or {}
    if tuple(structures) != S9_STRUCTURES + S1_STRUCTURES:
        errors.append("portfolio structure set mutated")
    if (spec.get("s9") or {}).get("throttle_semantics") != "fill_cap_walk_priority":
        errors.append("S9 throttle semantics mutated")
    return errors


def require_valid_spec(path: Path | None = None) -> dict[str, Any]:
    spec = load_spec(path)
    errors = validate_spec(spec)
    if errors:
        raise RuntimeError("; ".join(errors))
    return spec


def structure_config(structure_id: str, spec: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = spec or load_spec()
    row = (payload.get("portfolio_structures") or {}).get(structure_id)
    if not row:
        raise KeyError(structure_id)
    size = (payload.get("position_sizes") or {})[row["position"]]
    return {
        "structure_id": structure_id,
        "selector": row["selector"],
        "priority": row["priority"],
        "position_id": row["position"],
        "tier": float(size["tier"]),
        "max_positions": int(size["max_simultaneous_positions"]),
        "throttle_new_per_signal_date": row.get("throttle_new_per_signal_date"),
        "exits": list(row["exits"]),
    }

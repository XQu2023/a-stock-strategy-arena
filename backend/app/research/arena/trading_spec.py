"""Frozen Trading Arena V1 specification. Do not mutate after the discovery run."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from app.research.arena.selection_spec import SPEC_PATH as SELECTION_SPEC_PATH
from app.research.arena.selection_spec import spec_sha256 as selection_spec_sha256

SPEC_FILENAME = "trading_arena_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
SELECTION_SHA_FROZEN = "96ee738e43886dd79199b15bc6c966022f8ce53b615726d5115d15cfb77c1cb2"
INITIAL_CAPITAL = 100000.0
LOT_SIZE = 100
MAX_EXPOSURE = 1.0
MAX_DD = 0.30
ALLOWED_TIERS = (0.2, 0.3, 0.5)
FEES_PCT = 0.0002
SLIPPAGE_BPS = 5.0
STAMP_TAX_PCT = None
ENTRY_ARENA_SIZE = 0.20


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def spec_sha256(path: Path | None = None) -> str:
    return hashlib.sha256((path or SPEC_PATH).read_bytes()).hexdigest()


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("arena_id") != "trading_arena_v1":
        errors.append("arena_id mutated")
    if spec.get("parameter_search") != "forbidden":
        errors.append("parameter_search must be forbidden")
    if spec.get("regime_filter") != "forbidden":
        errors.append("regime filter enabled")
    if spec.get("selection_mutation") != "forbidden":
        errors.append("selection mutation allowed")
    if spec.get("selectors") != ["S9", "S1"]:
        errors.append("selector set mutated")
    if spec.get("selection_arena_v1_sha256") != SELECTION_SHA_FROZEN:
        errors.append("selection spec SHA mutated")
    if selection_spec_sha256(SELECTION_SPEC_PATH) != SELECTION_SHA_FROZEN:
        errors.append("selection spec file SHA drifted")
    costs = spec.get("costs") or {}
    if costs.get("stamp_tax_pct") is not None:
        errors.append("stamp tax invented")
    if costs.get("fees_pct") != FEES_PCT:
        errors.append("commission mutated")
    if costs.get("slippage_bps") != SLIPPAGE_BPS:
        errors.append("slippage mutated")
    if (spec.get("s9") or {}).get("selection") != "exact Selection Arena V1 S9 mask":
        errors.append("S9 selection unfrozen")
    if (spec.get("s1") or {}).get("selection") != "exact Selection Arena V1 S1 mask":
        errors.append("S1 selection unfrozen")
    return errors


def require_valid_spec(path: Path | None = None) -> dict[str, Any]:
    spec = load_spec(path)
    errors = validate_spec(spec)
    if errors:
        raise RuntimeError("; ".join(errors))
    return spec

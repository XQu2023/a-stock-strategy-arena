"""Frozen Exitability Tail-Gate V1 spec helpers. Thresholds are filled at train freeze."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from app.research.arena.exitability_spec import (
    CONTINUOUS_FEATURES,
    REQUIRED_HEAD,
    TRADING_V2_SHA_FROZEN,
)
from app.research.arena.trading_spec_v2 import SELECTION_SHA_FROZEN, TRADING_V1_SHA_FROZEN

SPEC_FILENAME = "exitability_tail_gate_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
PHASE_36_SHA = "ed73918fe57bc4cfabe1f5ca0dcb4c5508100ebce5e745310c7c0ba34640e2d8"
S9_REP = {"structure": "S9-A", "entry": "E1", "exit": "X7", "sizing": "P5"}
S1_REP = {"structure": "S1-A", "entry": "E1", "exit": "X1", "sizing": "P5"}
G1_PERCENTILE = 0.90
G2_PERCENTILE = 0.95
HYGIENE_DROPPED = ("sessions_since_suspend",)
GATE_FEATURES = tuple(name for name in CONTINUOUS_FEATURES if name not in HYGIENE_DROPPED)
SUCCESS_L4_REDUCTION = 0.50
SUCCESS_EDGE_RETENTION = 0.70
SUCCESS_MDD_RELATIVE = 0.20


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def spec_sha256(path: Path | None = None) -> str:
    return hashlib.sha256((path or SPEC_PATH).read_bytes()).hexdigest()


def frozen_thresholds(p_train: np.ndarray) -> tuple[float, float]:
    """Highest 10% / 5% of training scores. No forward peek."""
    if p_train.size == 0:
        raise ValueError("empty training scores")
    t1 = float(np.quantile(p_train, G1_PERCENTILE))
    t2 = float(np.quantile(p_train, G2_PERCENTILE))
    return t1, t2


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("study_id") != "exitability_tail_gate_v1":
        errors.append("study_id mutated")
    if spec.get("common_model") is not True:
        errors.append("common_model required")
    if spec.get("separate_s9_s1_models") != "forbidden":
        errors.append("separate models must be forbidden")
    if spec.get("parameter_search") != "forbidden":
        errors.append("parameter_search must be forbidden")
    if spec.get("required_head") != REQUIRED_HEAD:
        errors.append("required HEAD mutated")
    if spec.get("phase_3_6_spec_sha256") != PHASE_36_SHA:
        errors.append("Phase 3.6 SHA mutated")
    if spec.get("selection_arena_v1_sha256") != SELECTION_SHA_FROZEN:
        errors.append("selection SHA mutated")
    if spec.get("trading_arena_v1_sha256") != TRADING_V1_SHA_FROZEN:
        errors.append("trading V1 SHA mutated")
    if spec.get("trading_arena_v2_spec_sha256") != TRADING_V2_SHA_FROZEN:
        errors.append("trading V2 SHA mutated")
    gates = spec.get("gates") or {}
    if (gates.get("G1") or {}).get("train_percentile") != G1_PERCENTILE:
        errors.append("G1 percentile mutated")
    if (gates.get("G2") or {}).get("train_percentile") != G2_PERCENTILE:
        errors.append("G2 percentile mutated")
    t1 = (gates.get("G1") or {}).get("threshold")
    t2 = (gates.get("G2") or {}).get("threshold")
    if not isinstance(t1, (int, float)) or not isinstance(t2, (int, float)):
        errors.append("numeric thresholds missing")
    dropped = tuple(spec.get("hygiene_dropped_features") or ())
    if dropped != HYGIENE_DROPPED:
        errors.append("hygiene drop list mutated")
    if "sessions_since_suspend" in (spec.get("model_features") or []):
        errors.append("sessions_since_suspend must stay dropped")
    reps = spec.get("representatives") or {}
    if (reps.get("S9") or {}).get("structure") != S9_REP["structure"]:
        errors.append("S9 representative mutated")
    if (reps.get("S9") or {}).get("exit") != S9_REP["exit"]:
        errors.append("S9 exit mutated")
    if (reps.get("S1") or {}).get("structure") != S1_REP["structure"]:
        errors.append("S1 representative mutated")
    success = spec.get("success_criteria") or {}
    if success.get("l4_reduction_min") != SUCCESS_L4_REDUCTION:
        errors.append("L4 reduction criterion mutated")
    if success.get("edge_retention_20d_min") != SUCCESS_EDGE_RETENTION:
        errors.append("edge retention criterion mutated")
    if success.get("mdd_relative_improvement_min") != SUCCESS_MDD_RELATIVE:
        errors.append("MDD criterion mutated")
    classification = spec.get("classification") or {}
    if classification.get("A") != "TAIL_GATE_VALIDATED":
        errors.append("classification A mutated")
    if classification.get("A_requires_both_selectors_same_gate") is not True:
        errors.append("A must require both selectors on the same gate")
    return errors


def require_valid_spec(path: Path | None = None) -> dict[str, Any]:
    spec = load_spec(path)
    errors = validate_spec(spec)
    if errors:
        raise RuntimeError("; ".join(errors))
    return spec


def write_spec(payload: dict[str, Any], path: Path | None = None) -> str:
    dest = path or SPEC_PATH
    errors = validate_spec(payload)
    if errors:
        raise RuntimeError("; ".join(errors))
    text = json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if dest.exists():
        existing = spec_sha256(dest)
        if existing != digest:
            raise RuntimeError("Phase 3.7 spec already frozen; refusing mutation")
        return existing
    dest.write_text(text, encoding="utf-8")
    return spec_sha256(dest)

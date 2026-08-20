"""Frozen Selection Arena V1 specification. Do not mutate after the discovery run."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

SPEC_FILENAME = "selection_arena_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
ENGINE_IDS = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9")
CONTROL_IDS = ("S0",)
ALL_IDS = CONTROL_IDS + ENGINE_IDS
HORIZONS = (5, 10, 20, 40)
MIN_HISTORY_SESSIONS = 61
RANDOM_SEED = 20170103
UNIVERSE_SHA = "82195429eb7a73c993e9bf4a2f204aac30cc8d6613f7f86880bc8c1df95732b7"


def canonical_spec_text(spec: dict[str, Any] | None = None) -> str:
    payload = spec if spec is not None else json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"


def load_spec(path: Path | None = None) -> dict[str, Any]:
    target = path or SPEC_PATH
    return json.loads(target.read_text(encoding="utf-8"))


def spec_sha256(path: Path | None = None) -> str:
    target = path or SPEC_PATH
    return hashlib.sha256(target.read_bytes()).hexdigest()


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("arena_id") != "selection_arena_v1":
        errors.append("arena_id mutated")
    if spec.get("parameter_search") != "forbidden":
        errors.append("parameter_search must be forbidden")
    if spec.get("portfolio_simulation") != "forbidden":
        errors.append("portfolio_simulation must be forbidden")
    window = spec.get("research_window") or {}
    if window.get("start") != "2017-01-01" or window.get("end") != "2026-08-18":
        errors.append("research window mutated")
    uni = spec.get("universe") or {}
    if uni.get("survivorship_filter") != "forbidden":
        errors.append("survivorship filter enabled")
    if uni.get("sha256") != UNIVERSE_SHA:
        errors.append("universe SHA mutated")
    if int(spec.get("min_history_sessions") or 0) != MIN_HISTORY_SESSIONS:
        errors.append("min history mutated")
    engines = spec.get("engines") or {}
    if tuple(engines) != ENGINE_IDS:
        errors.append("engine set mutated")
    s3 = engines.get("S3") or {}
    if float(s3.get("circ_mv_percentile_max") or 0) != 0.20:
        errors.append("S3 circ_mv threshold mutated")
    if float(s3.get("rs20_percentile_min") or 0) != 0.80:
        errors.append("S3 strength threshold mutated")
    s4 = engines.get("S4") or {}
    if float(s4.get("impulse_min") or 0) != 0.20:
        errors.append("S4 impulse mutated")
    if spec.get("s0", {}).get("seed") != RANDOM_SEED:
        errors.append("S0 seed mutated")
    return errors


def require_valid_spec(path: Path | None = None) -> dict[str, Any]:
    spec = load_spec(path)
    errors = validate_spec(spec)
    if errors:
        raise RuntimeError("; ".join(errors))
    return spec

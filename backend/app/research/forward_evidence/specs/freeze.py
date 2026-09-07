"""Build and persist immutable diagnostic freeze specs from Day 2 source."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.research.forward_evidence.atomic import atomic_write_bytes
from app.research.forward_evidence.constants import (
    DISCOVERY_CUTOFF,
    FREEZE_TIMESTAMP,
    ORIGIN_D2_03,
    ORIGIN_D2_10,
    SPEC_D2_03,
    SPEC_D2_10,
    STATUS_FROZEN_DIAGNOSTIC,
)
from app.research.forward_evidence.hashes import sha256_canonical
from app.research.forward_evidence.specs.source_consistency import (
    FreezeSourceMismatch,
    check_freeze_against_source,
    check_source_consistency,
)

SPEC_DIR = Path(__file__).resolve().parent

HUMAN_NAMES = {
    SPEC_D2_10: "S9 D+3 range versus pre-signal range (identification only)",
    SPEC_D2_03: "S9 D+3 close versus known path high (identification only)",
}

# Source-accurate formulas. Do not "clean up" Day 2 implementation details.
EXACT_FORMULAS = {
    ORIGIN_D2_10: (
        "Signal date T is the S9 signal session. D+1, D+2, D+3 are the next three "
        "A-share trading sessions after T (path columns k=0,1,2). "
        "observed_range = adj_high - adj_low. "
        "numerator = nanmean(observed_range on D+1..D+3). "
        "denominator = mean of finite observed_range on sessions "
        "max(0, signal_row-4) .. signal_row inclusive (T-4..T when history exists). "
        "diagnostic_value = numerator / denominator, defined only when denominator > 0. "
        "Earliest legal compute time = D+3 close. Identification only; not an exit rule."
    ),
    ORIGIN_D2_03: (
        "Signal date T is the S9 signal session. D+1, D+2, D+3 are the next three "
        "A-share trading sessions after T. "
        "diagnostic_value = adj_close(D+3) / running_max(adj_high on D+1..D+3) - 1, "
        "where running_max skips non-finite highs. Defined only when the peak is finite "
        "and > 0. Earliest legal compute time = D+3 close. Identification only; not an exit rule."
    ),
}

DAY2_EVIDENCE = {
    ORIGIN_D2_10: {
        "run_id": "AR-S9X-V2-20260823-000002",
        "status": "DIAGNOSTIC_SURVIVED",
        "q1_early_rate": 0.0518,
        "q5_early_rate": 0.1934,
        "q5_minus_q1": 0.1416,
        "monotonicity": 1.0,
        "temporal_stability": "3/3 blocks same sign",
        "note": "Higher range multiple historically associated with more early exhaustion.",
    },
    ORIGIN_D2_03: {
        "run_id": "AR-S9X-V2-20260823-000002",
        "status": "DIAGNOSTIC_SURVIVED",
        "q1_early_rate": 0.1690,
        "q5_early_rate": 0.1005,
        "q5_minus_q1": -0.0685,
        "monotonicity": -0.70,
        "temporal_stability": "3/3 blocks same sign",
        "note": "More negative close-vs-known-high historically associated with more early exhaustion.",
    },
}

DAY3_LIMITATION = {
    ORIGIN_D2_10: {
        "run_id": "AR-S9X-V2-20260823-000003",
        "independence": "STRICT_CONFIRMATION_NOT_AVAILABLE",
        "evidence_grade": "PSEUDO_CONFIRMATION",
        "day3_status": "CONFIRMED_DIAGNOSTIC",
        "note": (
            "Later-period numerical gate held (Q5-Q1 widened) but 2024-2026 was "
            "already seen in Day 2. Not an independent holdout. Not an exit rule."
        ),
    },
    ORIGIN_D2_03: {
        "run_id": "AR-S9X-V2-20260823-000003",
        "independence": "STRICT_CONFIRMATION_NOT_AVAILABLE",
        "evidence_grade": "PSEUDO_CONFIRMATION",
        "day3_status": "CONFIRMED_DIAGNOSTIC",
        "note": (
            "Later-period numerical gate held with shrinkage 12.5% but 2024-2026 "
            "was already seen in Day 2. Not an independent holdout. Not an exit rule."
        ),
    },
}

SPEC_BY_ORIGIN = {
    ORIGIN_D2_10: SPEC_D2_10,
    ORIGIN_D2_03: SPEC_D2_03,
}


class SpecOverwriteError(RuntimeError):
    """Same spec_id cannot be overwritten with a different payload."""


def _payload_without_hash(spec: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in spec.items() if key != "spec_hash"}


def spec_hash_of(spec: dict[str, Any]) -> str:
    return sha256_canonical(_payload_without_hash(spec))


def build_freeze_spec(origin_feature_id: str) -> dict[str, Any]:
    live = check_source_consistency(origin_feature_id)
    spec_id = SPEC_BY_ORIGIN[origin_feature_id]
    spec: dict[str, Any] = {
        "spec_id": spec_id,
        "human_name": HUMAN_NAMES[spec_id],
        "origin_feature_id": origin_feature_id,
        "family": live["family"],
        "decision_day": live["decision_day"],
        "source_code": live["code"],
        "exact_formula": EXACT_FORMULAS[origin_feature_id],
        "required_inputs": live["required_inputs"],
        "decision_timestamp": "D+3 close (third A-share trading session after signal date T)",
        "discovery_cutoff": DISCOVERY_CUTOFF.isoformat(),
        "no_future_predictors": True,
        "expected_direction": live["expected_direction"],
        "higher_means_more_early": live["higher_means_more_early"],
        "pit_justification": live["pit_justification"],
        "research_origin": {
            "day2_run_id": "AR-S9X-V2-20260823-000002",
            "day3_run_id": "AR-S9X-V2-20260823-000003",
            "day2_registry_module": "app.research.autonomous.day2_registry",
            "day2_compute_module": "app.research.autonomous.day2_engine.compute_feature",
        },
        "day2_evidence_summary": DAY2_EVIDENCE[origin_feature_id],
        "day3_limitation": DAY3_LIMITATION[origin_feature_id],
        "pseudo_confirmation_status": "PSEUDO_CONFIRMATION_ONLY",
        "status": STATUS_FROZEN_DIAGNOSTIC,
        "not_an_exit": True,
        "identification_only": True,
        "freeze_timestamp": FREEZE_TIMESTAMP,
        "source_registry_hash": live["source_registry_hash"],
        "source_registry_row_hash": live["source_registry_row_hash"],
        "source_compute_feature_hash": live["source_compute_feature_hash"],
    }
    spec["spec_hash"] = spec_hash_of(spec)
    check_freeze_against_source(spec)
    return spec


def official_spec_path(spec_id: str, *, directory: Path | None = None) -> Path:
    return (directory or SPEC_DIR) / f"{spec_id}.json"


def load_spec_file(path: Path) -> dict[str, Any]:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = spec_hash_of(spec)
    if spec.get("spec_hash") != expected:
        raise FreezeSourceMismatch(f"spec_hash mismatch for {path}")
    return spec


def write_frozen_spec(spec: dict[str, Any], *, directory: Path | None = None) -> Path:
    if spec.get("spec_hash") != spec_hash_of(spec):
        raise FreezeSourceMismatch("refusing to write spec with invalid spec_hash")
    dest = official_spec_path(spec["spec_id"], directory=directory)
    text = json.dumps(spec, indent=2, ensure_ascii=False) + "\n"
    data = text.encode("utf-8")
    if dest.exists():
        existing = load_spec_file(dest)
        if existing == spec and dest.read_bytes() == data:
            return dest
        if existing["spec_id"] == spec["spec_id"] and existing != spec:
            raise SpecOverwriteError(
                f"same spec_id {spec['spec_id']} cannot overwrite; create a new version ID"
            )
        if dest.read_bytes() != data:
            raise SpecOverwriteError(f"refusing to overwrite {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    written = atomic_write_bytes(dest, data, overwrite=False)
    if not written and dest.exists():
        existing = load_spec_file(dest)
        if existing != spec:
            raise SpecOverwriteError(f"same spec_id {spec['spec_id']} cannot overwrite")
    return dest


def load_official_spec(spec_id: str, *, directory: Path | None = None) -> dict[str, Any]:
    spec = load_spec_file(official_spec_path(spec_id, directory=directory))
    if spec["spec_id"] != spec_id:
        raise FreezeSourceMismatch(f"spec_id inside file != {spec_id}")
    check_freeze_against_source(spec)
    return spec


def require_new_version_id(original: dict[str, Any], modified: dict[str, Any]) -> None:
    if original["spec_id"] == modified["spec_id"] and original["exact_formula"] != modified["exact_formula"]:
        raise SpecOverwriteError("formula change requires a new version ID; V1 must be retained")

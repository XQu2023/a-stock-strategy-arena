"""Hard source-consistency guards. Mismatch blocks the runner with no writes."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from app.research.arena.s9_practical_v1_information_spec import SPEC_PATH as PRACTICAL_SPEC_PATH
from app.research.arena.s9_practical_v1_information_spec import load_spec, validate_spec
from app.research.arena.selection_spec import SPEC_PATH as SELECTION_SPEC_PATH
from app.research.arena.trading_spec_v2 import SELECTION_SHA_FROZEN
from app.research.autonomous.manifest import fingerprint_artifacts, manifest_violations
from app.research.autonomous.paths import repo_root
from app.research.forward_evidence.constants import (
    APPROVED_D2_03_SPEC_HASH,
    APPROVED_D2_10_SPEC_HASH,
    APPROVED_PRACTICAL_SPEC_HASH,
    APPROVED_S9_ENGINE_HASH,
    APPROVED_S9_SPEC_HASH,
    SPEC_D2_03,
    SPEC_D2_10,
)
from app.research.forward_evidence.hashes import sha256_file
from app.research.forward_evidence.specs.freeze import load_official_spec
from app.research.forward_evidence.specs.source_consistency import (
    FreezeSourceMismatch,
    check_freeze_against_source,
)

S9_ENGINE_PATH = Path(__file__).resolve().parents[1] / "arena" / "selection_engines.py"


class SourceGuardError(RuntimeError):
    """Approved frozen identity does not match the files on disk."""


def s9_identity(*, repo: Path | None = None) -> dict[str, Any]:
    root = repo or repo_root()
    spec_path = root / "backend/app/research/arena/selection_arena_v1_spec.json"
    engine_path = root / "backend/app/research/arena/selection_engines.py"
    practical_path = root / "backend/app/research/arena/s9_practical_v1_information_v1_spec.json"
    if not spec_path.exists():
        spec_path = SELECTION_SPEC_PATH
    if not engine_path.exists():
        engine_path = S9_ENGINE_PATH
    if not practical_path.exists():
        practical_path = PRACTICAL_SPEC_PATH
    spec_hash = sha256_file(spec_path)
    engine_hash = sha256_file(engine_path)
    practical_hash = sha256_file(practical_path)
    errors = validate_spec(load_spec(practical_path))
    return {
        "s9_spec_hash": spec_hash,
        "s9_engine_hash": engine_hash,
        "practical_spec_hash": practical_hash,
        "practical_errors": errors,
        "selection_sha_frozen": SELECTION_SHA_FROZEN,
    }


def require_s9_identity(*, repo: Path | None = None) -> dict[str, Any]:
    ident = s9_identity(repo=repo)
    if ident["s9_spec_hash"] != APPROVED_S9_SPEC_HASH:
        raise SourceGuardError("S9_SPEC_HASH_MISMATCH")
    if ident["s9_engine_hash"] != APPROVED_S9_ENGINE_HASH:
        raise SourceGuardError("S9_ENGINE_HASH_MISMATCH")
    if ident["practical_spec_hash"] != APPROVED_PRACTICAL_SPEC_HASH:
        raise SourceGuardError("PRACTICAL_SPEC_HASH_MISMATCH")
    if ident["practical_errors"]:
        raise SourceGuardError("PRACTICAL_SPEC_INVALID")
    if ident["selection_sha_frozen"] != APPROVED_S9_SPEC_HASH:
        raise SourceGuardError("S9_SPEC_HASH_MISMATCH")
    return ident


def require_d2_identity() -> dict[str, Any]:
    d210 = load_official_spec(SPEC_D2_10)
    d203 = load_official_spec(SPEC_D2_03)
    if d210["spec_hash"] != APPROVED_D2_10_SPEC_HASH:
        raise SourceGuardError("D2_10_SPEC_HASH_MISMATCH")
    if d203["spec_hash"] != APPROVED_D2_03_SPEC_HASH:
        raise SourceGuardError("D2_03_SPEC_HASH_MISMATCH")
    try:
        check_freeze_against_source(d210)
        check_freeze_against_source(d203)
    except FreezeSourceMismatch as exc:
        raise SourceGuardError(f"D2_SOURCE_CONSISTENCY:{exc}") from exc
    return {
        "d2_10_spec_hash": d210["spec_hash"],
        "d2_03_spec_hash": d203["spec_hash"],
        "source_consistency": "PASS",
    }


def snapshot_protected(*, repo: Path | None = None) -> dict[str, str]:
    fps = fingerprint_artifacts(repo=repo)
    return {item["id"]: item["current_sha256"] or "" for item in fps.values()}


def require_protected_clean(*, repo: Path | None = None) -> dict[str, str]:
    fps = fingerprint_artifacts(repo=repo)
    viol = manifest_violations(fps)
    if viol:
        raise SourceGuardError("PROTECTED_FINGERPRINT_MISMATCH")
    if len(fps) != 37:
        raise SourceGuardError("PROTECTED_COUNT_MISMATCH")
    return snapshot_protected(repo=repo)

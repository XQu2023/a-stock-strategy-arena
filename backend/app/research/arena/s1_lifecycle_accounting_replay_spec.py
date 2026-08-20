"""Phase 3.8.1 replay spec. Classification is frozen before any NAV is read."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.research.arena.delisting_accounting_spec import SEMANTIC_ID
from app.research.arena.delisting_accounting_spec import spec_sha256 as accounting_spec_sha256
from app.research.arena.exitability_spec import REQUIRED_HEAD
from app.research.arena.exitability_tail_gate_spec import spec_sha256 as phase_37_spec_sha256

SPEC_FILENAME = "s1_lifecycle_accounting_replay_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
ACCOUNTING_SHA = "f055dd6ad8a82e4ddb06e19b06d06ef7f04d09ea092ef64663866d9c6f50daa8"
PHASE_37_SHA = "c05ece3d62180b65a5063c25904c2fbed0d779e52508f486688d11afb775ca50"
OLD_DEAD_BOOK_START = "2023-07-12"
CLASSIFICATION_PRIORITY = ("E", "C", "A", "D", "B")
MDD_RELATIVE_MIN = 0.20
EDGE_RETENTION_MIN = 0.70
L4_REDUCTION_MIN = 0.50
TRADABLE_MDD_MAX = 0.30


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("study_id") != "s1_lifecycle_accounting_replay_v1":
        errors.append("study_id mutated")
    if spec.get("required_head") != REQUIRED_HEAD:
        errors.append("required HEAD mutated")
    if spec.get("accounting_semantic") != SEMANTIC_ID:
        errors.append("accounting semantic mutated")
    if spec.get("accounting_spec_sha256") != ACCOUNTING_SHA:
        errors.append("accounting SHA mutated")
    if spec.get("phase_3_7_spec_sha256") != PHASE_37_SHA:
        errors.append("Phase 3.7 SHA mutated")
    if spec.get("s9_replay") != "forbidden":
        errors.append("S9 replay must stay forbidden")
    if spec.get("parameter_search") != "forbidden":
        errors.append("parameter search must stay forbidden")
    if spec.get("not_trading_arena_v3") is not True:
        errors.append("V3 must remain forbidden")
    if spec.get("primary_curve") != "TRADABLE_NAV":
        errors.append("primary curve mutated")
    if spec.get("sizing_equity") != "TRADABLE_NAV":
        errors.append("sizing equity mutated")
    if spec.get("old_dead_book_start") != OLD_DEAD_BOOK_START:
        errors.append("old dead-book date mutated")
    if spec.get("classification_frozen_before_nav") is not True:
        errors.append("classification must be frozen before NAV")
    if tuple(spec.get("classification_priority") or ()) != CLASSIFICATION_PRIORITY:
        errors.append("classification priority mutated")
    viable = spec.get("viable_tradable") or {}
    if viable.get("tradable_nav_mdd_le") != TRADABLE_MDD_MAX:
        errors.append("viable MDD bar mutated")
    material = spec.get("gate_material") or {}
    if material.get("mdd_relative_improvement_min") != MDD_RELATIVE_MIN:
        errors.append("MDD improvement bar mutated")
    if material.get("edge_retention_20d_min") != EDGE_RETENTION_MIN:
        errors.append("edge retention bar mutated")
    if material.get("l4_reduction_min") != L4_REDUCTION_MIN:
        errors.append("L4 reduction bar mutated")
    return errors


def require_valid_spec(path: Path | None = None) -> dict[str, Any]:
    spec = load_spec(path)
    errors = validate_spec(spec)
    if accounting_spec_sha256() != ACCOUNTING_SHA:
        errors.append("live accounting spec SHA drifted")
    if phase_37_spec_sha256() != PHASE_37_SHA:
        errors.append("live Phase 3.7 spec SHA drifted")
    if errors:
        raise RuntimeError("; ".join(errors))
    return spec


def _viable(row: dict[str, Any], *, require_resume: bool) -> bool:
    cagr = row.get("cagr")
    mdd = row.get("tradable_nav_mdd")
    if not isinstance(cagr, (int, float)) or not isinstance(mdd, (int, float)):
        return False
    ok = float(cagr) > 0.0 and float(mdd) <= TRADABLE_MDD_MAX
    if require_resume:
        ok = ok and int(row.get("post_death_fills") or 0) > 0
    return ok


def _mdd_improvement(baseline: dict[str, Any], other: dict[str, Any]) -> float:
    a = baseline.get("tradable_nav_mdd")
    b = other.get("tradable_nav_mdd")
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return 0.0
    if float(a) <= 1e-12:
        return 0.0
    return (float(a) - float(b)) / float(a)


def _num(value: object) -> float:
    if not isinstance(value, (int, float)) or value != value:
        return 0.0
    return float(value)


def classify_replay(
    spec: dict[str, Any],
    *,
    pit_violations: int,
    sizing_violations: int,
    accounting_violations: int,
    incomplete: bool,
    g0: dict[str, Any],
    g1: dict[str, Any],
    g2: dict[str, Any],
    edge_retention_g1: float | None,
    edge_retention_g2: float | None,
    l4_reduction_g1: float | None,
    l4_reduction_g2: float | None,
) -> str:
    """Frozen A-E. Do not add a sixth class after seeing NAV."""
    _ = spec
    if incomplete or pit_violations or sizing_violations or accounting_violations:
        return "E"
    g0_ok = _viable(g0, require_resume=True)
    g1_ok = _viable(g1, require_resume=False)
    g2_ok = _viable(g2, require_resume=False)
    best_imp = max(_mdd_improvement(g0, g1), _mdd_improvement(g0, g2))
    if g0_ok and best_imp < MDD_RELATIVE_MIN:
        return "C"

    def _gate_survives(ok: bool, other: dict[str, Any], retention: float | None, l4: float | None) -> bool:
        return (
            ok
            and _mdd_improvement(g0, other) >= MDD_RELATIVE_MIN
            and _num(retention) >= EDGE_RETENTION_MIN
            and _num(l4) >= L4_REDUCTION_MIN
        )

    if (not g0_ok) and (
        _gate_survives(g1_ok, g1, edge_retention_g1, l4_reduction_g1)
        or _gate_survives(g2_ok, g2, edge_retention_g2, l4_reduction_g2)
    ):
        return "A"
    if (not g0_ok) and (not g1_ok) and (not g2_ok):
        return "D"
    return "B"

"""Phase 3.8.2 drawdown attribution spec. Source classes frozen before name lookup."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ACCOUNTING_SHA = "f055dd6ad8a82e4ddb06e19b06d06ef7f04d09ea092ef64663866d9c6f50daa8"
PHASE_37_SHA = "c05ece3d62180b65a5063c25904c2fbed0d779e52508f486688d11afb775ca50"
REQUIRED_HEAD = "1e0f998b5511fa126b50890da7d1d87c89275105"
FROZEN_CLASSIFICATION = "D"
SPEC_FILENAME = "s1_drawdown_attribution_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
SOURCE_PRIORITY = (
    "RESIDUAL_LEAK",
    "BLOCKED_EXIT",
    "SINGLE_NAME",
    "CONCENTRATED_BOOK",
    "FAST_CRASH",
    "SLOW_BLEED",
    "MIXED",
)
IDENTITY_MDD = {
    "G1": 0.513729687884851,
    "G2": 0.48046524757000497,
}


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("study_id") != "s1_drawdown_attribution_v1":
        errors.append("study_id mutated")
    if spec.get("required_head") != REQUIRED_HEAD:
        errors.append("required HEAD mutated")
    if spec.get("accounting_spec_sha256") != ACCOUNTING_SHA:
        errors.append("accounting SHA mutated")
    if spec.get("phase_3_7_spec_sha256") != PHASE_37_SHA:
        errors.append("Phase 3.7 SHA mutated")
    if spec.get("classification_d_frozen") is not True:
        errors.append("classification D must stay frozen")
    if spec.get("frozen_classification") != FROZEN_CLASSIFICATION:
        errors.append("frozen classification mutated")
    if spec.get("not_trading_arena_v3") is not True:
        errors.append("V3 must remain forbidden")
    if spec.get("strategy_mutation") != "forbidden":
        errors.append("strategy mutation must stay forbidden")
    if spec.get("s9_replay") != "forbidden":
        errors.append("S9 replay must stay forbidden")
    if spec.get("primary_curve") != "TRADABLE_NAV":
        errors.append("primary curve mutated")
    if tuple(spec.get("source_priority") or ()) != SOURCE_PRIORITY:
        errors.append("source priority mutated")
    identity = spec.get("identity_mdd") or {}
    for name, value in IDENTITY_MDD.items():
        got = identity.get(name)
        if not isinstance(got, (int, float)) or abs(float(got) - value) > 1e-15:
            errors.append(f"{name} identity MDD mutated")
    return errors


def require_valid_spec(path: Path | None = None) -> dict[str, Any]:
    spec = load_spec(path)
    errors = validate_spec(spec)
    if errors:
        raise RuntimeError("; ".join(errors))
    return spec


def classify_drawdown_source(
    spec: dict[str, Any],
    *,
    residual_in_tradable: bool,
    blocked_mark_share: float | None,
    single_name_share: float | None,
    top5_share: float | None,
    drop_20d_share: float | None,
    duration_sessions: int,
) -> str:
    """Frozen source classes. Do not add an eighth class after seeing names."""
    thresholds = spec["source_thresholds"]
    if residual_in_tradable:
        return "RESIDUAL_LEAK"
    if blocked_mark_share is not None and blocked_mark_share >= thresholds["blocked_exit_mark_share_min"]:
        return "BLOCKED_EXIT"
    if single_name_share is not None and single_name_share >= thresholds["single_name_share_min"]:
        return "SINGLE_NAME"
    if top5_share is not None and top5_share >= thresholds["concentrated_top5_share_min"]:
        return "CONCENTRATED_BOOK"
    if drop_20d_share is not None and drop_20d_share >= thresholds["fast_crash_20d_share_min"]:
        return "FAST_CRASH"
    if (
        drop_20d_share is not None
        and drop_20d_share < thresholds["slow_bleed_20d_share_max"]
        and duration_sessions >= thresholds["slow_bleed_min_sessions"]
    ):
        return "SLOW_BLEED"
    return "MIXED"

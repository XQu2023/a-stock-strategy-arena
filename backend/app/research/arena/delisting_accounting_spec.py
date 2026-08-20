"""Frozen Delisting Accounting V1 spec. Freeze before any later S1 replay."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from app.research.arena.exitability_spec import REQUIRED_HEAD

SPEC_FILENAME = "delisting_accounting_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
SEMANTIC_ID = "DELISTING_ACCOUNTING_V1"
SIZING_EQUITY = "TRADABLE_NAV"
EXIT_REASON = "FINAL_EXCHANGE_EXIT_UNPRICED"
PHASE_37_SHA = "c05ece3d62180b65a5063c25904c2fbed0d779e52508f486688d11afb775ca50"
STATES = (
    "ACTIVE_TRADABLE",
    "TEMPORARILY_UNTRADABLE",
    "DELISTING_PROCESS_TRADABLE",
    "FINAL_EXCHANGE_EXIT",
    "POST_DELIST_UNPRICED_ASSET",
    "UNKNOWN_DATA_STATE",
)


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def spec_sha256(path: Path | None = None) -> str:
    return hashlib.sha256((path or SPEC_PATH).read_bytes()).hexdigest()


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("semantic_id") != SEMANTIC_ID:
        errors.append("semantic_id mutated")
    if spec.get("required_head") != REQUIRED_HEAD:
        errors.append("required HEAD mutated")
    if spec.get("phase_3_7_spec_sha256") != PHASE_37_SHA:
        errors.append("Phase 3.7 SHA mutated")
    if spec.get("sizing_equity") != SIZING_EQUITY:
        errors.append("sizing equity mutated")
    if spec.get("sizing_excludes_post_delist_marks") is not True:
        errors.append("sizing must exclude post-delist marks")
    if spec.get("tradable_exposure_excludes_post_delist") is not True:
        errors.append("tradable exposure must exclude post-delist")
    if spec.get("realized_pnl_on_delist_transition") is not False:
        errors.append("delist realized PnL must be forbidden")
    if spec.get("fictitious_sell_on_delist") is not False:
        errors.append("fictitious delist sell must be forbidden")
    if spec.get("s1_replay_this_phase") != "forbidden":
        errors.append("S1 replay must be forbidden this phase")
    if spec.get("not_trading_arena_v3") is not True:
        errors.append("V3 must remain forbidden")
    if tuple(spec.get("lifecycle_states") or ()) != STATES:
        errors.append("lifecycle states mutated")
    if spec.get("final_exchange_exit_reason") != EXIT_REASON:
        errors.append("exit reason mutated")
    if int(spec.get("target_zombies") or 0) != 18:
        errors.append("zombie count mutated")
    return errors


def require_valid_spec(path: Path | None = None) -> dict[str, Any]:
    spec = load_spec(path)
    errors = validate_spec(spec)
    if errors:
        raise RuntimeError("; ".join(errors))
    return spec

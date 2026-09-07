"""Revision infrastructure. Original events are never modified."""
from __future__ import annotations

from typing import Any

from app.research.forward_evidence.constants import (
    DEFAULT_EVALUATION_POLICY,
    EVALUATION_FIRST_SEEN,
    EVALUATION_LATEST_CORRECTED,
    EVENT_STAGED,
    PARALLEL_EVALUATION_POLICY,
)
from app.research.forward_evidence.events import normalize_event


class SilentReplaceError(RuntimeError):
    """First-seen primary view must not be silently replaced."""


def revision_payload(
    previous: dict[str, Any],
    *,
    session_id: str,
    created_at: str,
    observation_time: str,
    revision_at: str,
    reason: str,
    corrected_values: dict[str, Any],
    source_snapshot_hash: str,
    code_hash: str,
    git_head: str,
    spec_id: str | None = None,
    spec_hash: str | None = None,
    signal_date: str | None = None,
    symbol: str | None = None,
) -> dict[str, Any]:
    return {
        "event_type": "REVISION_RECORDED",
        "created_at": created_at,
        "session_id": session_id,
        "signal_date": signal_date if signal_date is not None else previous.get("signal_date"),
        "symbol": symbol if symbol is not None else previous.get("symbol"),
        "spec_id": spec_id if spec_id is not None else previous.get("spec_id"),
        "spec_hash": spec_hash if spec_hash is not None else previous.get("spec_hash"),
        "source_snapshot_hash": source_snapshot_hash,
        "observation_time": observation_time,
        "previous_event_id": previous["event_id"],
        "code_hash": code_hash,
        "git_head": git_head,
        "status": EVENT_STAGED,
        "values": {
            "previous_event_id": previous["event_id"],
            "previous_content_hash": previous["content_sha256"],
            "new_source_snapshot_hash": source_snapshot_hash,
            "corrected_values": corrected_values,
            "reason": reason,
            "observed_at": observation_time,
            "revision_at": revision_at,
        },
    }


def select_for_evaluation(
    first_seen: dict[str, Any],
    revisions: list[dict[str, Any]],
    *,
    policy: str = DEFAULT_EVALUATION_POLICY,
) -> dict[str, Any]:
    if policy == EVALUATION_FIRST_SEEN:
        return first_seen
    if policy == EVALUATION_LATEST_CORRECTED:
        return revisions[-1] if revisions else first_seen
    raise SilentReplaceError(f"unknown evaluation policy: {policy}")


def assert_first_seen_primary(
    first_seen: dict[str, Any],
    revisions: list[dict[str, Any]],
) -> None:
    primary = select_for_evaluation(first_seen, revisions, policy=EVALUATION_FIRST_SEEN)
    if primary["content_sha256"] != first_seen["content_sha256"]:
        raise SilentReplaceError("FIRST_SEEN primary was replaced")
    if first_seen.get("content_sha256") != normalize_event(first_seen)["content_sha256"]:
        raise SilentReplaceError("original event content changed")


DEFAULT_POLICY = DEFAULT_EVALUATION_POLICY
PARALLEL_POLICY = PARALLEL_EVALUATION_POLICY

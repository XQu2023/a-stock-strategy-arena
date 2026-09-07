"""Content-addressed Forward Evidence events. Files are the source of truth."""
from __future__ import annotations

from typing import Any

from app.research.forward_evidence.constants import EVENT_TYPES, NATURAL_KEY_FIELDS
from app.research.forward_evidence.hashes import canonical_json, sha256_text

EVENT_FIELDS = (
    "event_id",
    "event_type",
    "created_at",
    "session_id",
    "signal_date",
    "symbol",
    "spec_id",
    "spec_hash",
    "source_snapshot_hash",
    "observation_time",
    "values",
    "previous_event_id",
    "code_hash",
    "git_head",
    "status",
    "content_sha256",
)


class EventSchemaError(ValueError):
    """Event payload is not valid."""


class DuplicateNaturalKeyError(RuntimeError):
    """Same natural key with a different payload. Never overwrite."""


def natural_key(payload: dict[str, Any]) -> tuple[str, str, str, str, str]:
    return tuple(str(payload.get(field) or "") for field in NATURAL_KEY_FIELDS)


def _hashable_body(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        key: payload.get(key)
        for key in EVENT_FIELDS
        if key not in {"event_id", "content_sha256"}
    }


def content_sha256_of(payload: dict[str, Any]) -> str:
    return sha256_text(canonical_json(_hashable_body(payload)))


def normalize_event(payload: dict[str, Any]) -> dict[str, Any]:
    event_type = payload.get("event_type")
    if event_type not in EVENT_TYPES:
        raise EventSchemaError(f"unsupported event_type: {event_type}")
    event = {key: payload.get(key) for key in EVENT_FIELDS if key != "content_sha256"}
    for required in ("event_type", "created_at", "session_id", "status"):
        if not event.get(required):
            raise EventSchemaError(f"missing {required}")
    digest = content_sha256_of(event)
    if event.get("event_id") not in (None, "", digest):
        raise EventSchemaError("event_id must equal content_sha256")
    event["event_id"] = digest
    event["content_sha256"] = digest
    return event

"""PERF event types and envelope. Independent of FE runner EVENT_TYPES."""
from __future__ import annotations

from datetime import date

from app.research.forward_evidence.events import (
    EVENT_FIELDS,
    EventSchemaError,
    content_sha256_of,
    natural_key,
)
from app.research.forward_evidence.hashes import canonical_json, sha256_text

PERF_SESSION_PREFIX = "PERF-"
PERF_EVENT_TYPES = (
    "PERF_SESSION_OPENED",
    "PERFORMANCE_OBSERVED",
    "PERF_SESSION_COMMITTED",
    "REVISION_RECORDED",
)
COMMIT_SCHEMA = "performance_session_commit.v1"
PRACTICAL_SPEC_ID = "S9-PRACTICAL-V1"
SKIP_LEGITIMATE_SUSPENSION = "LEGITIMATE_FULL_SESSION_SUSPENSION"


class PerfSessionNamespaceError(ValueError):
    """session_id is not the required PERF-{observation_session} namespace."""


def perf_session_id_for(observation_session: date | str) -> str:
    text = observation_session if isinstance(observation_session, str) else observation_session.isoformat()
    return f"{PERF_SESSION_PREFIX}{text}"


def require_perf_session_id(session_id: str, observation_session: date | str) -> str:
    expected = perf_session_id_for(observation_session)
    text = str(session_id or "")
    if text.startswith("FE-") or not text.startswith(PERF_SESSION_PREFIX) or text != expected:
        raise PerfSessionNamespaceError(f"session_id must be {expected}, got {session_id!r}")
    return text


def observation_session_of(payload: dict) -> str:
    values = payload.get("values") or {}
    if values.get("observation_session"):
        return str(values["observation_session"])
    return str(payload.get("signal_date") or "")


def normalize_perf_event(payload: dict) -> dict:
    event_type = payload.get("event_type")
    if event_type not in PERF_EVENT_TYPES:
        raise EventSchemaError(f"unsupported PERF event_type: {event_type}")
    event = {key: payload.get(key) for key in EVENT_FIELDS if key != "content_sha256"}
    for required in ("event_type", "created_at", "session_id", "status"):
        if not event.get(required):
            raise EventSchemaError(f"missing {required}")
    require_perf_session_id(str(event["session_id"]), observation_session_of(event))
    digest = content_sha256_of(event)
    if event.get("event_id") not in (None, "", digest):
        raise EventSchemaError("event_id must equal content_sha256")
    event["event_id"] = digest
    event["content_sha256"] = digest
    return event


def identity_body(payload: dict) -> dict:
    """Hashable observation identity. created_at is evidence time and excluded."""
    body = {key: payload.get(key) for key in EVENT_FIELDS if key not in {"event_id", "content_sha256", "created_at"}}
    return body


def identity_sha256(payload: dict) -> str:
    return sha256_text(canonical_json(identity_body(payload)))

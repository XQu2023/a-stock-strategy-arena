"""Publication gates G1–G7. Event status STAGED is never used as acceptance."""
from __future__ import annotations

from typing import Any

from app.research.duji_publisher.constants import (
    APPROVED_IDENTITY,
    GATE_PASS,
    INTEGRITY_OK,
    PRACTICAL_SPEC_ID,
    PROTECTED_OK,
    RUN_STATUS_COMMITTED,
    SESSION_ACCEPTED,
)
from app.research.duji_publisher.errors import RejectedError
from datetime import date
from pathlib import Path

from app.research.duji_publisher.reader import ReportConflict, load_daily_report
from app.research.duji_strength_evidence_contract_v1.contract import assert_session_contract
from app.research.duji_strength_evidence_contract_v1.errors import StrengthEvidenceError
from app.research.duji_strength_evidence_contract_v1.paths import contract_required


def commit_for_session(commits: list[dict[str, Any]], session_id: str) -> dict[str, Any] | None:
    found = [row for row in commits if row.get("session_id") == session_id]
    if not found:
        return None
    if len(found) > 1:
        raise RejectedError("REJECT_SOURCE_CONFLICT", "duplicate COMMIT for session", session_id=session_id)
    return found[0]


def events_in_commit(
    commit: dict[str, Any],
    events_by_hash: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for digest in commit.get("event_hashes") or []:
        event = events_by_hash.get(str(digest))
        if event is None:
            raise RejectedError(
                "REJECT_EVENT_FILE_MISMATCH",
                "COMMIT hash has no matching event file",
                content_sha256=digest,
            )
        out.append(event)
    return out


def gate_session(
    *,
    vault_root: Any,
    commit: dict[str, Any] | None,
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    if commit is None:
        raise RejectedError("REJECT_NO_COMMIT")
    types = {str(event.get("event_type") or "") for event in events}
    if "DATA_QUALITY_FAILED" in types:
        raise RejectedError("REJECT_DATA_QUALITY_FAILED")
    if "SOURCE_SNAPSHOT_RECORDED" not in types:
        raise RejectedError("REJECT_NO_SOURCE_SNAPSHOT")
    session_date = str(commit.get("session_date") or "")
    try:
        report = load_daily_report(vault_root, session_date)
    except ReportConflict as exc:
        raise RejectedError("REJECT_SOURCE_CONFLICT", str(exc)) from exc
    if report is None:
        raise RejectedError("REJECT_PROTECTED_INTEGRITY_UNVERIFIED")
    run_status = str(report.get("run_status") or "")
    if run_status in {"SESSION_INVALIDATED", "RUN_INVALIDATED_BY_INTEGRITY_GUARD"}:
        raise RejectedError("REJECT_SESSION_INVALIDATED")
    violations = list(report.get("violations") or []) + list(
        (report.get("runner") or {}).get("violations") or []
    )
    if "PROTECTED_FINGERPRINT_CHANGED" in violations or "PROTECTED_FINGERPRINT_MISMATCH" in violations:
        raise RejectedError("REJECT_SESSION_INVALIDATED")
    if str(report.get("completeness") or "") != GATE_PASS or run_status != RUN_STATUS_COMMITTED:
        raise RejectedError("REJECT_COMPLETENESS_NOT_PASS")
    runner = report.get("runner") or {}
    before = str(report.get("protected_integrity_before") or "")
    after = str(report.get("protected_integrity_after") or "")
    integrity = str(runner.get("integrity") or "")
    session_status = str(runner.get("session_status") or report.get("session_status") or "")
    if before != PROTECTED_OK or after != PROTECTED_OK or integrity != INTEGRITY_OK:
        raise RejectedError("REJECT_PROTECTED_INTEGRITY_UNVERIFIED")
    if session_status and session_status != SESSION_ACCEPTED:
        raise RejectedError("REJECT_SESSION_INVALIDATED")
    snapshot_events = [event for event in events if event.get("event_type") == "SOURCE_SNAPSHOT_RECORDED"]
    if not snapshot_events:
        raise RejectedError("REJECT_NO_SOURCE_SNAPSHOT")
    report_hashes = report.get("source_snapshot_hashes") or {}
    event_hashes = (snapshot_events[0].get("values") or {}).get("source_hashes") or {}
    if report_hashes and event_hashes and report_hashes != event_hashes:
        raise RejectedError("REJECT_SOURCE_CONFLICT", "source snapshot hashes disagree")
    if session_date and contract_required(date.fromisoformat(session_date)):
        vault = Path(vault_root)
        research_root = vault.parents[1] if vault.name == "forward_evidence" else vault
        try:
            assert_session_contract(research_root, date.fromisoformat(session_date))
        except StrengthEvidenceError as exc:
            raise RejectedError("REJECT_STRENGTH_EVIDENCE", str(exc)) from exc
    return {"commit": commit, "report": report, "events": events}


def gate_signal(event: dict[str, Any], *, commit: dict[str, Any]) -> None:
    digest = str(event.get("content_sha256") or "")
    if digest not in set(commit.get("event_hashes") or []):
        raise RejectedError("REJECT_HASH_NOT_IN_COMMIT")
    if str(event.get("spec_id") or "") != PRACTICAL_SPEC_ID:
        raise RejectedError("REJECT_NOT_PRACTICAL_SIGNAL")
    values = event.get("values") or {}
    approved_keys = {
        "s9_spec_hash": "approved_s9_spec_hash",
        "engine_hash": "approved_engine_hash",
        "practical_spec_hash": "approved_practical_spec_hash",
    }
    for field, approved in APPROVED_IDENTITY.items():
        live = str(values.get(field) or "")
        approved_copy = str(values.get(approved_keys[field]) or "")
        if live != approved or approved_copy != approved:
            raise RejectedError("REJECT_IDENTITY_HASH_MISMATCH", field=field)
    # Do not inspect event["status"].

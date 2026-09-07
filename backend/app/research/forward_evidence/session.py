"""Session staging. Accepted only after COMMIT.json is atomically written."""
from __future__ import annotations

from typing import Any

from app.research.forward_evidence.constants import EVENT_STAGED, SESSION_ACCEPTED
from app.research.forward_evidence.events import normalize_event
from app.research.forward_evidence.revision import revision_payload
from app.research.forward_evidence.vault import ForwardEvidenceVault, utc_now


class SessionNotAcceptedError(RuntimeError):
    """Uncommitted session events must not enter accepted statistics."""


class ForwardEvidenceSession:
    def __init__(
        self,
        vault: ForwardEvidenceVault,
        *,
        session_id: str,
        session_date: str,
        code_hash: str,
        git_head: str,
        created_at: str | None = None,
    ) -> None:
        self.vault = vault
        self.session_id = session_id
        self.session_date = session_date
        self.code_hash = code_hash
        self.git_head = git_head
        self.created_at = created_at or utc_now()
        self._events: list[dict[str, Any]] = []

    @property
    def status(self) -> str:
        return self.vault.session_status(self.session_id, self.session_date)

    def open(self) -> dict[str, Any]:
        return self.record(
            {
                "event_type": "SESSION_OPENED",
                "created_at": self.created_at,
                "session_id": self.session_id,
                "signal_date": self.session_date,
                "symbol": "",
                "spec_id": "",
                "spec_hash": "",
                "source_snapshot_hash": "",
                "observation_time": self.created_at,
                "values": {"session_date": self.session_date},
                "previous_event_id": None,
                "code_hash": self.code_hash,
                "git_head": self.git_head,
                "status": EVENT_STAGED,
            }
        )

    def record(self, payload: dict[str, Any], **crash: bool) -> dict[str, Any]:
        body = dict(payload)
        body.setdefault("session_id", self.session_id)
        body.setdefault("created_at", utc_now())
        body.setdefault("code_hash", self.code_hash)
        body.setdefault("git_head", self.git_head)
        body.setdefault("status", EVENT_STAGED)
        if self._events:
            body.setdefault("previous_event_id", self._events[-1]["event_id"])
        event = self.vault.append_event(body, **crash)
        if all(row["content_sha256"] != event["content_sha256"] for row in self._events):
            self._events.append(event)
        return event

    def record_revision(self, previous: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        payload = revision_payload(
            previous,
            session_id=self.session_id,
            code_hash=self.code_hash,
            git_head=self.git_head,
            **kwargs,
        )
        return self.record(payload)

    def event_hashes(self) -> list[str]:
        return [event["content_sha256"] for event in self._events]

    def commit(
        self,
        *,
        crash_before_commit: bool = False,
        committed_at: str | None = None,
    ) -> dict[str, Any]:
        stamp = committed_at or utc_now()
        committed = next(
            (event for event in self._events if event["event_type"] == "SESSION_COMMITTED"),
            None,
        )
        if committed is None:
            committed = self.record(
                {
                    "event_type": "SESSION_COMMITTED",
                    "created_at": stamp,
                    "session_id": self.session_id,
                    "signal_date": self.session_date,
                    "symbol": "",
                    "spec_id": "",
                    "spec_hash": "",
                    "source_snapshot_hash": "",
                    "observation_time": stamp,
                    "values": {"event_hashes": list(self.event_hashes())},
                    "code_hash": self.code_hash,
                    "git_head": self.git_head,
                    "status": EVENT_STAGED,
                }
            )
        payload = {
            "session_id": self.session_id,
            "session_date": self.session_date,
            "event_hashes": self.event_hashes(),
            "source_snapshot_hashes": sorted(
                {
                    event.get("source_snapshot_hash")
                    for event in self._events
                    if event.get("source_snapshot_hash")
                }
            ),
            "spec_hashes": sorted(
                {event.get("spec_hash") for event in self._events if event.get("spec_hash")}
            ),
            "code_hash": self.code_hash,
            "git_head": self.git_head,
            "committed_at": stamp,
            "session_committed_event": committed["content_sha256"],
        }
        written = self.vault.write_commit(payload, crash_before_commit=crash_before_commit)
        if self.status != SESSION_ACCEPTED:
            raise SessionNotAcceptedError("COMMIT.json did not accept session")
        return written


def accepted_statistics_events(vault: ForwardEvidenceVault) -> list[dict[str, Any]]:
    accepted = vault.accepted_hashes()
    out: list[dict[str, Any]] = []
    for path in vault.iter_event_files():
        event = vault.load_event_file(path)
        if event["content_sha256"] in accepted:
            out.append(event)
    return out


def reject_uncommitted_for_statistics(vault: ForwardEvidenceVault, event: dict[str, Any]) -> dict[str, Any]:
    if not vault.is_accepted(normalize_event(event)):
        raise SessionNotAcceptedError("uncommitted events are not accepted forward evidence")
    return event

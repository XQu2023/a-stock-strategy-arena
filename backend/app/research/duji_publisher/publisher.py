"""Orchestrate a fail-closed, read-only Duji public snapshot."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.research.duji_publisher.contract import (
    assert_today_set,
    build_snapshot,
    evidence_body,
    latest_manifest,
    names_from_report,
    public_signal,
)
from app.research.duji_publisher.errors import PublisherError, RejectedError, SnapshotConflictError
from app.research.duji_publisher.gate import commit_for_session, events_in_commit, gate_session, gate_signal
from app.research.duji_publisher.paths import assert_output_separate_from_vault, production_public_root
from app.research.duji_publisher.reader import EventFileMismatch, load_all_events, load_commits, load_daily_report
from app.research.forward_evidence.atomic import atomic_write_bytes
from app.research.forward_evidence.hashes import canonical_json
from app.research.forward_evidence.paths import production_vault_root, repo_root


def _dump(payload: dict[str, Any]) -> bytes:
    return (canonical_json(payload) + "\n").encode("utf-8")


def _signal_session_id(event: dict[str, Any]) -> str:
    return str(event.get("session_id") or f"FE-{event.get('signal_date')}")


def _revisions_for(
    signal_id: str,
    accepted: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for event in accepted.values():
        if event.get("event_type") != "REVISION_RECORDED":
            continue
        values = event.get("values") or {}
        previous = str(values.get("previous_event_id") or event.get("previous_event_id") or "")
        if previous == signal_id:
            out.append(event)
    out.sort(key=lambda row: str((row.get("values") or {}).get("revision_at") or row.get("created_at") or ""))
    return out


def _entry_for(
    signal: dict[str, Any],
    accepted: dict[str, dict[str, Any]],
    *,
    vault_root: Path,
    commits: list[dict[str, Any]],
    events_by_hash: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    matches: list[dict[str, Any]] = []
    for event in accepted.values():
        if event.get("event_type") != "ENTRY_RECORDED":
            continue
        if event.get("signal_date") != signal.get("signal_date"):
            continue
        if event.get("symbol") != signal.get("symbol"):
            continue
        matches.append(event)
    if not matches:
        return None
    if len(matches) > 1:
        raise RejectedError("REJECT_SOURCE_CONFLICT", "multiple ENTRY events for signal")
    entry = matches[0]
    commit = commit_for_session(commits, _signal_session_id(entry))
    try:
        gated = gate_session(
            vault_root=vault_root,
            commit=commit,
            events=events_in_commit(commit, events_by_hash) if commit else [],
        )
    except RejectedError as exc:
        if exc.reason in {"REJECT_SOURCE_CONFLICT", "REJECT_EVENT_FILE_MISMATCH"}:
            raise
        return None
    if entry["content_sha256"] not in set(gated["commit"].get("event_hashes") or []):
        return None
    return entry


def accepted_through(
    commits: list[dict[str, Any]],
    events_by_hash: dict[str, dict[str, Any]],
    as_of_session: str,
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for commit in commits:
        if str(commit.get("session_date") or "") > as_of_session:
            continue
        for event in events_in_commit(commit, events_by_hash):
            out[event["content_sha256"]] = event
    return out


def build_as_of_snapshot(
    *,
    vault_root: Path,
    as_of_session: str,
    commits: list[dict[str, Any]] | None = None,
    events_by_hash: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    commits = commits if commits is not None else load_commits(vault_root)
    try:
        events_by_hash = events_by_hash if events_by_hash is not None else load_all_events(vault_root)
    except EventFileMismatch as exc:
        raise RejectedError("REJECT_EVENT_FILE_MISMATCH", str(exc)) from exc
    as_of_commit = None
    for row in commits:
        if str(row.get("session_date") or "") == as_of_session:
            as_of_commit = row
            break
    if as_of_commit is None:
        raise RejectedError("REJECT_NO_COMMIT", as_of_session=as_of_session)
    try:
        as_of_events = events_in_commit(as_of_commit, events_by_hash)
    except RejectedError:
        raise
    gate_session(vault_root=vault_root, commit=as_of_commit, events=as_of_events)
    accepted = accepted_through(commits, events_by_hash, as_of_session)
    signals: list[dict[str, Any]] = []
    today_symbols: set[str] = set()
    for event in accepted.values():
        if event.get("event_type") != "SIGNAL_RECORDED":
            continue
        session_id = _signal_session_id(event)
        commit = commit_for_session(commits, session_id)
        if commit is None:
            raise RejectedError("REJECT_NO_COMMIT", session_id=session_id)
        session_events = events_in_commit(commit, events_by_hash)
        gate_session(vault_root=vault_root, commit=commit, events=session_events)
        gate_signal(event, commit=commit)
        signal_date = str(event.get("signal_date") or "")
        report = load_daily_report(vault_root, signal_date)
        name_map = names_from_report(report, signal_date)
        name = name_map.get(str(event.get("symbol") or "")) or None
        entry = _entry_for(
            event,
            accepted,
            vault_root=vault_root,
            commits=commits,
            events_by_hash=events_by_hash,
        )
        revisions = _revisions_for(str(event["content_sha256"]), accepted)
        signals.append(
            public_signal(
                event,
                name=name,
                entry=entry,
                as_of_session=as_of_session,
                revisions=revisions,
            )
        )
        if signal_date == as_of_session:
            today_symbols.add(str(event.get("symbol") or ""))
    as_of_report = load_daily_report(vault_root, as_of_session)
    assert_today_set(report=as_of_report, today_symbols=today_symbols)
    published_at = str(as_of_commit.get("committed_at") or "")
    return build_snapshot(as_of_session=as_of_session, published_at=published_at, signals=signals)


def session_dates(commits: list[dict[str, Any]]) -> list[str]:
    return sorted({str(row.get("session_date") or "") for row in commits if row.get("session_date")})


def write_dated_snapshot(output_root: Path, snapshot: dict[str, Any]) -> str:
    dest = output_root / "snapshots" / f"{snapshot['as_of_session']}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = _dump(snapshot)
    if dest.is_file():
        existing = json.loads(dest.read_text(encoding="utf-8"))
        if evidence_body(existing) != evidence_body(snapshot):
            raise SnapshotConflictError(f"refusing to overwrite {dest.name}")
        return "idempotent"
    atomic_write_bytes(dest, payload, overwrite=False)
    return "written"


def write_latest(output_root: Path, snapshot: dict[str, Any]) -> None:
    dest = output_root / "latest.json"
    atomic_write_bytes(dest, _dump(latest_manifest(snapshot)), overwrite=True)


def publish(
    *,
    vault_root: Path | None = None,
    output_root: Path | None = None,
    as_of_session: str | None = None,
    write: bool = False,
    repo: Path | None = None,
) -> dict[str, Any]:
    root = repo or repo_root()
    vault = Path(vault_root) if vault_root is not None else production_vault_root(repo=root)
    output = Path(output_root) if output_root is not None else production_public_root(repo=root)
    assert_output_separate_from_vault(output, vault)
    commits = load_commits(vault)
    try:
        events_by_hash = load_all_events(vault)
    except EventFileMismatch as exc:
        raise RejectedError("REJECT_EVENT_FILE_MISMATCH", str(exc)) from exc
    dates = [as_of_session] if as_of_session else session_dates(commits)
    snapshots: list[dict[str, Any]] = []
    writes: list[dict[str, str]] = []
    try:
        for day in dates:
            snapshot = build_as_of_snapshot(
                vault_root=vault,
                as_of_session=day,
                commits=commits,
                events_by_hash=events_by_hash,
            )
            snapshots.append(snapshot)
            if write:
                action = write_dated_snapshot(output, snapshot)
                writes.append({"as_of_session": day, "action": action})
        if write and snapshots:
            write_latest(output, snapshots[-1])
            writes.append({"as_of_session": snapshots[-1]["as_of_session"], "action": "latest"})
    except (RejectedError, SnapshotConflictError, PublisherError):
        raise
    return {
        "ok": True,
        "write": write,
        "vault_root": "forward_evidence",
        "snapshots": snapshots,
        "writes": writes,
    }

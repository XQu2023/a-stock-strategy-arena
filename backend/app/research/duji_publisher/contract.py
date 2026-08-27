"""Build the V0 public snapshot from accepted events. Allowlist only."""
from __future__ import annotations

from typing import Any

from app.research.duji_publisher.constants import (
    APPROVED_IDENTITY,
    ENTRY_RULE,
    GATE_PASS,
    LATEST_SCHEMA,
    PRACTICAL_SPEC_ID,
    SNAPSHOT_SCHEMA,
)
from app.research.duji_publisher.errors import RejectedError
from app.research.forward_evidence.hashes import sha256_canonical


def _label_symbol(text: str) -> str:
    token = str(text or "").strip().split()
    return token[0] if token else ""


def names_from_report(report: dict[str, Any] | None, signal_date: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if not report:
        return out
    for row in report.get("s9_stock_rows") or []:
        if str(row.get("signal_date") or "") != signal_date:
            continue
        if str(row.get("Practical_V1") or "") != "YES":
            continue
        symbol = str(row.get("ts_code") or "")
        name = str(row.get("name") or "").strip()
        if symbol and name:
            out[symbol] = name
    return out


def today_practical_symbols(report: dict[str, Any] | None) -> set[str] | None:
    if report is None or "today_practical_v1_signals" not in report:
        return None
    return {_label_symbol(item) for item in report.get("today_practical_v1_signals") or [] if str(item).strip()}


def public_entry(
    *,
    entry: dict[str, Any] | None,
    signal_date: str,
    as_of_session: str,
) -> dict[str, Any]:
    if entry is not None:
        values = entry.get("values") or {}
        recorded: dict[str, Any] = {
            "status": "D1_RECORDED",
            "entry_session": values.get("entry_session"),
            "raw_open": values.get("raw_open"),
            "adj_open": values.get("adj_open"),
            "entry_event_id": entry.get("content_sha256"),
        }
        return recorded
    pending: dict[str, Any] = {"status": "D1_PENDING"}
    if as_of_session == signal_date:
        pending["reason"] = "D1_NOT_YET"
    return pending


def public_corrections(revisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for event in revisions:
        values = event.get("values") or {}
        item = {
            "revision_event_id": event.get("content_sha256"),
            "previous_event_id": values.get("previous_event_id") or event.get("previous_event_id"),
            "reason": values.get("reason"),
            "observed_at": values.get("observed_at"),
            "revision_at": values.get("revision_at"),
        }
        corrected = values.get("corrected_values")
        if corrected is not None:
            item["corrected_values"] = corrected
        out.append({key: value for key, value in item.items() if value is not None})
    return out


def public_signal(
    event: dict[str, Any],
    *,
    name: str | None,
    entry: dict[str, Any] | None,
    as_of_session: str,
    revisions: list[dict[str, Any]],
) -> dict[str, Any]:
    values = event.get("values") or {}
    entry_obj = public_entry(
        entry=entry,
        signal_date=str(event.get("signal_date") or ""),
        as_of_session=as_of_session,
    )
    evidence_status = "D1_RECORDED" if entry_obj.get("status") == "D1_RECORDED" else "D1_PENDING"
    row: dict[str, Any] = {
        "signal_id": event["content_sha256"],
        "signal_date": event.get("signal_date"),
        "symbol": event.get("symbol"),
        "selection": {
            "spec_id": PRACTICAL_SPEC_ID,
            "s9_spec_hash": values.get("s9_spec_hash") or APPROVED_IDENTITY["s9_spec_hash"],
            "engine_hash": values.get("engine_hash") or APPROVED_IDENTITY["engine_hash"],
            "practical_spec_hash": values.get("practical_spec_hash")
            or APPROVED_IDENTITY["practical_spec_hash"],
        },
        "evidence_status": evidence_status,
        "entry_rule": values.get("entry_rule") or ENTRY_RULE,
        "entry": entry_obj,
        "first_seen_event_id": event["content_sha256"],
    }
    if name:
        row["name"] = name
    corrections = public_corrections(revisions)
    if corrections:
        row["corrections"] = corrections
    return row


def assert_today_set(
    *,
    report: dict[str, Any] | None,
    today_symbols: set[str],
) -> None:
    expected = today_practical_symbols(report)
    if expected is None:
        return
    if expected != today_symbols:
        raise RejectedError(
            "REJECT_SOURCE_CONFLICT",
            "today_practical_v1_signals disagrees with SIGNAL_RECORDED",
            report=sorted(expected),
            events=sorted(today_symbols),
        )


def build_snapshot(
    *,
    as_of_session: str,
    published_at: str,
    signals: list[dict[str, Any]],
) -> dict[str, Any]:
    ordered = sorted(signals, key=lambda row: (str(row.get("signal_date")), str(row.get("symbol"))))
    today_ids = [
        str(row["signal_id"])
        for row in ordered
        if str(row.get("signal_date")) == as_of_session
    ]
    body = {
        "schema": SNAPSHOT_SCHEMA,
        "as_of_session": as_of_session,
        "published_at": published_at,
        "gate": GATE_PASS,
        "today_signal_ids": today_ids,
        "signals": ordered,
    }
    snapshot_id = sha256_canonical(body)
    return {"snapshot_id": snapshot_id, **body}


def evidence_body(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {key: snapshot[key] for key in snapshot if key != "snapshot_id"}


def latest_manifest(snapshot: dict[str, Any]) -> dict[str, Any]:
    as_of = snapshot["as_of_session"]
    return {
        "schema": LATEST_SCHEMA,
        "as_of_session": as_of,
        "snapshot_id": snapshot["snapshot_id"],
        "snapshot": f"snapshots/{as_of}.json",
    }

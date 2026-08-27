"""Duji Publisher V0 tests. Synthetic vaults only. Never touch production vault."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from app.research.duji_publisher.constants import (
    FORBIDDEN_PUBLIC_KEYS,
    FORBIDDEN_PUBLIC_SUBSTRINGS,
    PUBLIC_ROOT_RELATIVE,
    REJECTION_REASONS,
)
from app.research.duji_publisher.errors import RejectedError, SnapshotConflictError
from app.research.duji_publisher.gate import gate_signal
from app.research.duji_publisher.publisher import publish
from app.research.forward_evidence.constants import (
    APPROVED_PRACTICAL_SPEC_HASH,
    APPROVED_S9_ENGINE_HASH,
    APPROVED_S9_SPEC_HASH,
)
from app.research.forward_evidence.events import normalize_event
from app.research.forward_evidence.hashes import canonical_json
from app.research.forward_evidence.revision import revision_payload

DAY = "2026-08-25"
NEXT = "2026-08-26"
SYMBOL = "301588.SZ"
NAME = "美新科技"
SOURCE_HASHES = {"daily_hash": "abc123"}


def _identity_values(symbol: str, signal_date: str) -> dict[str, Any]:
    return {
        "signal_date": signal_date,
        "symbol": symbol,
        "s9_spec_hash": APPROVED_S9_SPEC_HASH,
        "engine_hash": APPROVED_S9_ENGINE_HASH,
        "practical_spec_hash": APPROVED_PRACTICAL_SPEC_HASH,
        "approved_s9_spec_hash": APPROVED_S9_SPEC_HASH,
        "approved_engine_hash": APPROVED_S9_ENGINE_HASH,
        "approved_practical_spec_hash": APPROVED_PRACTICAL_SPEC_HASH,
        "entry_rule": "D+1_OPEN",
        "discovery_cutoff": "2026-08-18",
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_event(vault: Path, payload: dict[str, Any]) -> dict[str, Any]:
    event = normalize_event(payload)
    stamp = str(event.get("signal_date") or "2026-01-01")
    dest = vault / "events" / stamp[0:4] / stamp[5:7] / f"{event['content_sha256']}.json"
    _write_json(dest, event)
    return event


def _commit(vault: Path, session_date: str, events: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    session_id = f"FE-{session_date}"
    hashes = [event["content_sha256"] for event in events]
    payload = {
        "session_id": session_id,
        "session_date": session_date,
        "event_hashes": hashes,
        "source_snapshot_hashes": ["snap"],
        "spec_hashes": [APPROVED_S9_SPEC_HASH],
        "code_hash": "forward-evidence-d1",
        "git_head": "deadbeef",
        "committed_at": f"{session_date}T15:00:01+08:00",
        "session_committed_event": hashes[-1] if hashes else "",
        **extra,
    }
    _write_json(vault / "sessions" / session_date / session_id / "COMMIT.json", payload)
    return payload


def _report(
    vault: Path,
    session_date: str,
    *,
    completeness: str = "PASS",
    run_status: str = "SESSION_COMMITTED",
    practical: list[tuple[str, str]] | None = None,
    integrity: str = "37/37",
    runner_integrity: str = "OK",
    source_hashes: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    practical = practical or []
    body: dict[str, Any] = {
        "session_date": session_date,
        "run_status": run_status,
        "completeness": completeness,
        "protected_integrity_before": integrity,
        "protected_integrity_after": integrity,
        "violations": [],
        "session_status": "ACCEPTED",
        "runner": {"integrity": runner_integrity, "session_status": "ACCEPTED", "violations": []},
        "source_snapshot_hashes": source_hashes if source_hashes is not None else dict(SOURCE_HASHES),
        "today_practical_v1_signals": [f"{code} {name}" for code, name in practical],
        "s9_stock_rows": [
            {
                "signal_date": session_date,
                "ts_code": code,
                "name": name,
                "Frozen_S9": "YES",
                "Practical_V1": "YES",
            }
            for code, name in practical
        ],
        "git_head": "should-not-leak",
        "git_status": "dirty",
        "branch": "strategy-arena-v1",
        "TUSHARE_TOKEN available": True,
        "api_failures": ["secret"],
        "files_created": ["data/forward_evidence/events/x.json"],
        "real_account_touched": False,
    }
    if extra:
        body.update(extra)
    _write_json(vault / "daily_reports" / f"{session_date}_manual_live.json", body)
    return body


def _snapshot_event(session_date: str, source_hashes: dict[str, str] | None = None) -> dict[str, Any]:
    hashes = source_hashes if source_hashes is not None else dict(SOURCE_HASHES)
    return {
        "event_type": "SOURCE_SNAPSHOT_RECORDED",
        "created_at": f"{session_date}T00:00:02+08:00",
        "session_id": f"FE-{session_date}",
        "signal_date": session_date,
        "symbol": "",
        "spec_id": "SOURCE-SNAPSHOT",
        "spec_hash": "snap",
        "source_snapshot_hash": "snap",
        "observation_time": f"{session_date}T00:00:02+08:00",
        "values": {"source_hashes": hashes, "source_statuses": {"daily_status": "COMPLETE"}, "evaluation": "FIRST_SEEN"},
        "previous_event_id": None,
        "code_hash": "forward-evidence-d1",
        "git_head": "deadbeef",
        "status": "STAGED",
    }


def _signal_event(
    session_date: str,
    symbol: str = SYMBOL,
    *,
    spec_id: str = "S9-PRACTICAL-V1",
    values: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "event_type": "SIGNAL_RECORDED",
        "created_at": f"{session_date}T15:00:00+08:00",
        "session_id": f"FE-{session_date}",
        "signal_date": session_date,
        "symbol": symbol,
        "spec_id": spec_id,
        "spec_hash": APPROVED_S9_SPEC_HASH,
        "source_snapshot_hash": "snap",
        "observation_time": f"{session_date}T15:00:00+08:00",
        "values": values if values is not None else _identity_values(symbol, session_date),
        "previous_event_id": None,
        "code_hash": "forward-evidence-d1",
        "git_head": "deadbeef",
        "status": "STAGED",
    }


def _entry_event(signal_date: str, entry_session: str, symbol: str = SYMBOL, raw_open: float = 28.24) -> dict[str, Any]:
    return {
        "event_type": "ENTRY_RECORDED",
        "created_at": f"{entry_session}T15:00:00+08:00",
        "session_id": f"FE-{entry_session}",
        "signal_date": signal_date,
        "symbol": symbol,
        "spec_id": "S9-ENTRY-D1-OPEN",
        "spec_hash": APPROVED_S9_SPEC_HASH,
        "source_snapshot_hash": "snap",
        "observation_time": f"{entry_session}T15:00:00+08:00",
        "values": {
            "signal_date": signal_date,
            "entry_session": entry_session,
            "symbol": symbol,
            "raw_open": raw_open,
            "adj_open": 28.717255999999995,
            "entry_rule": "D+1_OPEN",
        },
        "previous_event_id": None,
        "code_hash": "forward-evidence-d1",
        "git_head": "deadbeef",
        "status": "STAGED",
    }


def _pass_session(
    vault: Path,
    session_date: str,
    *,
    symbols: list[tuple[str, str]],
    extra_events: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    snap = _write_event(vault, _snapshot_event(session_date))
    written = [snap]
    for symbol, _name in symbols:
        written.append(_write_event(vault, _signal_event(session_date, symbol)))
    if extra_events:
        written.extend(extra_events)
    _commit(vault, session_date, written)
    _report(vault, session_date, practical=symbols)
    return written


def _walk_keys(payload: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(payload, dict):
        for key, value in payload.items():
            keys.add(str(key))
            keys |= _walk_keys(value)
    elif isinstance(payload, list):
        for item in payload:
            keys |= _walk_keys(item)
    return keys


def test_01_valid_committed_pass_signal_published(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    output = tmp_path / "duji_public"
    _pass_session(vault, DAY, symbols=[(SYMBOL, NAME)])
    result = publish(vault_root=vault, output_root=output, as_of_session=DAY, write=True)
    snapshot = result["snapshots"][0]
    assert snapshot["gate"] == "PASS"
    assert len(snapshot["signals"]) == 1
    row = snapshot["signals"][0]
    assert row["symbol"] == SYMBOL
    assert row["name"] == NAME
    assert row["signal_id"] == row["first_seen_event_id"]
    assert snapshot["today_signal_ids"] == [row["signal_id"]]
    assert (output / "snapshots" / f"{DAY}.json").is_file()
    assert (output / "latest.json").is_file()


def test_02_no_commit_reject(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    _write_event(vault, _snapshot_event(DAY))
    _write_event(vault, _signal_event(DAY))
    _report(vault, DAY, practical=[(SYMBOL, NAME)])
    with pytest.raises(RejectedError) as exc:
        publish(vault_root=vault, output_root=tmp_path / "out", as_of_session=DAY, write=False)
    assert exc.value.reason == "REJECT_NO_COMMIT"


def test_03_signal_hash_not_in_commit_reject() -> None:
    event = normalize_event(_signal_event(DAY))
    commit = {"event_hashes": ["not-the-signal"]}
    with pytest.raises(RejectedError) as exc:
        gate_signal(event, commit=commit)
    assert exc.value.reason == "REJECT_HASH_NOT_IN_COMMIT"


def test_04_data_quality_failed_reject(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    failed = _write_event(
        vault,
        {
            "event_type": "DATA_QUALITY_FAILED",
            "created_at": f"{DAY}T00:00:01+08:00",
            "session_id": f"FE-{DAY}",
            "signal_date": DAY,
            "symbol": "",
            "spec_id": "",
            "spec_hash": "",
            "source_snapshot_hash": "snap",
            "observation_time": f"{DAY}T00:00:01+08:00",
            "values": {"blocking_reasons": ["DAILY_FAILED"]},
            "previous_event_id": None,
            "code_hash": "x",
            "git_head": "y",
            "status": "STAGED",
        },
    )
    _commit(vault, DAY, [failed])
    _report(vault, DAY, completeness="BLOCKED", practical=[])
    with pytest.raises(RejectedError) as exc:
        publish(vault_root=vault, output_root=tmp_path / "out", as_of_session=DAY, write=False)
    assert exc.value.reason == "REJECT_DATA_QUALITY_FAILED"


def test_05_completeness_blocked_reject(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    snap = _write_event(vault, _snapshot_event(DAY))
    signal = _write_event(vault, _signal_event(DAY))
    _commit(vault, DAY, [snap, signal])
    _report(vault, DAY, completeness="BLOCKED", practical=[(SYMBOL, NAME)])
    with pytest.raises(RejectedError) as exc:
        publish(vault_root=vault, output_root=tmp_path / "out", as_of_session=DAY, write=False)
    assert exc.value.reason == "REJECT_COMPLETENESS_NOT_PASS"


def test_06_identity_mismatch_reject(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    snap = _write_event(vault, _snapshot_event(DAY))
    values = _identity_values(SYMBOL, DAY)
    values["s9_spec_hash"] = "0" * 64
    signal = _write_event(vault, _signal_event(DAY, values=values))
    _commit(vault, DAY, [snap, signal])
    _report(vault, DAY, practical=[(SYMBOL, NAME)])
    with pytest.raises(RejectedError) as exc:
        publish(vault_root=vault, output_root=tmp_path / "out", as_of_session=DAY, write=False)
    assert exc.value.reason == "REJECT_IDENTITY_HASH_MISMATCH"


def test_07_protected_integrity_missing_reject(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    snap = _write_event(vault, _snapshot_event(DAY))
    signal = _write_event(vault, _signal_event(DAY))
    _commit(vault, DAY, [snap, signal])
    with pytest.raises(RejectedError) as exc:
        publish(vault_root=vault, output_root=tmp_path / "out", as_of_session=DAY, write=False)
    assert exc.value.reason == "REJECT_PROTECTED_INTEGRITY_UNVERIFIED"


def test_08_non_practical_signal_reject(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    snap = _write_event(vault, _snapshot_event(DAY))
    signal = _write_event(vault, _signal_event(DAY, spec_id="S9-FROZEN"))
    _commit(vault, DAY, [snap, signal])
    _report(vault, DAY, practical=[(SYMBOL, NAME)])
    with pytest.raises(RejectedError) as exc:
        publish(vault_root=vault, output_root=tmp_path / "out", as_of_session=DAY, write=False)
    assert exc.value.reason == "REJECT_NOT_PRACTICAL_SIGNAL"


def test_09_signal_plus_accepted_entry_d1_recorded(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    _pass_session(vault, DAY, symbols=[(SYMBOL, NAME)])
    snap = _write_event(vault, _snapshot_event(NEXT))
    entry = _write_event(vault, _entry_event(DAY, NEXT, raw_open=28.24))
    _commit(vault, NEXT, [snap, entry])
    _report(vault, NEXT, practical=[])
    snapshot = publish(vault_root=vault, output_root=tmp_path / "out", as_of_session=NEXT, write=False)["snapshots"][0]
    assert snapshot["today_signal_ids"] == []
    row = snapshot["signals"][0]
    assert row["evidence_status"] == "D1_RECORDED"
    assert row["entry"]["status"] == "D1_RECORDED"
    assert row["entry"]["raw_open"] == 28.24
    assert row["entry"]["entry_session"] == NEXT
    assert "reason" not in row["entry"]


def test_10_signal_without_entry_d1_pending(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    _pass_session(vault, DAY, symbols=[(SYMBOL, NAME)])
    snapshot = publish(vault_root=vault, output_root=tmp_path / "out", as_of_session=DAY, write=False)["snapshots"][0]
    row = snapshot["signals"][0]
    assert row["evidence_status"] == "D1_PENDING"
    assert row["entry"] == {"status": "D1_PENDING", "reason": "D1_NOT_YET"}
    assert "NO_ENTRY" not in json.dumps(row)


def test_11_missing_name_still_publish_symbol(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    snap = _write_event(vault, _snapshot_event(DAY))
    signal = _write_event(vault, _signal_event(DAY))
    _commit(vault, DAY, [snap, signal])
    _report(vault, DAY, practical=[])
    report_path = vault / "daily_reports" / f"{DAY}_manual_live.json"
    body = json.loads(report_path.read_text(encoding="utf-8"))
    body["today_practical_v1_signals"] = [SYMBOL]
    body["s9_stock_rows"] = []
    _write_json(report_path, body)
    row = publish(vault_root=vault, output_root=tmp_path / "out", as_of_session=DAY, write=False)["snapshots"][0]["signals"][0]
    assert row["symbol"] == SYMBOL
    assert "name" not in row


def test_12_existing_identical_dated_snapshot_idempotent(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    output = tmp_path / "duji_public"
    _pass_session(vault, DAY, symbols=[(SYMBOL, NAME)])
    first = publish(vault_root=vault, output_root=output, as_of_session=DAY, write=True)
    before = (output / "snapshots" / f"{DAY}.json").read_bytes()
    second = publish(vault_root=vault, output_root=output, as_of_session=DAY, write=True)
    assert second["writes"][0]["action"] == "idempotent"
    assert (output / "snapshots" / f"{DAY}.json").read_bytes() == before
    assert first["snapshots"][0]["snapshot_id"] == second["snapshots"][0]["snapshot_id"]


def test_13_existing_different_dated_snapshot_fail_closed(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    output = tmp_path / "duji_public"
    _pass_session(vault, DAY, symbols=[(SYMBOL, NAME)])
    dest = output / "snapshots" / f"{DAY}.json"
    dest.parent.mkdir(parents=True)
    dest.write_text(
        canonical_json({"schema": "duji_public_snapshot.v0", "as_of_session": DAY, "signals": [], "gate": "PASS"})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SnapshotConflictError):
        publish(vault_root=vault, output_root=output, as_of_session=DAY, write=True)
    assert "signals" in json.loads(dest.read_text(encoding="utf-8"))
    assert not (output / "latest.json").exists()


def test_14_failed_publication_does_not_move_latest(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    output = tmp_path / "duji_public"
    _pass_session(vault, DAY, symbols=[(SYMBOL, NAME)])
    publish(vault_root=vault, output_root=output, as_of_session=DAY, write=True)
    latest_before = (output / "latest.json").read_text(encoding="utf-8")
    snap = _write_event(vault, _snapshot_event(NEXT))
    _commit(vault, NEXT, [snap])
    with pytest.raises(RejectedError):
        publish(vault_root=vault, output_root=output, as_of_session=NEXT, write=True)
    assert (output / "latest.json").read_text(encoding="utf-8") == latest_before


def test_15_public_json_contains_no_forbidden_internal_fields(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    output = tmp_path / "duji_public"
    _pass_session(vault, DAY, symbols=[(SYMBOL, NAME)])
    snapshot = publish(vault_root=vault, output_root=output, as_of_session=DAY, write=True)["snapshots"][0]
    keys = _walk_keys(snapshot)
    leaked = keys & FORBIDDEN_PUBLIC_KEYS
    assert not leaked
    text = json.dumps(snapshot)
    assert "git_head" not in text
    assert "TUSHARE" not in text
    assert "files_created" not in text
    assert PUBLIC_ROOT_RELATIVE.split("/")[0]  # sanity
    latest = json.loads((output / "latest.json").read_text(encoding="utf-8"))
    assert set(latest) == {"schema", "as_of_session", "snapshot_id", "snapshot"}


def test_16_no_forward_horizon_or_performance_fields(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    _pass_session(vault, DAY, symbols=[(SYMBOL, NAME)])
    snapshot = publish(vault_root=vault, output_root=tmp_path / "out", as_of_session=DAY, write=False)["snapshots"][0]
    blob = json.dumps(snapshot).lower()
    for needle in FORBIDDEN_PUBLIC_SUBSTRINGS:
        assert needle not in blob
    keys = _walk_keys(snapshot)
    assert "d20_return" not in keys
    assert "mfe20" not in keys
    assert "NO_ENTRY" not in keys


def test_17_revision_preserves_first_seen(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    snap = _write_event(vault, _snapshot_event(DAY))
    signal = _write_event(vault, _signal_event(DAY))
    revision = normalize_event(
        revision_payload(
            signal,
            session_id=f"FE-{DAY}",
            created_at=f"{DAY}T16:00:00+08:00",
            observation_time=f"{DAY}T16:00:00+08:00",
            revision_at=f"{DAY}T16:00:00+08:00",
            reason="test-correction",
            corrected_values={"note": "does-not-replace"},
            source_snapshot_hash="snap",
            code_hash="forward-evidence-d1",
            git_head="deadbeef",
        )
    )
    rev_path = vault / "events" / DAY[0:4] / DAY[5:7] / f"{revision['content_sha256']}.json"
    _write_json(rev_path, revision)
    _commit(vault, DAY, [snap, signal, revision])
    _report(vault, DAY, practical=[(SYMBOL, NAME)])
    row = publish(vault_root=vault, output_root=tmp_path / "out", as_of_session=DAY, write=False)["snapshots"][0]["signals"][0]
    assert row["first_seen_event_id"] == signal["content_sha256"]
    assert row["signal_id"] == signal["content_sha256"]
    assert row["selection"]["s9_spec_hash"] == APPROVED_S9_SPEC_HASH
    assert row["corrections"][0]["reason"] == "test-correction"
    assert row["corrections"][0]["previous_event_id"] == signal["content_sha256"]


def test_18_sqlite_unavailable_publisher_still_works(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    output = tmp_path / "duji_public"
    _pass_session(vault, DAY, symbols=[(SYMBOL, NAME)])
    (vault / "index.sqlite").write_bytes(b"this is not a database")
    snapshot = publish(vault_root=vault, output_root=output, as_of_session=DAY, write=True)["snapshots"][0]
    assert len(snapshot["signals"]) == 1
    assert snapshot["signals"][0]["symbol"] == SYMBOL


def test_rejection_reason_enum_complete() -> None:
    assert "REJECT_NO_COMMIT" in REJECTION_REASONS
    assert "REJECT_SOURCE_CONFLICT" in REJECTION_REASONS
    assert len(REJECTION_REASONS) == 11

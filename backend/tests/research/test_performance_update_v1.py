"""Daily PERFORMANCE updater. Synthetic vaults; live as_of 2026-09-01 checks after backfill."""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.research.forward_evidence.constants import SOURCE_COMPLETE
from app.research.forward_evidence.data_provider import SourceSnapshot
from app.research.forward_evidence.performance_update import (
    HARD_STOP_SESSION,
    PerformanceUpdateConflictError,
    PerformanceUpdateCutoffError,
    PerformanceUpdateSessionError,
    update_performance,
)
from test_historical_performance_v0 import (
    ENTRY_DAY,
    NEXT_DAY,
    SIGNAL_DAY,
    SYMBOL,
    _commit,
    _committed,
    _daily_row,
    _entry_event,
    _hashes,
    _opened,
    _report,
    _signal_event,
    _snaps,
    _snapshot_event,
    _write_event,
)

CREATED = "2026-08-27T21:00:00+08:00"
PENDING_SYMBOL = "605305.SH"


def _seed_days(vault: Path, *, include_entry: bool = True, completeness: str = "PASS") -> dict:
    snaps_by_day = {SIGNAL_DAY: _snaps(SIGNAL_DAY), ENTRY_DAY: _snaps(ENTRY_DAY)}
    signal = _write_event(vault, _signal_event())
    hashes_sig = _hashes(snaps_by_day[SIGNAL_DAY])
    snap_sig = _write_event(vault, _snapshot_event(SIGNAL_DAY, hashes_sig))
    _commit(
        vault,
        SIGNAL_DAY,
        [_write_event(vault, _opened(SIGNAL_DAY)), snap_sig, signal, _write_event(vault, _committed(SIGNAL_DAY))],
    )
    _report(vault, SIGNAL_DAY, source_hashes=hashes_sig)
    hashes = _hashes(snaps_by_day[ENTRY_DAY])
    snap = _write_event(vault, _snapshot_event(ENTRY_DAY, hashes))
    members = [_write_event(vault, _opened(ENTRY_DAY)), snap]
    entry = None
    if include_entry:
        entry = _write_event(vault, _entry_event())
        members.append(entry)
    members.append(_write_event(vault, _committed(ENTRY_DAY)))
    _commit(vault, ENTRY_DAY, members)
    _report(vault, ENTRY_DAY, completeness=completeness, source_hashes=hashes)
    return {"signal": signal, "entry": entry, "snaps": snaps_by_day}


def _loader(snaps_by_day: dict):
    def load(session: date):
        return snaps_by_day[session.isoformat()]

    return load


def _update(fe: Path, perf: Path, snaps_by_day: dict, *, as_of: str = ENTRY_DAY, write: bool = False, **kwargs):
    kwargs.setdefault("created_at", CREATED)
    kwargs.setdefault("committed_at", CREATED)
    return update_performance(
        as_of=as_of,
        write=write,
        fe_root=fe,
        perf_root=perf,
        snapshot_loader=_loader(snaps_by_day),
        **kwargs,
    )


def test_refuses_hard_stop_0902(tmp_path: Path) -> None:
    with pytest.raises(PerformanceUpdateCutoffError):
        update_performance(as_of="2026-09-02", fe_root=tmp_path / "fe", perf_root=tmp_path / "perf")
    with pytest.raises(PerformanceUpdateCutoffError):
        update_performance(as_of=HARD_STOP_SESSION, fe_root=tmp_path / "fe", perf_root=tmp_path / "perf")


def test_no_entry_does_not_write_performance(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_days(fe, include_entry=False)
    result = _update(fe, perf, seeded["snaps"], write=True)
    actions = {row.observation_session: row.action for row in result.sessions}
    assert actions[SIGNAL_DAY] == "skip_no_candidates"
    assert actions[ENTRY_DAY] == "skip_no_candidates"
    assert not list((perf / "events").rglob("*.json"))


def test_d1_pending_signal_has_no_observation(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_days(fe, include_entry=True)
    pending = _write_event(
        fe,
        {
            **_signal_event(PENDING_SYMBOL),
            "created_at": f"{ENTRY_DAY}T15:00:00+08:00",
            "session_id": f"FE-{ENTRY_DAY}",
            "signal_date": ENTRY_DAY,
            "observation_time": f"{ENTRY_DAY}T15:00:00+08:00",
            "values": {"signal_date": ENTRY_DAY, "symbol": PENDING_SYMBOL},
        },
    )
    commit_path = fe / "sessions" / ENTRY_DAY / f"FE-{ENTRY_DAY}" / "COMMIT.json"
    body = json.loads(commit_path.read_text(encoding="utf-8"))
    body["event_hashes"] = [pending["content_sha256"], *body["event_hashes"]]
    commit_path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    result = _update(fe, perf, seeded["snaps"], write=True)
    entry_row = next(row for row in result.sessions if row.observation_session == ENTRY_DAY)
    assert entry_row.action == "written"
    assert entry_row.observations == 1
    observed_symbols = {
        json.loads(path.read_text(encoding="utf-8")).get("symbol")
        for path in (perf / "events").rglob("*.json")
        if json.loads(path.read_text(encoding="utf-8")).get("event_type") == "PERFORMANCE_OBSERVED"
    }
    assert observed_symbols == {SYMBOL}
    assert PENDING_SYMBOL not in observed_symbols


def test_incomplete_session_does_not_write(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_days(fe, completeness="BLOCKED")
    with pytest.raises(PerformanceUpdateSessionError) as exc:
        _update(fe, perf, seeded["snaps"], write=True)
    assert exc.value.reason == "REJECT_COMPLETENESS_NOT_PASS"
    assert not list((perf / "events").rglob("*.json"))


def test_vintage_mismatch_does_not_write(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_days(fe)
    bad = dict(seeded["snaps"])
    bad[ENTRY_DAY] = {
        "trade_cal": seeded["snaps"][ENTRY_DAY]["trade_cal"],
        "daily": SourceSnapshot("daily", SOURCE_COMPLETE, (_daily_row(ENTRY_DAY, close=99.0),)),
        "adj_factor": seeded["snaps"][ENTRY_DAY]["adj_factor"],
    }
    with pytest.raises(PerformanceUpdateSessionError) as exc:
        _update(fe, perf, bad, write=True)
    assert exc.value.reason == "SNAPSHOT_VINTAGE_MISMATCH"
    assert not list((perf / "events").rglob("*.json"))


def test_write_then_rerun_is_idempotent(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_days(fe)
    first = _update(fe, perf, seeded["snaps"], write=True)
    files = sorted(path.read_bytes() for path in (perf / "events").rglob("*.json"))
    second = _update(fe, perf, seeded["snaps"], write=True, created_at="2026-08-29T09:00:00+08:00")
    assert {row.action for row in first.sessions if row.observation_session == ENTRY_DAY} == {"written"}
    assert {row.action for row in second.sessions if row.observation_session == ENTRY_DAY} == {"idempotent"}
    assert sorted(path.read_bytes() for path in (perf / "events").rglob("*.json")) == files
    observed = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (perf / "events").rglob("*.json")
        if json.loads(path.read_text(encoding="utf-8")).get("event_type") == "PERFORMANCE_OBSERVED"
    ]
    assert len(observed) == 1


def test_conflict_does_not_overwrite(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_days(fe)
    _update(fe, perf, seeded["snaps"], write=True)
    commit_path = perf / "sessions" / ENTRY_DAY / f"PERF-{ENTRY_DAY}" / "COMMIT.json"
    before_commit = commit_path.read_bytes()
    event_path = next(
        path
        for path in (perf / "events").rglob("*.json")
        if json.loads(path.read_text(encoding="utf-8")).get("event_type") == "PERFORMANCE_OBSERVED"
    )
    before_event = event_path.read_bytes()
    body = json.loads(commit_path.read_text(encoding="utf-8"))
    body["expected_observation_keys"] = [
        {**body["expected_observation_keys"][0], "symbol": "600000.SH"}
    ]
    commit_path.write_text(json.dumps(body) + "\n", encoding="utf-8")
    with pytest.raises(PerformanceUpdateConflictError):
        _update(fe, perf, seeded["snaps"], write=True)
    assert event_path.read_bytes() == before_event
    assert commit_path.read_bytes() != before_commit


def test_later_session_appends_not_overwrite(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_days(fe)
    next_snaps = _snaps(NEXT_DAY)
    hashes = _hashes(next_snaps)
    _commit(
        fe,
        NEXT_DAY,
        [
            _write_event(fe, _opened(NEXT_DAY)),
            _write_event(fe, _snapshot_event(NEXT_DAY, hashes)),
            _write_event(fe, _committed(NEXT_DAY)),
        ],
    )
    _report(fe, NEXT_DAY, source_hashes=hashes)
    snaps = {**seeded["snaps"], NEXT_DAY: next_snaps}
    first = _update(fe, perf, snaps, as_of=ENTRY_DAY, write=True)
    second = _update(fe, perf, snaps, as_of=NEXT_DAY, write=True)
    assert any(row.action == "written" and row.observation_session == ENTRY_DAY for row in first.sessions)
    assert any(row.action == "idempotent" and row.observation_session == ENTRY_DAY for row in second.sessions)
    assert any(row.action == "written" and row.observation_session == NEXT_DAY for row in second.sessions)
    observed = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (perf / "events").rglob("*.json")
        if json.loads(path.read_text(encoding="utf-8")).get("event_type") == "PERFORMANCE_OBSERVED"
    ]
    sessions = {event["values"]["observation_session"] for event in observed}
    assert sessions == {ENTRY_DAY, NEXT_DAY}


def test_live_as_of_0901_idempotent_skips_pending() -> None:
    from app.research.forward_evidence.paths import production_vault_root
    from app.research.forward_evidence.performance_paths import production_performance_root

    result = update_performance(as_of="2026-09-01", write=False)
    actions = {row.observation_session: row.action for row in result.sessions}
    assert actions["2026-08-25"] == "skip_no_candidates"
    assert actions["2026-08-26"] == "idempotent"
    assert actions["2026-08-27"] == "idempotent"
    assert actions["2026-08-28"] == "idempotent"
    assert actions["2026-08-31"] == "idempotent"
    assert actions["2026-09-01"] == "idempotent"
    observed_symbols = set()
    for row in result.sessions:
        if row.result is None:
            continue
        observed_symbols.update(event.get("symbol") for event in row.result.observations)
    assert PENDING_SYMBOL not in observed_symbols
    assert production_vault_root().exists()
    assert production_performance_root().exists()

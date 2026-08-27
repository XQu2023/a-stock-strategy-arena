"""PERF session lifecycle. Writes only to the performance vault. Default write=False."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.research.duji_publisher.errors import RejectedError
from app.research.duji_publisher.gate import commit_for_session, events_in_commit, gate_session
from app.research.duji_publisher.reader import load_all_events, load_commits
from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.completeness import snapshot_hash
from app.research.forward_evidence.constants import (
    DAILY_LEGITIMATE_ABSENCE,
    SOURCE_COMPLETE,
    SPEC_PERF_DAILY,
)
from app.research.forward_evidence.data_provider import SourceSnapshot
from app.research.forward_evidence.dates import parse_ymd
from app.research.forward_evidence.performance import (
    PERF_CODE_HASH,
    SPEC_PERF_DAILY_HASH,
    PerformanceContractError,
    observation_time_for,
    observation_values,
    performance_payload,
    trading_days_since_entry,
)
from app.research.forward_evidence.performance_events import (
    COMMIT_SCHEMA,
    PRACTICAL_SPEC_ID,
    SKIP_LEGITIMATE_SUSPENSION,
    normalize_perf_event,
    perf_session_id_for,
    require_perf_session_id,
)
from app.research.forward_evidence.performance_observe import (
    ObservationVintageUnprovenError,
    _finite_float,
    _rows_for,
    load_observation_snapshots,
    verify_observation_vintage,
)
from app.research.forward_evidence.performance_auth import (
    ProductionPerformanceWriteBlockedError,
    resolve_write_root,
)
from app.research.forward_evidence.performance_git_identity import (
    IdentityReader,
    assert_session_git_heads_consistent,
    verify_production_code_identity,
)
from app.research.forward_evidence.performance_vault import PerformanceEvidenceVault
from app.research.forward_evidence.suspend_semantics import classify_daily_suspend_coexistence

CST = timezone(timedelta(hours=8))
VINTAGE_OPTIONAL = ("trade_cal", "suspend_d")


def evidence_now() -> str:
    return datetime.now(CST).replace(microsecond=0).isoformat()


def evidence_recorded_after_session(observation_session: str, created_at: str, committed_at: str) -> bool:
    obs = date.fromisoformat(observation_session)
    return date.fromisoformat(created_at[:10]) > obs or date.fromisoformat(committed_at[:10]) > obs


class PerfSessionFail(RuntimeError):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass
class PerfSessionResult:
    observation_session: str
    session_id: str
    status: str
    reason: str = ""
    observations: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[dict[str, Any]] = field(default_factory=list)
    expected_observation_keys: list[dict[str, str]] = field(default_factory=list)
    commit: dict[str, Any] | None = None
    vintage: dict[str, Any] = field(default_factory=dict)
    wrote: bool = False
    created_at: str = ""
    committed_at: str = ""


def _lifecycle_event(
    *,
    event_type: str,
    session_id: str,
    observation_session: str,
    created_at: str,
    observation_time: str,
    values: dict[str, Any],
    source_snapshot_hash: str,
    git_head: str = "",
) -> dict[str, Any]:
    return normalize_perf_event(
        {
            "event_type": event_type,
            "created_at": created_at,
            "session_id": session_id,
            "signal_date": observation_session,
            "symbol": "",
            "spec_id": SPEC_PERF_DAILY,
            "spec_hash": SPEC_PERF_DAILY_HASH,
            "source_snapshot_hash": source_snapshot_hash,
            "observation_time": observation_time,
            "values": values,
            "previous_event_id": None,
            "code_hash": PERF_CODE_HASH,
            "git_head": str(git_head or ""),
            "status": "STAGED",
        }
    )


def _fe_context(fe_root: Path, observation_session: str) -> dict[str, Any]:
    events_by_hash = load_all_events(fe_root)
    commits = load_commits(fe_root)
    session_id = f"FE-{observation_session}"
    try:
        commit = commit_for_session(commits, session_id)
        if commit is None:
            raise PerfSessionFail("FE_COMMIT_MISSING")
        events = events_in_commit(commit, events_by_hash)
        gated = gate_session(vault_root=fe_root, commit=commit, events=events)
    except RejectedError as exc:
        reason = str(exc.reason or "FE_SESSION_NOT_TRUSTED")
        raise PerfSessionFail(reason) from exc
    snapshot_events = [event for event in events if event.get("event_type") == "SOURCE_SNAPSHOT_RECORDED"]
    if len(snapshot_events) != 1:
        raise PerfSessionFail("FE_SOURCE_SNAPSHOT_UNPROVEN")
    accepted: set[str] = set()
    for row in commits:
        for digest in row.get("event_hashes") or []:
            accepted.add(str(digest))
    return {
        "commit": gated["commit"],
        "events": gated["events"],
        "snapshot_event": snapshot_events[0],
        "events_by_hash": events_by_hash,
        "accepted": accepted,
        "commits": commits,
    }


def _candidates(context: dict[str, Any], observation_session: date) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    accepted = context["accepted"]
    events_by_hash: dict[str, dict[str, Any]] = context["events_by_hash"]
    signals: dict[tuple[str, str], list[dict[str, Any]]] = {}
    entries: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for event in events_by_hash.values():
        digest = str(event.get("content_sha256") or "")
        if digest not in accepted:
            continue
        key = (str(event.get("signal_date") or ""), str(event.get("symbol") or ""))
        if event.get("event_type") == "SIGNAL_RECORDED" and event.get("spec_id") == PRACTICAL_SPEC_ID and key[1]:
            signals.setdefault(key, []).append(event)
        if event.get("event_type") == "ENTRY_RECORDED" and key[1]:
            entries.setdefault(key, []).append(event)
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for key, entry_rows in entries.items():
        if len(entry_rows) != 1:
            raise PerfSessionFail("ENTRY_CONFLICT")
        entry = entry_rows[0]
        entry_session = parse_ymd((entry.get("values") or {}).get("entry_session"))
        if entry_session is None:
            raise PerfSessionFail("ENTRY_BASELINE_UNREADABLE")
        if entry_session > observation_session:
            continue
        signal_rows = signals.get(key) or []
        if not signal_rows:
            raise PerfSessionFail("UNACCEPTED_SIGNAL")
        if len(signal_rows) != 1:
            raise PerfSessionFail("SIGNAL_CONFLICT")
        pairs.append((signal_rows[0], entry))
    return pairs


def _assert_binding(signal: dict[str, Any], entry: dict[str, Any]) -> None:
    if str(signal.get("symbol") or "") != str(entry.get("symbol") or ""):
        raise PerfSessionFail("SIGNAL_ENTRY_SYMBOL_MISMATCH")
    if str(signal.get("signal_date") or "") != str(entry.get("signal_date") or ""):
        raise PerfSessionFail("SIGNAL_ENTRY_DATE_MISMATCH")
    entry_values = entry.get("values") or {}
    if str(entry_values.get("symbol") or entry.get("symbol") or "") != str(signal.get("symbol") or ""):
        raise PerfSessionFail("SIGNAL_ENTRY_SYMBOL_MISMATCH")
    if str(entry_values.get("signal_date") or entry.get("signal_date") or "") != str(signal.get("signal_date") or ""):
        raise PerfSessionFail("SIGNAL_ENTRY_DATE_MISMATCH")


def _suspend_complete(snapshots: dict[str, SourceSnapshot]) -> bool:
    snap = snapshots.get("suspend_d")
    return bool(snap is not None and snap.status == SOURCE_COMPLETE and not snap.truncated)


def _observe_one(
    *,
    signal: dict[str, Any],
    entry: dict[str, Any],
    observation_session: date,
    snapshots: dict[str, SourceSnapshot],
    calendar: TradingCalendar | None,
    source_snapshot_hash: str,
    source_hashes: dict[str, str],
    session_id: str,
    created_at: str,
    git_head: str = "",
) -> dict[str, Any] | dict[str, str]:
    _assert_binding(signal, entry)
    entry_values = entry.get("values") or {}
    entry_adj_open = _finite_float(entry_values.get("adj_open"))
    entry_session = parse_ymd(entry_values.get("entry_session"))
    if entry_adj_open is None or entry_session is None:
        raise PerfSessionFail("ENTRY_BASELINE_UNREADABLE")
    days = trading_days_since_entry(
        entry_session=entry_session,
        observation_session=observation_session,
        calendar=calendar,
    )
    if days is None:
        raise PerfSessionFail("TRADING_DAYS_UNRESOLVED")
    symbol = str(entry.get("symbol") or "")
    daily_rows = _rows_for(snapshots["daily"], symbol, observation_session)
    adj_rows = _rows_for(snapshots["adj_factor"], symbol, observation_session)
    if len(daily_rows) > 1 or len(adj_rows) > 1:
        raise PerfSessionFail("SOURCE_CONFLICT")
    if len(daily_rows) == 0:
        suspend_rows = _rows_for(snapshots["suspend_d"], symbol, observation_session) if snapshots.get("suspend_d") else []
        verdict = classify_daily_suspend_coexistence(
            has_daily=False,
            suspend_rows=suspend_rows,
            suspend_complete=_suspend_complete(snapshots),
        )
        if verdict["daily_class"] == DAILY_LEGITIMATE_ABSENCE:
            return {
                "symbol": symbol,
                "signal_date": str(signal.get("signal_date") or ""),
                "entry_event_id": str(entry.get("content_sha256") or ""),
                "reason": SKIP_LEGITIMATE_SUSPENSION,
            }
        raise PerfSessionFail("UNKNOWN_MISSING_BAR")
    if len(adj_rows) == 0:
        raise PerfSessionFail("MISSING_ADJ_FACTOR")
    raw_close = _finite_float(daily_rows[0].get("close"))
    raw_high = _finite_float(daily_rows[0].get("high"))
    adj_factor = _finite_float(adj_rows[0].get("adj_factor"))
    if raw_close is None or raw_high is None:
        raise PerfSessionFail("NONFINITE_PRICE")
    if adj_factor is None:
        raise PerfSessionFail("NONFINITE_ADJ_FACTOR")
    try:
        values = observation_values(
            observation_session=observation_session,
            entry_session=entry_session,
            signal_event_id=str(signal.get("content_sha256") or ""),
            entry_event_id=str(entry.get("content_sha256") or ""),
            entry_adj_open=entry_adj_open,
            raw_close=raw_close,
            raw_high=raw_high,
            adj_factor=adj_factor,
            trading_days_since_entry=days,
            source_snapshot_hash=source_snapshot_hash,
        )
    except PerformanceContractError as exc:
        raise PerfSessionFail("CONTRACT_FAILED") from exc
    for key in ("daily_hash", "adj_factor_hash", "trade_cal_hash"):
        if source_hashes.get(key):
            values[key] = source_hashes[key]
    payload = performance_payload(
        signal_date=str(signal.get("signal_date") or ""),
        symbol=symbol,
        observation_session=observation_session,
        values=values,
        source_snapshot_hash=source_snapshot_hash,
        session_id=session_id,
        created_at=created_at,
        git_head=git_head,
    )
    return normalize_perf_event(payload)


def verify_observation_vintage_strict(
    snapshot_event: dict[str, Any],
    snapshots: dict[str, SourceSnapshot],
) -> dict[str, Any]:
    vintage = verify_observation_vintage(snapshot_event, snapshots)
    stored = (snapshot_event.get("values") or {}).get("source_hashes") or {}
    for name in VINTAGE_OPTIONAL:
        expected = str(stored.get(f"{name}_hash") or "")
        snap = snapshots.get(name)
        if expected and snap is not None:
            got = snapshot_hash(snap)
            if got != expected:
                raise ObservationVintageUnprovenError(
                    f"{name} snapshot_hash {got} != accepted SOURCE_SNAPSHOT {expected}"
                )
            vintage["source_hashes"][f"{name}_hash"] = got
    return vintage


def run_performance_session(
    fe_root: Path,
    observation_session: date,
    *,
    perf_root: Path | None = None,
    snapshots: dict[str, SourceSnapshot] | None = None,
    write: bool = False,
    created_at: str | None = None,
    committed_at: str | None = None,
    calendar: TradingCalendar | None = None,
    git_head: str = "",
    production_authorized: bool = False,
    identity_reader: IdentityReader | None = None,
) -> PerfSessionResult:
    session_text = observation_session.isoformat()
    session_id = perf_session_id_for(session_text)
    require_perf_session_id(session_id, session_text)
    created = created_at or evidence_now()
    committed = committed_at or created
    write_root = resolve_write_root(
        write=write,
        production_authorized=production_authorized,
        perf_root=perf_root,
        session_id=session_id,
        observation_session=session_text,
        fe_root=Path(fe_root),
    )
    envelope_git_head = git_head
    if write and production_authorized is True:
        envelope_git_head = verify_production_code_identity(
            caller_git_head=git_head,
            identity_reader=identity_reader,
        )
    try:
        context = _fe_context(Path(fe_root), session_text)
        loaded = snapshots if snapshots is not None else load_observation_snapshots(Path(fe_root), observation_session)
        if "suspend_d" not in loaded:
            loaded = dict(loaded)
            loaded["suspend_d"] = SourceSnapshot("suspend_d", SOURCE_COMPLETE, ())
        vintage = verify_observation_vintage_strict(context["snapshot_event"], loaded)
        cal = calendar
        if cal is None and loaded.get("trade_cal") is not None:
            cal = TradingCalendar(list(loaded["trade_cal"].rows))
        pairs = _candidates(context, observation_session)
        source_hash = str(context["snapshot_event"].get("source_snapshot_hash") or "")
        source_hashes = dict(vintage.get("source_hashes") or {})
        observations: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        expected: list[dict[str, str]] = []
        for signal, entry in pairs:
            expected.append(
                {
                    "signal_date": str(signal.get("signal_date") or ""),
                    "symbol": str(entry.get("symbol") or ""),
                    "entry_event_id": str(entry.get("content_sha256") or ""),
                    "signal_event_id": str(signal.get("content_sha256") or ""),
                }
            )
            result = _observe_one(
                signal=signal,
                entry=entry,
                observation_session=observation_session,
                snapshots=loaded,
                calendar=cal,
                source_snapshot_hash=source_hash,
                source_hashes=source_hashes,
                session_id=session_id,
                created_at=created,
                git_head=envelope_git_head,
            )
            if result.get("event_type") == "PERFORMANCE_OBSERVED":
                observations.append(result)
            else:
                skipped.append(result)
    except ObservationVintageUnprovenError:
        return PerfSessionResult(
            observation_session=session_text,
            session_id=session_id,
            status="SESSION_FAIL",
            reason="SNAPSHOT_VINTAGE_MISMATCH",
            created_at=created,
            committed_at=committed,
        )
    except PerfSessionFail as exc:
        return PerfSessionResult(
            observation_session=session_text,
            session_id=session_id,
            status="SESSION_FAIL",
            reason=exc.reason,
            created_at=created,
            committed_at=committed,
        )

    fe_session_ids = sorted(
        {
            str(event.get("session_id") or "")
            for pair in pairs
            for event in pair
            if event.get("session_id")
        }
        | {f"FE-{session_text}"}
    )
    opened = _lifecycle_event(
        event_type="PERF_SESSION_OPENED",
        session_id=session_id,
        observation_session=session_text,
        created_at=created,
        observation_time=f"{session_text}T00:00:00+08:00",
        values={"observation_session": session_text, "session_id": session_id},
        source_snapshot_hash=source_hash,
        git_head=envelope_git_head,
    )

    def _commit_bundle(obs_rows: list[dict[str, Any]], opened_event: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        lifecycle = _lifecycle_event(
            event_type="PERF_SESSION_COMMITTED",
            session_id=session_id,
            observation_session=session_text,
            created_at=committed,
            observation_time=f"{session_text}T15:00:01+08:00",
            values={
                "observation_session": session_text,
                "performance_event_hashes": [row["content_sha256"] for row in obs_rows],
            },
            source_snapshot_hash=source_hash,
            git_head=envelope_git_head,
        )
        payload = {
            "schema": COMMIT_SCHEMA,
            "perf_session_id": session_id,
            "observation_session": session_text,
            "committed_at": committed,
            "evidence_recorded_after_session": evidence_recorded_after_session(session_text, created, committed),
            "performance_event_hashes": [row["content_sha256"] for row in obs_rows],
            "event_hashes": [
                opened_event["content_sha256"],
                *[row["content_sha256"] for row in obs_rows],
                lifecycle["content_sha256"],
            ],
            "source_fe_session_ids": fe_session_ids,
            "source_signal_event_ids": [row["signal_event_id"] for row in expected],
            "source_entry_event_ids": [row["entry_event_id"] for row in expected],
            "source_snapshot_hashes": [source_hash] if source_hash else [],
            "spec_id": SPEC_PERF_DAILY,
            "spec_hash": SPEC_PERF_DAILY_HASH,
            "expected_observation_keys": expected,
            "skipped": skipped,
            "code_hash": PERF_CODE_HASH,
            "git_head": envelope_git_head,
            "session_committed_event": lifecycle["content_sha256"],
        }
        return lifecycle, payload

    lifecycle_committed, commit = _commit_bundle(observations, opened)
    if write and production_authorized is True:
        assert_session_git_heads_consistent(
            verified_git_head=envelope_git_head,
            events=[opened, *observations, lifecycle_committed],
            commit=commit,
        )
    wrote = False
    if write:
        if write_root is None:
            raise ProductionPerformanceWriteBlockedError("perf_root is required for write")
        vault = PerformanceEvidenceVault(
            write_root,
            fe_root=Path(fe_root),
            production_authorized=production_authorized,
            git_head=envelope_git_head,
        )
        # FIRST_SEEN: persist then rebuild COMMIT from stored hashes so a later
        # created_at does not mint a second logical observation or COMMIT.
        opened = vault.append_event(opened)
        observations = [vault.append_event(row) for row in observations]
        lifecycle_committed, commit = _commit_bundle(observations, opened)
        lifecycle_committed = vault.append_event(lifecycle_committed)
        commit["session_committed_event"] = lifecycle_committed["content_sha256"]
        commit["event_hashes"] = [
            opened["content_sha256"],
            *[row["content_sha256"] for row in observations],
            lifecycle_committed["content_sha256"],
        ]
        if production_authorized is True:
            assert_session_git_heads_consistent(
                verified_git_head=envelope_git_head,
                events=[opened, *observations, lifecycle_committed],
                commit=commit,
            )
        vault.write_commit(commit)
        wrote = True
    return PerfSessionResult(
        observation_session=session_text,
        session_id=session_id,
        status="COMMITTED" if wrote else "DRY_RUN",
        observations=observations,
        skipped=skipped,
        expected_observation_keys=expected,
        commit=commit,
        vintage=vintage,
        wrote=wrote,
        created_at=created,
        committed_at=committed,
    )

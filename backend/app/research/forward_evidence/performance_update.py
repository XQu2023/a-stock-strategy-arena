"""Daily historical PERFORMANCE_OBSERVED updater.

Reuses frozen S9-PERF-DAILY-V1. Does not change SIGNAL/ENTRY semantics.
Price vintage is proven from accepted daily/adj_factor hashes. The live
trade_cal parquet grows after later sessions, so it is used only as a
trading-day index and is excluded from observation-day vintage proof.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable

from app.research.duji_publisher.errors import PublisherError
from app.research.duji_publisher.publisher_v1 import publish_v1
from app.research.duji_publisher.reader import load_commits
from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.dates import parse_ymd
from app.research.forward_evidence.events import DuplicateNaturalKeyError
from app.research.forward_evidence.paths import production_vault_root, repo_root
from app.research.forward_evidence.performance_accept import accepted_performance_events
from app.research.forward_evidence.performance_observe import load_observation_snapshots
from app.research.forward_evidence.performance_paths import production_performance_root
from app.research.forward_evidence.performance_session import (
    PerfSessionFail,
    PerfSessionResult,
    run_performance_session,
)
from app.research.forward_evidence.performance_events import perf_session_id_for
from app.research.forward_evidence.performance_vault import (
    COMMIT_NAME,
    PerfCommitConflictError,
)

HARD_STOP_SESSION = date(2026, 9, 2)
SnapshotLoader = Callable[[date], dict[str, Any]]


class PerformanceUpdateCutoffError(ValueError):
    """as_of is on or after the frozen hard stop."""


class PerformanceUpdateConflictError(RuntimeError):
    """Existing PERFORMANCE would be silently changed. Fail closed."""


class PerformanceUpdateSessionError(RuntimeError):
    def __init__(self, observation_session: str, reason: str) -> None:
        self.observation_session = observation_session
        self.reason = reason
        super().__init__(f"{observation_session}: {reason}")


@dataclass
class SessionUpdate:
    observation_session: str
    action: str
    reason: str = ""
    observations: int = 0
    skipped: list[dict[str, Any]] = field(default_factory=list)
    result: PerfSessionResult | None = None


@dataclass
class PerformanceUpdateResult:
    as_of: str
    write: bool
    sessions: list[SessionUpdate] = field(default_factory=list)
    export: dict[str, Any] | None = None


def require_as_of_before_hard_stop(as_of: date | str) -> date:
    day = as_of if isinstance(as_of, date) else parse_ymd(as_of)
    if day is None:
        raise PerformanceUpdateCutoffError(f"invalid as_of: {as_of!r}")
    if day >= HARD_STOP_SESSION:
        raise PerformanceUpdateCutoffError(
            f"as_of {day.isoformat()} is frozen; do not process {HARD_STOP_SESSION.isoformat()} or later"
        )
    return day


def fe_observation_sessions(fe_root: Path, as_of: date) -> list[date]:
    days: list[date] = []
    for commit in load_commits(fe_root):
        session = parse_ymd(commit.get("session_date") or "")
        if session is None:
            continue
        if session > as_of or session >= HARD_STOP_SESSION:
            continue
        days.append(session)
    return sorted(set(days))


def price_snapshots_for_session(
    fe_root: Path,
    observation_session: date,
    *,
    snapshot_loader: SnapshotLoader | None = None,
) -> tuple[dict[str, Any], TradingCalendar | None]:
    loaded = snapshot_loader(observation_session) if snapshot_loader is not None else load_observation_snapshots(
        fe_root, observation_session
    )
    calendar = None
    trade_cal = loaded.get("trade_cal")
    if trade_cal is not None:
        calendar = TradingCalendar(list(trade_cal.rows))
    snaps = {name: snap for name, snap in loaded.items() if name != "trade_cal"}
    return snaps, calendar


def observation_fingerprint(event: dict[str, Any]) -> tuple[Any, ...]:
    values = event.get("values") if isinstance(event.get("values"), dict) else {}
    return (
        str(event.get("symbol") or ""),
        str(event.get("signal_date") or ""),
        str(values.get("observation_session") or ""),
        str(values.get("signal_event_id") or ""),
        str(values.get("entry_event_id") or ""),
        values.get("raw_close"),
        values.get("raw_high"),
        values.get("adj_close"),
        values.get("return_from_entry_close"),
        values.get("return_from_entry_high"),
        values.get("entry_adj_open"),
        values.get("trading_days_since_entry"),
    )


def load_perf_commit(perf_root: Path, observation_session: str) -> dict[str, Any] | None:
    path = Path(perf_root) / "sessions" / observation_session / perf_session_id_for(observation_session) / COMMIT_NAME
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else None


def _fingerprints(events: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return sorted(observation_fingerprint(event) for event in events)


def _assert_existing_session_matches(
    *,
    commit: dict[str, Any],
    stored: list[dict[str, Any]],
    dry: PerfSessionResult,
) -> None:
    stored_obs = [event for event in stored if event.get("event_type") == "PERFORMANCE_OBSERVED"]
    if _fingerprints(stored_obs) != _fingerprints(dry.observations):
        raise PerformanceUpdateConflictError(
            f"existing PERFORMANCE for {dry.observation_session} does not match recomputed observation"
        )
    expected_stored = [
        (str(row.get("signal_date") or ""), str(row.get("symbol") or ""), str(row.get("entry_event_id") or ""))
        for row in (commit.get("expected_observation_keys") or [])
    ]
    expected_dry = [
        (str(row.get("signal_date") or ""), str(row.get("symbol") or ""), str(row.get("entry_event_id") or ""))
        for row in dry.expected_observation_keys
    ]
    if sorted(expected_stored) != sorted(expected_dry):
        raise PerformanceUpdateConflictError(
            f"existing PERF COMMIT candidates for {dry.observation_session} do not match recomputation"
        )


def _run_one(
    *,
    fe_root: Path,
    observation_session: date,
    snapshots: dict[str, Any],
    calendar: TradingCalendar | None,
    write: bool,
    perf_root: Path | None,
    git_head: str,
    production_authorized: bool,
    created_at: str | None,
    committed_at: str | None,
    identity_reader: Any = None,
) -> PerfSessionResult:
    return run_performance_session(
        fe_root,
        observation_session,
        snapshots=snapshots,
        calendar=calendar,
        write=write,
        perf_root=perf_root,
        git_head=git_head,
        production_authorized=production_authorized,
        created_at=created_at,
        committed_at=committed_at,
        identity_reader=identity_reader,
    )


def update_performance(
    *,
    as_of: date | str,
    write: bool = False,
    fe_root: Path | None = None,
    perf_root: Path | None = None,
    repo: Path | None = None,
    git_head: str = "",
    production_authorized: bool = False,
    snapshot_loader: SnapshotLoader | None = None,
    export_root: Path | None = None,
    created_at: str | None = None,
    committed_at: str | None = None,
    identity_reader: Any = None,
) -> PerformanceUpdateResult:
    root = repo or repo_root()
    as_of_day = require_as_of_before_hard_stop(as_of)
    vault = Path(fe_root) if fe_root is not None else production_vault_root(repo=root)
    perf = Path(perf_root) if perf_root is not None else production_performance_root(repo=root)
    result = PerformanceUpdateResult(as_of=as_of_day.isoformat(), write=write)
    for session in fe_observation_sessions(vault, as_of_day):
        snaps, calendar = price_snapshots_for_session(
            vault, session, snapshot_loader=snapshot_loader
        )
        dry = _run_one(
            fe_root=vault,
            observation_session=session,
            snapshots=snaps,
            calendar=calendar,
            write=False,
            perf_root=perf,
            git_head=git_head,
            production_authorized=False,
            created_at=created_at,
            committed_at=committed_at,
        )
        if dry.status == "SESSION_FAIL":
            raise PerformanceUpdateSessionError(dry.observation_session, dry.reason)
        if not dry.expected_observation_keys:
            result.sessions.append(
                SessionUpdate(
                    observation_session=dry.observation_session,
                    action="skip_no_candidates",
                    reason="NO_ENTRY_RECORDED",
                    skipped=list(dry.skipped),
                    result=dry,
                )
            )
            continue
        existing = load_perf_commit(perf, dry.observation_session) if perf.exists() else None
        if existing is not None:
            stored = accepted_performance_events(
                perf, through_observation_session=dry.observation_session
            )
            stored = [
                event
                for event in stored
                if str((event.get("values") or {}).get("observation_session") or "")
                == dry.observation_session
            ]
            _assert_existing_session_matches(commit=existing, stored=stored, dry=dry)
            result.sessions.append(
                SessionUpdate(
                    observation_session=dry.observation_session,
                    action="idempotent",
                    observations=len(dry.observations),
                    skipped=list(dry.skipped),
                    result=dry,
                )
            )
            continue
        if not write:
            result.sessions.append(
                SessionUpdate(
                    observation_session=dry.observation_session,
                    action="dry_run",
                    observations=len(dry.observations),
                    skipped=list(dry.skipped),
                    result=dry,
                )
            )
            continue
        written = _run_one(
            fe_root=vault,
            observation_session=session,
            snapshots=snaps,
            calendar=calendar,
            write=True,
            perf_root=perf,
            git_head=git_head,
            production_authorized=production_authorized,
            created_at=created_at,
            committed_at=committed_at,
            identity_reader=identity_reader,
        )
        if written.status == "SESSION_FAIL":
            raise PerformanceUpdateSessionError(written.observation_session, written.reason)
        result.sessions.append(
            SessionUpdate(
                observation_session=written.observation_session,
                action="written" if written.wrote else "dry_run",
                observations=len(written.observations),
                skipped=list(written.skipped),
                result=written,
            )
        )
    if export_root is not None:
        result.export = publish_v1(
            vault_root=vault,
            perf_root=perf,
            output_root=Path(export_root),
            as_of_session=as_of_day.isoformat(),
            write=True,
            repo=root,
        )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Update historical PERFORMANCE_OBSERVED through as_of")
    parser.add_argument("--as-of", dest="as_of", required=True, help="YYYY-MM-DD inclusive, before 2026-09-02")
    parser.add_argument("--write", action="store_true", help="write new PERF sessions")
    parser.add_argument("--production-authorized", action="store_true")
    parser.add_argument("--git-head", dest="git_head", default="", help="full SHA required for production writes")
    parser.add_argument("--export-root", dest="export_root", default=None, help="isolated V1 snapshot output")
    args = parser.parse_args(argv)
    try:
        result = update_performance(
            as_of=args.as_of,
            write=bool(args.write),
            production_authorized=bool(args.production_authorized),
            git_head=str(args.git_head or ""),
            export_root=Path(args.export_root) if args.export_root else None,
        )
    except (
        PerformanceUpdateCutoffError,
        PerformanceUpdateConflictError,
        PerformanceUpdateSessionError,
        DuplicateNaturalKeyError,
        PerfCommitConflictError,
        PerfSessionFail,
        PublisherError,
    ) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    summary = {
        "ok": True,
        "as_of": result.as_of,
        "write": result.write,
        "sessions": [
            {
                "observation_session": row.observation_session,
                "action": row.action,
                "reason": row.reason,
                "observations": row.observations,
                "skipped": row.skipped,
            }
            for row in result.sessions
        ],
        "export": bool(result.export),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

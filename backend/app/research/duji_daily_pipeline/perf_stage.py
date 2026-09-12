"""PERF stage. Uses run_performance_session only. Never performance_update CLI."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Callable

from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.completeness import snapshot_hash
from app.research.forward_evidence.hashes import sha256_file
from app.research.forward_evidence.performance import SPEC_PERF_DAILY_HASH
from app.research.forward_evidence.constants import SPEC_PERF_DAILY
from app.research.forward_evidence.performance_events import SKIP_LEGITIMATE_SUSPENSION, perf_session_id_for
from app.research.forward_evidence.performance_observe import (
    ObservationVintageUnprovenError,
    load_observation_snapshots,
)
from app.research.forward_evidence.performance_paths import production_performance_root
from app.research.forward_evidence.performance_session import (
    PerfSessionResult,
    _fe_context,
    run_performance_session,
)
from app.research.forward_evidence.paths import production_vault_root

EXPECTED_PERF_SPEC_HASH = "fe147b6d3bc580c886c9fbabb1e52fb057b49f7412fab32c3b7e8ba422a0be5b"

PerfRunner = Callable[..., PerfSessionResult]


def perf_root(repo: Path) -> Path:
    return production_performance_root(repo=repo)


def perf_commit_path(repo: Path, session: date) -> Path:
    day = session.isoformat()
    return perf_root(repo) / "sessions" / day / perf_session_id_for(day) / "COMMIT.json"


def verify_perf_session(repo: Path, session: date) -> dict[str, Any]:
    day = session.isoformat()
    path = perf_commit_path(repo, session)
    if not path.is_file():
        raise PipelineStop("PERF_COMMIT_MISSING", f"PERF COMMIT missing for {day}")
    payload = __import__("json").loads(path.read_text(encoding="utf-8"))
    if str(payload.get("spec_id") or "") != SPEC_PERF_DAILY:
        raise PipelineStop("PERF_SPEC_MISMATCH", f"spec_id={payload.get('spec_id')}")
    spec_hash = str(payload.get("spec_hash") or "")
    if spec_hash != SPEC_PERF_DAILY_HASH or spec_hash != EXPECTED_PERF_SPEC_HASH:
        raise PipelineStop("PERF_SPEC_MISMATCH", f"spec_hash={spec_hash}")
    if not payload.get("session_committed_event"):
        raise PipelineStop("PERF_NOT_COMMITTED", f"PERF COMMIT has no session_committed_event for {day}")
    skipped = list(payload.get("skipped") or [])
    unexplained = [
        row
        for row in skipped
        if str((row.get("values") or {}).get("skip_reason") or row.get("reason") or "")
        not in {"", SKIP_LEGITIMATE_SUSPENSION}
        and str(row.get("event_type") or "") != "PERFORMANCE_OBSERVED"
    ]
    # skipped rows in COMMIT are observation skips; reject unknown reasons only
    for row in skipped:
        reason = str((row.get("values") or {}).get("skip_reason") or row.get("reason") or "")
        if reason and reason != SKIP_LEGITIMATE_SUSPENSION:
            raise PipelineStop("PERF_UNEXPLAINED_SKIP", f"unexplained PERF skip {reason} on {day}")
    return {
        "session": day,
        "status": "PERF_READY",
        "action": "verified",
        "commit_sha256": sha256_file(path),
        "spec_id": SPEC_PERF_DAILY,
        "spec_hash": spec_hash,
        "observation_count": len(payload.get("performance_event_hashes") or []),
        "skipped": len(skipped),
        "unexplained": len(unexplained),
    }


def snapshots_for_perf(repo: Path, session: date) -> dict[str, Any]:
    """Load daily+adj snapshots. Omit rewritten trade_cal from SOURCE_SNAPSHOT."""
    fe = production_vault_root(repo=repo)
    loaded = load_observation_snapshots(fe, session)
    context = _fe_context(fe, session.isoformat())
    stored = (context["snapshot_event"].get("values") or {}).get("source_hashes") or {}
    expected_cal = str(stored.get("trade_cal_hash") or "")
    cal = loaded.get("trade_cal")
    if cal is not None and expected_cal and snapshot_hash(cal) != expected_cal:
        loaded = dict(loaded)
        loaded.pop("trade_cal", None)
    return loaded


def run_perf_stage(
    repo: Path,
    sessions: list[date],
    *,
    calendar: TradingCalendar,
    dry_run: bool,
    git_head: str,
    runner: PerfRunner | None = None,
    production_authorized: bool = True,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    execute = runner or run_performance_session
    fe = production_vault_root(repo=repo)
    root = perf_root(repo)
    for session in sessions:
        day = session.isoformat()
        if perf_commit_path(repo, session).is_file():
            rows.append(verify_perf_session(repo, session))
            continue
        if dry_run:
            rows.append({"session": day, "status": "PERF_MISSING", "action": "would_run"})
            continue
        kwargs = {
            "perf_root": root,
            "write": True,
            "calendar": calendar,
            "git_head": git_head,
            "production_authorized": production_authorized,
        }
        if runner is None:
            try:
                kwargs["snapshots"] = snapshots_for_perf(repo, session)
            except ObservationVintageUnprovenError as exc:
                raise PipelineStop("PERF_VINTAGE_UNPROVEN", str(exc), session=day) from exc
        result = execute(fe, session, **kwargs)
        if getattr(result, "status", None) != "COMMITTED":
            reason = getattr(result, "reason", None) or getattr(result, "status", "PERF_FAILED")
            raise PipelineStop("PERF_EXECUTION_FAILED", str(reason), session=day)
        skipped = list(getattr(result, "skipped", None) or [])
        for row in skipped:
            reason = str((row.get("values") or {}).get("skip_reason") or row.get("reason") or "")
            if reason and reason != SKIP_LEGITIMATE_SUSPENSION:
                raise PipelineStop("PERF_UNEXPLAINED_SKIP", f"unexplained PERF skip {reason} on {day}")
        rows.append(verify_perf_session(repo, session))
    if any(row.get("status") != "PERF_READY" for row in rows):
        raise PipelineStop("PERF_NOT_READY", "one or more PERF sessions are not ready")
    latest = rows[-1] if rows else {}
    return {
        "status": "PERF_READY",
        "sessions": rows,
        "latest": latest.get("session"),
        "hash": latest.get("commit_sha256"),
    }

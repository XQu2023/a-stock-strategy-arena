"""Daily FE stage. Reuses committed manual_live_session. Never rewrites accepted history."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Callable

from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.duji_publisher.constants import (
    GATE_PASS,
    INTEGRITY_OK,
    PROTECTED_OK,
    RUN_STATUS_COMMITTED,
    SESSION_ACCEPTED,
)
from app.research.duji_publisher.gate import commit_for_session
from app.research.duji_publisher.reader import load_commits, load_daily_report
from app.research.duji_strength_evidence_contract_v1.contract import assert_session_contract
from app.research.duji_strength_evidence_contract_v1.errors import StrengthEvidenceError
from app.research.duji_strength_evidence_contract_v1.paths import contract_required
from app.research.forward_evidence.events import DuplicateNaturalKeyError
from app.research.forward_evidence.hashes import sha256_file
from app.research.forward_evidence.manual_live_session import existing_committed_session, run_session
from app.research.forward_evidence.paths import production_vault_root
from app.research.tushare.client import TokenMissingError

FeRunner = Callable[[Path, date], int]


def fe_root(repo: Path) -> Path:
    return production_vault_root(repo=repo)


def commit_path(repo: Path, session: date) -> Path:
    day = session.isoformat()
    return fe_root(repo) / "sessions" / day / f"FE-{day}" / "COMMIT.json"


def verify_fe_session(repo: Path, session: date) -> dict[str, Any]:
    day = session.isoformat()
    path = commit_path(repo, session)
    if not path.is_file():
        raise PipelineStop("FE_COMMIT_MISSING", f"FE COMMIT missing for {day}")
    commits = load_commits(fe_root(repo))
    commit = commit_for_session(commits, f"FE-{day}")
    if commit is None:
        raise PipelineStop("FE_COMMIT_MISSING", f"FE COMMIT not loadable for {day}")
    if not commit.get("session_committed_event") and not commit.get("committed_at"):
        raise PipelineStop("FE_NOT_ACCEPTED", f"FE COMMIT is not committed for {day}")
    report = load_daily_report(fe_root(repo), day)
    if report is None:
        raise PipelineStop("FE_REPORT_MISSING", f"daily report missing for {day}")
    if str(report.get("completeness") or "") != GATE_PASS:
        raise PipelineStop("FE_COMPLETENESS_FAIL", f"completeness is not PASS for {day}")
    if report.get("unknown_missing") not in (0, None):
        raise PipelineStop("FE_UNKNOWN_MISSING", f"unknown_missing={report.get('unknown_missing')}")
    if str(report.get("run_status") or "") != RUN_STATUS_COMMITTED:
        raise PipelineStop("FE_NOT_ACCEPTED", f"run_status={report.get('run_status')}")
    runner = report.get("runner") or {}
    session_status = str(runner.get("session_status") or report.get("session_status") or "")
    if session_status and session_status != SESSION_ACCEPTED:
        raise PipelineStop("FE_NOT_ACCEPTED", f"session_status={session_status}")
    before = str(report.get("protected_integrity_before") or PROTECTED_OK)
    after = str(report.get("protected_integrity_after") or PROTECTED_OK)
    integrity = str(runner.get("integrity") or INTEGRITY_OK)
    if before != PROTECTED_OK or after != PROTECTED_OK or integrity != INTEGRITY_OK:
        raise PipelineStop("FE_PROTECTED_INTEGRITY", "protected fingerprints not 37/37 OK")
    if contract_required(session):
        try:
            assert_session_contract(repo, session)
        except StrengthEvidenceError as exc:
            raise PipelineStop(exc.reason, str(exc)) from exc
    return {
        "session": day,
        "status": "FE_READY",
        "action": "verified",
        "commit_sha256": sha256_file(path),
        "session_committed_event": str(commit.get("session_committed_event") or ""),
        "completeness": GATE_PASS,
        "unknown_missing": 0,
        "zero_signal": int((report.get("runner") or {}).get("signal_count") or report.get("signal_count") or 0) == 0,
    }


def latest_fe_ready(repo: Path, sessions: list[date]) -> date | None:
    ready: date | None = None
    for day in sessions:
        if existing_committed_session(repo, day):
            verify_fe_session(repo, day)
            ready = day
        else:
            break
    return ready


def run_fe_stage(
    repo: Path,
    sessions: list[date],
    *,
    dry_run: bool,
    runner: FeRunner | None = None,
    token_available: bool | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    execute = runner or run_session
    for session in sessions:
        day = session.isoformat()
        if existing_committed_session(repo, session):
            rows.append(verify_fe_session(repo, session))
            continue
        if dry_run:
            rows.append({"session": day, "status": "FE_MISSING", "action": "would_run"})
            continue
        needed = token_available
        if needed is False:
            raise PipelineStop("TOKEN_UNAVAILABLE", f"TUSHARE_TOKEN required to fetch FE {day}")
        try:
            code = execute(repo, session)
        except TokenMissingError as exc:
            raise PipelineStop("TOKEN_UNAVAILABLE", str(exc) or f"token missing for FE {day}") from exc
        except DuplicateNaturalKeyError as exc:
            raise PipelineStop("DUPLICATE_NATURAL_KEY", str(exc)) from exc
        except StrengthEvidenceError as exc:
            raise PipelineStop(exc.reason, str(exc)) from exc
        except PipelineStop:
            raise
        except Exception as exc:
            raise PipelineStop("FE_EXECUTION_FAILED", f"{type(exc).__name__}: {exc}") from exc
        if code != 0:
            raise PipelineStop("FE_EXECUTION_FAILED", f"official Daily FE exit {code} for {day}")
        rows.append(verify_fe_session(repo, session))
    if any(row.get("status") != "FE_READY" for row in rows):
        raise PipelineStop("FE_NOT_READY", "one or more FE sessions are not ready")
    latest = rows[-1] if rows else {}
    return {
        "status": "FE_READY",
        "sessions": rows,
        "latest": latest.get("session"),
        "hash": latest.get("commit_sha256"),
    }

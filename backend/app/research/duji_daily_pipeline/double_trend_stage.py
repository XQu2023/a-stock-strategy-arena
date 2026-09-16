"""Independent A20/A40 sibling stage for the DUJI daily pipeline."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from app.research.duji_daily_pipeline.errors import PipelineStop

ENGINEERING_COMMIT = "a10b7994fe218326bc5b1fc11bcf7662403754ac"
RUNNER_REL = Path("scripts/run_duji_a20_a40_daily_v1.py")
PUBLIC_REL = Path("data/duji_double_trend/v1/latest.json")
Runner = Callable[..., dict[str, Any]]
Publisher = Callable[..., dict[str, Any]]


def resolve_engine_root(repo: Path) -> Path:
    proc = subprocess.run(
        ["git", "-C", str(repo), "worktree", "list", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise PipelineStop("A20_A40_ENGINE_UNAVAILABLE", "git worktree discovery failed")
    current: dict[str, str] = {}
    candidates: list[Path] = []
    for raw in [*proc.stdout.splitlines(), ""]:
        if raw:
            key, _, value = raw.partition(" ")
            current[key] = value
            continue
        if current.get("HEAD") == ENGINEERING_COMMIT and current.get("worktree"):
            root = Path(current["worktree"]).resolve()
            if (root / RUNNER_REL).is_file():
                candidates.append(root)
        current = {}
    if len(candidates) != 1:
        raise PipelineStop(
            "A20_A40_ENGINE_UNAVAILABLE",
            f"expected one pinned engine worktree, found {len(candidates)}",
        )
    return candidates[0]


def _parse_result(stdout: str) -> dict[str, Any]:
    for line in reversed((stdout or "").splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return {}


def run_engine(
    *,
    repo: Path,
    session_date: str,
    output_root: Path,
    dry_run: bool,
) -> dict[str, Any]:
    engine = resolve_engine_root(repo)
    cmd = [
        sys.executable,
        str(engine / RUNNER_REL),
        "--session",
        session_date,
        "--output-root",
        str(output_root),
    ]
    if dry_run:
        cmd.append("--dry-run")
    proc = subprocess.run(
        cmd,
        cwd=str(engine),
        capture_output=True,
        text=True,
        check=False,
    )
    result = _parse_result(proc.stdout)
    if proc.returncode != 0 or not result.get("ok"):
        raise PipelineStop(
            str(result.get("error_code") or "A20_A40_ENGINE_FAILED"),
            str(result.get("message") or proc.stderr[-2000:] or "A20/A40 failed"),
        )
    return result


def publish_candidate(
    *,
    website_root: Path,
    source: Path,
    session_date: str,
) -> dict[str, Any]:
    python = website_root / ".venv/bin/python"
    executable = str(python) if python.is_file() else sys.executable
    destination = website_root / PUBLIC_REL
    proc = subprocess.run(
        [
            executable,
            "-m",
            "pipeline.double_trend_publication",
            "--source",
            str(source),
            "--destination",
            str(destination),
            "--expected-session",
            session_date,
        ],
        cwd=str(website_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise PipelineStop(
            "A20_A40_PUBLICATION_FAILED",
            proc.stderr[-2000:] or proc.stdout[-2000:],
        )
    payload = json.loads(destination.read_text(encoding="utf-8"))
    if str(payload.get("as_of_session") or "") != session_date:
        raise PipelineStop("A20_A40_PUBLICATION_FAILED", "published session mismatch")
    return {
        "status": "PUBLISHED_ATOMICALLY",
        "published_session": session_date,
        "artifact_hash": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "a20_event_count": len(payload.get("a20_new") or []),
        "a40_event_count": len(payload.get("a40_new") or []),
    }


def run_double_trend_stage(
    *,
    repo: Path,
    website_root: Path | None,
    session_date: str,
    dry_run: bool,
    runner: Runner | None = None,
    publisher: Publisher | None = None,
) -> dict[str, Any]:
    output = (
        repo
        / "tmp/audit/duji_daily_pipeline/double_trend"
        / session_date
    )
    execute = runner or run_engine
    result = execute(
        repo=repo,
        session_date=session_date,
        output_root=output,
        dry_run=dry_run,
    )
    report = {
        "execution_status": str(result.get("engine_status") or "PASS"),
        "resolved_session": str(result.get("resolved_session") or session_date),
        "data_complete": bool(result.get("data_complete")),
        "a20_event_count": int(result.get("a20_event_count") or 0),
        "a40_event_count": int(result.get("a40_event_count") or 0),
        "artifact_hash": str(result.get("artifact_hash") or ""),
        "publication_status": "DRY_RUN_NOT_PUBLISHED",
        "error_code": None,
        "output_root": str(output),
    }
    if report["resolved_session"] != session_date or not report["data_complete"]:
        raise PipelineStop("A20_A40_SESSION_GATE_FAILED", "engine session/data mismatch")
    if dry_run:
        return report
    if website_root is None:
        raise PipelineStop("A20_A40_PUBLICATION_FAILED", "website root unavailable")
    publish = publisher or publish_candidate
    publication = publish(
        website_root=website_root,
        source=output / "daily_publication_preview.json",
        session_date=session_date,
    )
    report.update(publication)
    report["publication_status"] = str(publication["status"])
    return report


__all__ = [
    "ENGINEERING_COMMIT",
    "PUBLIC_REL",
    "publish_candidate",
    "resolve_engine_root",
    "run_double_trend_stage",
]

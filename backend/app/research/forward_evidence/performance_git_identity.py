"""Read-only git identity for production PERF evidence.

Caller must declare git_head. This module independently proves repository HEAD
and relevant tracked-file cleanliness. It never fills caller git_head.
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable

from app.research.forward_evidence.paths import repo_root
from app.research.forward_evidence.performance_auth import ProductionPerformanceWriteBlockedError

_FULL_SHA = re.compile(r"^[0-9a-f]{40}$")

PRODUCTION_IDENTITY_FILES = (
    "backend/app/research/forward_evidence/performance_auth.py",
    "backend/app/research/forward_evidence/performance_git_identity.py",
    "backend/app/research/forward_evidence/performance_paths.py",
    "backend/app/research/forward_evidence/performance_events.py",
    "backend/app/research/forward_evidence/performance_vault.py",
    "backend/app/research/forward_evidence/performance_session.py",
    "backend/app/research/forward_evidence/performance_accept.py",
    "backend/app/research/forward_evidence/performance.py",
    "backend/app/research/forward_evidence/performance_observe.py",
)


@dataclass(frozen=True)
class GitIdentity:
    head: str
    dirty_relative_paths: tuple[str, ...] = ()


IdentityReader = Callable[[], GitIdentity]


@dataclass(frozen=True)
class FixedGitIdentity:
    """Injectable identity. Tests must not depend on the developer working tree."""

    head: str
    dirty_relative_paths: tuple[str, ...] = ()

    def __call__(self) -> GitIdentity:
        return GitIdentity(head=self.head, dirty_relative_paths=self.dirty_relative_paths)


def _run_readonly_git(repo: Path, args: tuple[str, ...]) -> str:
    if not args:
        raise ProductionPerformanceWriteBlockedError("git command missing")
    verb = args[0]
    if verb == "rev-parse":
        if args != ("rev-parse", "HEAD"):
            raise ProductionPerformanceWriteBlockedError("unsupported git rev-parse")
    elif verb == "status":
        if len(args) < 4 or args[1] != "--porcelain" or args[2] != "--":
            raise ProductionPerformanceWriteBlockedError("unsupported git status")
    else:
        raise ProductionPerformanceWriteBlockedError(f"unsupported git command: {verb}")
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if completed.returncode != 0:
        raise ProductionPerformanceWriteBlockedError("git identity read failed")
    return completed.stdout


def _parse_porcelain(output: str) -> tuple[str, ...]:
    dirty: list[str] = []
    for raw in output.splitlines():
        line = raw.rstrip("\n")
        if not line:
            continue
        path = line[3:] if len(line) >= 3 else line
        path = path.strip().strip('"')
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if path:
            dirty.append(path)
    return tuple(dirty)


def read_repository_git_identity(
    repo: Path | None = None,
    *,
    files: tuple[str, ...] | None = None,
) -> GitIdentity:
    root = Path(repo or repo_root())
    head = _run_readonly_git(root, ("rev-parse", "HEAD")).strip()
    if not _FULL_SHA.match(head):
        raise ProductionPerformanceWriteBlockedError("repository HEAD is not a full SHA")
    watched = files or PRODUCTION_IDENTITY_FILES
    status = _run_readonly_git(root, ("status", "--porcelain", "--", *watched))
    return GitIdentity(head=head, dirty_relative_paths=_parse_porcelain(status))


def require_explicit_caller_git_head(git_head: str | None) -> str:
    text = str(git_head) if git_head is not None else ""
    if text == "":
        raise ProductionPerformanceWriteBlockedError("git_head is required for authorized PERF writes")
    return text


def verify_caller_matches_repository_identity(
    caller_git_head: str | None,
    identity: GitIdentity,
) -> str:
    """Dual confirmation: caller declares X; repository proves X. Never copy identity into caller."""
    declared = require_explicit_caller_git_head(caller_git_head)
    if declared != identity.head:
        raise ProductionPerformanceWriteBlockedError("caller git_head does not match repository HEAD")
    if identity.dirty_relative_paths:
        raise ProductionPerformanceWriteBlockedError(
            "production implementation tracked files are dirty relative to HEAD"
        )
    return declared


def resolve_identity_reader(
    identity_reader: IdentityReader | None,
    *,
    repo: Path | None = None,
) -> IdentityReader:
    if identity_reader is not None:
        return identity_reader
    return lambda: read_repository_git_identity(repo)


def verify_production_code_identity(
    *,
    caller_git_head: str | None,
    identity_reader: IdentityReader | None = None,
    repo: Path | None = None,
) -> str:
    declared = require_explicit_caller_git_head(caller_git_head)
    identity = resolve_identity_reader(identity_reader, repo=repo)()
    return verify_caller_matches_repository_identity(declared, identity)


def assert_session_git_heads_consistent(
    *,
    verified_git_head: str,
    events: list[dict],
    commit: dict,
) -> None:
    expected = str(verified_git_head or "")
    if expected == "":
        raise ProductionPerformanceWriteBlockedError("verified git_head must not be empty")
    for event in events:
        got = str(event.get("git_head") or "")
        if got != expected:
            raise ProductionPerformanceWriteBlockedError("PERF event git_head does not match verified HEAD")
    commit_head = str(commit.get("git_head") or "")
    if commit_head != expected:
        raise ProductionPerformanceWriteBlockedError("PERF COMMIT git_head does not match verified HEAD")

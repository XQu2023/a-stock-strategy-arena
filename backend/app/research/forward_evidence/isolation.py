"""Fail-closed write isolation from research / autonomous / protected OOS trees."""
from __future__ import annotations

from pathlib import Path

from app.research.forward_evidence.constants import (
    AUTONOMOUS_ROOT_RELATIVE,
    PROTECTED_OOS_RELATIVE,
    RESEARCH_TUSHARE_RELATIVE,
)
from app.research.forward_evidence.paths import is_under, repo_root


class IsolationError(RuntimeError):
    """Forward Evidence writer pointed at a forbidden research tree."""


def banned_roots(*, repo: Path | None = None) -> tuple[Path, ...]:
    root = repo or repo_root()
    return (
        root / RESEARCH_TUSHARE_RELATIVE,
        root / AUTONOMOUS_ROOT_RELATIVE,
    )


def protected_oos_paths(*, repo: Path | None = None) -> tuple[Path, ...]:
    root = repo or repo_root()
    return tuple(root / rel for rel in PROTECTED_OOS_RELATIVE)


def assert_vault_root_legal(vault_root: Path, *, repo: Path | None = None) -> Path:
    resolved = Path(vault_root).resolve()
    for banned in banned_roots(repo=repo):
        banned_res = banned.resolve()
        if resolved == banned_res or is_under(resolved, banned_res):
            raise IsolationError(f"vault root inside forbidden tree: {resolved}")
    for oos in protected_oos_paths(repo=repo):
        if resolved == oos.resolve() or is_under(resolved, oos.resolve().parent) and resolved.name.startswith("s9_forward_oos"):
            raise IsolationError(f"vault root collides with protected OOS: {resolved}")
    return resolved


def assert_forward_evidence_source_root(source_root: Path, *, repo: Path | None = None) -> Path:
    """Production-configured providers may not read from research trees."""
    resolved = Path(source_root).resolve()
    for banned in banned_roots(repo=repo):
        banned_res = banned.resolve()
        if resolved == banned_res or is_under(resolved, banned_res):
            raise IsolationError(f"forward evidence source root inside forbidden tree: {resolved}")
    for oos in protected_oos_paths(repo=repo):
        if resolved == oos.resolve():
            raise IsolationError(f"forward evidence source root is a protected OOS artifact: {resolved}")
    return resolved


def assert_forward_evidence_write(
    path: Path,
    vault_root: Path,
    *,
    repo: Path | None = None,
) -> Path:
    vault = assert_vault_root_legal(vault_root, repo=repo)
    resolved = Path(path).resolve()
    if not is_under(resolved, vault) and resolved != vault:
        raise IsolationError(f"write outside forward evidence vault: {resolved}")
    for banned in banned_roots(repo=repo):
        banned_res = banned.resolve()
        if resolved == banned_res or is_under(resolved, banned_res):
            raise IsolationError(f"write into forbidden research tree: {resolved}")
    for oos in protected_oos_paths(repo=repo):
        if resolved == oos.resolve():
            raise IsolationError(f"write into protected OOS artifact: {resolved}")
    return resolved

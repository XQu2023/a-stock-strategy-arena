"""Autonomous write/read path firewall. Import does not create directories."""
from __future__ import annotations

from pathlib import Path

from app.research.autonomous.constants import (
    AUTONOMOUS_ROOT_RELATIVE,
    OOS_ARTIFACT_RELATIVE,
    TUSHARE_ROOT_RELATIVE,
)


class WriteFirewallError(RuntimeError):
    """Write escaped the Autonomous Research zone."""


class ForwardOOSFirewallError(RuntimeError):
    """Research attempted to use Frozen Forward OOS."""


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def default_autonomous_root() -> Path:
    return repo_root() / AUTONOMOUS_ROOT_RELATIVE


def tushare_root() -> Path:
    return repo_root() / TUSHARE_ROOT_RELATIVE


def tushare_audit_root() -> Path:
    return tushare_root() / "audit"


def resolve_repo_path(relative: str, *, root: Path | None = None) -> Path:
    return (root or repo_root()) / relative


def is_under(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def oos_artifact_paths(*, root: Path | None = None) -> tuple[Path, ...]:
    base = root or repo_root()
    return tuple(base / rel for rel in OOS_ARTIFACT_RELATIVE)


def assert_autonomous_write(path: Path, store_root: Path, *, repo: Path | None = None) -> Path:
    from app.research.autonomous.allowlist import assert_allowed_write

    raw = Path(path)
    if not raw.is_absolute():
        return assert_allowed_write(raw, store_root, repo=repo)
    resolved = raw.resolve()
    store = store_root.resolve()
    if not is_under(resolved, store):
        raise WriteFirewallError(f"write outside autonomous store: {resolved}")
    research = (repo or repo_root()) / "data" / "research"
    tushare = (research / "tushare").resolve()
    if tushare.exists() and is_under(resolved, tushare):
        raise WriteFirewallError(f"write into tushare research cache forbidden: {resolved}")
    for banned in oos_artifact_paths(root=repo or repo_root()):
        if resolved == banned.resolve():
            raise WriteFirewallError(f"write into Frozen Forward OOS artifact forbidden: {resolved}")
    return resolved


def is_oos_research_path(path: Path, *, repo: Path | None = None) -> bool:
    resolved = path.resolve()
    for banned in oos_artifact_paths(root=repo or repo_root()):
        if banned.exists() and resolved == banned.resolve():
            return True
        if resolved == banned.resolve():
            return True
    audit = tushare_audit_root() if repo is None else (repo / TUSHARE_ROOT_RELATIVE / "audit")
    return resolved.name.startswith("s9_forward_oos") and is_under(resolved, audit)

"""Explicit production write authorization for Performance Session V1.1.1.

Authorization is not git identity. Default remains unauthorized.
Does not read environment variables or auto-approve from current HEAD.
"""
from __future__ import annotations

from pathlib import Path

from app.research.forward_evidence.isolation import IsolationError
from app.research.forward_evidence.paths import is_under, production_vault_root, repo_root
from app.research.forward_evidence.performance_events import require_perf_session_id
from app.research.forward_evidence.performance_paths import (
    assert_perf_root_isolated,
    production_performance_root,
)

PERFORMANCE_PRODUCTION_AUTH_VERSION = "V1.1.1"
# Historical V1 freeze SHA. Not a runtime git_head and not a write-authorization key.
AUTHORIZED_PERFORMANCE_V1_GIT_HEAD = "68f296088876d408dddbe14b8dbe390ec3c47cc8"
PUBLIC_LEDGER_ROOT_RELATIVE = "data/duji_public"


class ProductionPerformanceWriteBlockedError(RuntimeError):
    """Production or forbidden PERF write was refused."""


def production_public_ledger_root(*, repo: Path | None = None) -> Path:
    return (repo or repo_root()) / PUBLIC_LEDGER_ROOT_RELATIVE


def require_explicit_production_authorization(*, production_authorized: object) -> None:
    if production_authorized is not True:
        raise ProductionPerformanceWriteBlockedError("write to production performance vault is not authorized")


def assert_perf_write_target(
    perf_root: Path,
    *,
    fe_root: Path | None = None,
    repo: Path | None = None,
) -> Path:
    """Reject FE vault, Public Ledger, and path-traversal into either."""
    try:
        resolved = assert_perf_root_isolated(Path(perf_root), fe_root=fe_root, repo=repo)
    except IsolationError as exc:
        raise ProductionPerformanceWriteBlockedError(str(exc)) from exc
    public = production_public_ledger_root(repo=repo).resolve()
    if resolved == public or is_under(resolved, public) or is_under(public, resolved):
        raise ProductionPerformanceWriteBlockedError("PERF writes must not target Public Ledger")
    fe = (fe_root or production_vault_root(repo=repo)).resolve()
    if resolved == fe or is_under(resolved, fe) or is_under(fe, resolved):
        raise ProductionPerformanceWriteBlockedError("PERF writes must not target the Forward Evidence vault")
    return resolved


def resolve_write_root(
    *,
    write: bool,
    production_authorized: object,
    perf_root: Path | None,
    session_id: str,
    observation_session: str,
    fe_root: Path,
    repo: Path | None = None,
) -> Path | None:
    """Return isolated write root, or None for dry-run. Does not fill git_head."""
    if not write:
        return None
    require_perf_session_id(session_id, observation_session)
    target = Path(perf_root) if perf_root is not None else production_performance_root(repo=repo)
    resolved = assert_perf_write_target(target, fe_root=fe_root, repo=repo)
    production = production_performance_root(repo=repo).resolve()
    if resolved == production:
        require_explicit_production_authorization(production_authorized=production_authorized)
    return resolved

"""Performance Evidence paths. Physically separate from the Forward Evidence vault."""
from __future__ import annotations

from pathlib import Path

from app.research.forward_evidence.isolation import IsolationError, assert_vault_root_legal
from app.research.forward_evidence.paths import is_under, production_vault_root, repo_root

PERF_VAULT_ROOT_RELATIVE = "data/performance_evidence"


def production_performance_root(*, repo: Path | None = None) -> Path:
    return (repo or repo_root()) / PERF_VAULT_ROOT_RELATIVE


def assert_perf_root_isolated(
    perf_root: Path,
    *,
    fe_root: Path | None = None,
    repo: Path | None = None,
) -> Path:
    """PERF root must not sit inside, equal, or contain the FE vault."""
    resolved = assert_vault_root_legal(Path(perf_root), repo=repo)
    fe = (fe_root or production_vault_root(repo=repo)).resolve()
    if resolved == fe or is_under(resolved, fe) or is_under(fe, resolved):
        raise IsolationError(f"performance vault must be physically separate from FE vault: {resolved} vs {fe}")
    return resolved

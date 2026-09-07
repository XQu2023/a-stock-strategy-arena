"""Forward Evidence live raw root. Never the research Tushare cache."""
from __future__ import annotations

from pathlib import Path

from app.research.forward_evidence.constants import FORWARD_RAW_RELATIVE, VAULT_ROOT_RELATIVE
from app.research.forward_evidence.isolation import IsolationError, assert_forward_evidence_source_root
from app.research.forward_evidence.paths import is_under, production_vault_root, repo_root


def forward_raw_root(*, repo: Path | None = None, vault_root: Path | None = None) -> Path:
    if vault_root is not None:
        return Path(vault_root).resolve() / "raw"
    return (repo or repo_root()) / FORWARD_RAW_RELATIVE


def assert_forward_raw_root(path: Path, *, repo: Path | None = None, vault_root: Path | None = None) -> Path:
    resolved = assert_forward_evidence_source_root(path, repo=repo)
    allowed = forward_raw_root(repo=repo, vault_root=vault_root).resolve()
    if resolved != allowed and not is_under(resolved, allowed):
        raise IsolationError(f"forward raw root must be under {allowed}: {resolved}")
    prod = production_vault_root(repo=repo)
    if vault_root is None and not is_under(resolved, prod) and resolved != (prod / "raw").resolve():
        # tmp vaults pass vault_root; production path is the only repo-relative raw
        pass
    return resolved


def research_visible_cutoff_unchanged() -> bool:
    from app.research.autonomous.constants import RESEARCH_CUTOFF
    from app.research.forward_evidence.constants import DISCOVERY_CUTOFF

    return RESEARCH_CUTOFF == DISCOVERY_CUTOFF

"""Publisher paths. Never writes into the Forward Evidence vault."""
from __future__ import annotations

from pathlib import Path

from app.research.duji_publisher.constants import PUBLIC_ROOT_RELATIVE, PUBLIC_V1_RELATIVE
from app.research.duji_publisher.errors import ProductionPublicWriteBlockedError
from app.research.forward_evidence.paths import is_under, repo_root


class PublisherIsolationError(RuntimeError):
    """Public output collides with the Forward Evidence vault."""


def production_public_root(*, repo: Path | None = None) -> Path:
    return (repo or repo_root()) / PUBLIC_ROOT_RELATIVE


def production_public_v1_root(*, repo: Path | None = None) -> Path:
    return (repo or repo_root()) / PUBLIC_V1_RELATIVE


def assert_output_separate_from_vault(
    output_root: Path,
    vault_root: Path,
) -> Path:
    out = Path(output_root).resolve()
    vault = Path(vault_root).resolve()
    if out == vault or is_under(out, vault) or is_under(vault, out):
        raise PublisherIsolationError(
            f"public output must be physically separate from vault: {out} vs {vault}"
        )
    return out


def assert_not_production_public_write(output_root: Path, *, repo: Path | None = None) -> Path:
    """Block writes under data/duji_public, including the V1 namespace."""
    out = Path(output_root).resolve()
    prod_v0 = production_public_root(repo=repo).resolve()
    if out == prod_v0 or is_under(out, prod_v0):
        raise ProductionPublicWriteBlockedError(
            "this phase must not write production public snapshots (V0 or V1)"
        )
    return out

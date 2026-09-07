"""Vault path helpers. Import does not create directories."""
from __future__ import annotations

from pathlib import Path

from app.research.forward_evidence.constants import VAULT_ROOT_RELATIVE


def repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def production_vault_root(*, repo: Path | None = None) -> Path:
    return (repo or repo_root()) / VAULT_ROOT_RELATIVE


def is_under(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True

"""Canonical write allowlist. Research runs may write only under the store root."""
from __future__ import annotations

from pathlib import Path

from app.research.autonomous.constants import TUSHARE_ROOT_RELATIVE
from app.research.autonomous.paths import (
    WriteFirewallError,
    is_under,
    oos_artifact_paths,
    repo_root,
)

FORBIDDEN_RELATIVE_ROOTS = (
    TUSHARE_ROOT_RELATIVE,
    f"{TUSHARE_ROOT_RELATIVE}/audit",
    "data/user_data",
    "backend/app/research/arena",
    "backend/app/research/tushare",
    "backend/app/research/pit.py",
    "backend/app/backtest",
)


def _has_traversal(raw: str) -> bool:
    normalized = raw.replace("\\", "/")
    if normalized.startswith("/") or (len(normalized) >= 2 and normalized[1] == ":"):
        return False
    parts = Path(normalized).parts
    return ".." in parts or normalized.startswith("../") or "/../" in f"/{normalized}/"


def assert_relative_research_path(requested: str | Path) -> str:
    raw = str(requested)
    if Path(raw).is_absolute():
        raise WriteFirewallError(f"absolute write path forbidden: {raw}")
    if _has_traversal(raw):
        raise WriteFirewallError(f"path traversal forbidden: {raw}")
    return raw.replace("\\", "/")


def assert_allowed_write(
    requested: str | Path,
    store_root: Path,
    *,
    repo: Path | None = None,
) -> Path:
    relative = assert_relative_research_path(requested)
    store = store_root.resolve()
    dest = (store / relative).resolve()
    if not is_under(dest, store):
        raise WriteFirewallError(f"write escaped autonomous allowlist: {dest}")
    root = repo or repo_root()
    for banned_rel in FORBIDDEN_RELATIVE_ROOTS:
        banned = (root / banned_rel).resolve()
        if dest == banned or is_under(dest, banned):
            raise WriteFirewallError(f"write into forbidden root {banned_rel}: {dest}")
    for banned in oos_artifact_paths(root=root):
        if dest == banned.resolve():
            raise WriteFirewallError(f"write into Frozen Forward OOS artifact forbidden: {dest}")
    return dest

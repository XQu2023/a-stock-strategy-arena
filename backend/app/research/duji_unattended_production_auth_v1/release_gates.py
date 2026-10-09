"""Release identity gates. Never weaken SHA / clean-root / project identity."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from app.research.duji_unattended_production_auth_v1.constants import (
    OFFICIAL_DEPLOY_REL,
    VERCEL_ORG_ID,
    VERCEL_PROJECT,
    VERCEL_PROJECT_ID,
)
from app.research.duji_unattended_production_auth_v1.errors import AuthBlocked


def git_head(root: Path) -> str:
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def git_dirty(root: Path) -> list[str]:
    text = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True)
    return [line for line in text.splitlines() if line.strip()]


def assert_clean_root(root: Path) -> dict[str, Any]:
    dirty = git_dirty(root)
    if dirty:
        raise AuthBlocked("CLEAN_ROOT_GATE", "release ROOT is dirty", dirty_count=len(dirty))
    return {"clean": True, "dirty_count": 0}


def assert_release_sha(root: Path, expected_release_sha: str) -> dict[str, Any]:
    expected = str(expected_release_sha or "").strip()
    if len(expected) != 40 or any(ch not in "0123456789abcdef" for ch in expected.lower()):
        raise AuthBlocked("RELEASE_SHA_GATE", "EXPECTED_RELEASE_SHA is missing or not a full SHA")
    head = git_head(root)
    if head != expected:
        raise AuthBlocked(
            "RELEASE_SHA_GATE",
            "ROOT HEAD does not match EXPECTED_RELEASE_SHA",
            root_head=head,
            expected_release_sha=expected,
        )
    return {"root_head": head, "expected_release_sha": expected, "match": True}


def assert_official_deploy_script(root: Path) -> Path:
    path = root / OFFICIAL_DEPLOY_REL
    if not path.is_file():
        raise AuthBlocked("OFFICIAL_DEPLOY_MISSING", f"missing {OFFICIAL_DEPLOY_REL}")
    return path


def assert_vercel_project_link(root: Path) -> dict[str, Any]:
    path = root / ".vercel" / "project.json"
    if not path.is_file():
        raise AuthBlocked("VERCEL_PROJECT_IDENTITY_INVALID", "missing .vercel/project.json")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuthBlocked("VERCEL_PROJECT_IDENTITY_INVALID", "project.json is not valid JSON") from exc
    got = {
        "projectId": payload.get("projectId"),
        "orgId": payload.get("orgId"),
        "projectName": payload.get("projectName"),
    }
    expected = {
        "projectId": VERCEL_PROJECT_ID,
        "orgId": VERCEL_ORG_ID,
        "projectName": VERCEL_PROJECT,
    }
    if got != expected:
        raise AuthBlocked("PROJECT_ACCESS_MISMATCH", "linked Vercel project identity mismatch")
    return expected


def inspect_deployment_sha(meta: dict[str, Any] | None) -> str | None:
    if not isinstance(meta, dict):
        return None
    sha = meta.get("gitCommitSha") or (meta.get("meta") or {}).get("gitCommitSha")
    return str(sha) if sha else None

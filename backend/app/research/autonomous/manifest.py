"""Protected artifact manifest. Hashes both tracked and untracked files."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from app.research.autonomous.paths import repo_root, resolve_repo_path

MANIFEST_FILENAME = "protected_manifest.json"
MANIFEST_PATH = Path(__file__).with_name(MANIFEST_FILENAME)


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or MANIFEST_PATH).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint_artifacts(
    manifest: dict[str, Any] | None = None,
    *,
    repo: Path | None = None,
) -> dict[str, dict[str, Any]]:
    spec = manifest or load_manifest()
    root = repo or repo_root()
    out: dict[str, dict[str, Any]] = {}
    for item in spec["artifacts"]:
        path = resolve_repo_path(item["path"], root=root)
        exists = path.is_file()
        current = sha256_file(path) if exists else None
        size = path.stat().st_size if exists else None
        out[item["id"]] = {
            "id": item["id"],
            "layer": item["layer"],
            "path": item["path"],
            "expected_sha256": item["sha256"],
            "current_sha256": current,
            "expected_bytes": item.get("bytes"),
            "current_bytes": size,
            "exists": exists,
            "gitignored": item.get("gitignored", False),
            "unchanged": exists and current == item["sha256"],
        }
    return out


def manifest_violations(fingerprints: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    for item in fingerprints.values():
        if not item["exists"]:
            violations.append({
                "id": item["id"],
                "path": item["path"],
                "kind": "MISSING",
                "expected_sha256": item["expected_sha256"],
            })
            continue
        if item["current_sha256"] != item["expected_sha256"]:
            violations.append({
                "id": item["id"],
                "path": item["path"],
                "kind": "HASH_CHANGED",
                "expected_sha256": item["expected_sha256"],
                "current_sha256": item["current_sha256"],
            })
    return violations


def layer_hashes(fingerprints: dict[str, dict[str, Any]], layer: str) -> dict[str, str]:
    return {
        item["id"]: item["current_sha256"] or ""
        for item in fingerprints.values()
        if item["layer"] == layer
    }

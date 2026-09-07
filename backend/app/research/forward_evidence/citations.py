"""Cite old Forward OOS by hash only. Never copy or rewrite those files."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.research.autonomous.manifest import load_manifest
from app.research.forward_evidence.atomic import atomic_write_bytes
from app.research.forward_evidence.constants import OLD_OOS_DATES
from app.research.forward_evidence.isolation import assert_forward_evidence_write

CITATION_ID = "FROZEN-FORWARD-OOS-V1"
MANIFEST_IDS = {
    "audit_sha256": "oos_audit",
    "ledger_sha256": "oos_ledger",
    "cache_update_sha256": "oos_cache_audit",
}


def old_oos_citation_from_manifest(manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    spec = manifest or load_manifest()
    by_id = {row["id"]: row for row in spec["artifacts"]}
    return {
        "citation_id": CITATION_ID,
        "kind": "HASH_ONLY_CITATION",
        "do_not_rewrite": True,
        "copy_payload": False,
        "audit_sha256": by_id[MANIFEST_IDS["audit_sha256"]]["sha256"],
        "ledger_sha256": by_id[MANIFEST_IDS["ledger_sha256"]]["sha256"],
        "cache_update_sha256": by_id[MANIFEST_IDS["cache_update_sha256"]]["sha256"],
        "dates": [day.isoformat() for day in OLD_OOS_DATES],
        "paths_cited_not_copied": [
            "data/research/tushare/audit/s9_forward_oos_v1.json",
            "data/research/tushare/audit/s9_forward_oos_v1_ledger.json",
            "data/research/tushare/audit/s9_forward_oos_cache_update.json",
        ],
    }


def write_citation(
    dest: Path,
    citation: dict[str, Any],
    *,
    vault_root: Path,
    repo: Path | None = None,
) -> Path:
    if citation.get("do_not_rewrite") is not True:
        raise ValueError("old OOS citation must set do_not_rewrite=true")
    resolved = assert_forward_evidence_write(dest, vault_root, repo=repo)
    text = json.dumps(citation, indent=2, ensure_ascii=False) + "\n"
    atomic_write_bytes(resolved, text.encode("utf-8"), overwrite=False)
    return resolved

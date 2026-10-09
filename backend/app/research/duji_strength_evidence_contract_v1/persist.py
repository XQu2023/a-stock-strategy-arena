"""Append-only Strength evidence writers. Never overwrite a prior session."""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

from app.research.duji_strength_evidence_contract_v1.identity import sha256_file
from app.research.duji_strength_evidence_contract_v1.constants import MODULE_ID
from app.research.duji_strength_evidence_contract_v1.display_attach import attach_component_fields
from app.research.duji_strength_evidence_contract_v1.errors import StrengthEvidenceError
from app.research.duji_strength_evidence_contract_v1.paths import (
    assert_not_historical_write,
    components_path,
    evidence_dir,
    manifest_path,
    replay_table_path,
)
from app.research.s9_signal_strength_absolute_scale_v1.display import strength_label


def _write_new(path: Path, text: str) -> None:
    if path.is_file():
        existing = path.read_text(encoding="utf-8")
        if existing == text:
            return
        raise StrengthEvidenceError("STRENGTH_MANIFEST_OVERWRITE_FORBIDDEN", str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def encode_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def encode_jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def write_session_evidence(
    *,
    repo: Path,
    session: date,
    manifest: dict[str, Any],
    components: list[dict[str, Any]],
    replay_table: list[dict[str, Any]],
) -> dict[str, str]:
    assert_not_historical_write(session)
    dest = evidence_dir(session, repo=repo)
    dest.mkdir(parents=True, exist_ok=True)
    table_text = encode_jsonl(replay_table)
    table_sha = hashlib.sha256(table_text.encode("utf-8")).hexdigest()
    body = dict(manifest)
    hist = dict(body.get("historical_research_cache_identity") or {})
    hist["replay_table_sha256"] = table_sha
    body["historical_research_cache_identity"] = hist
    labeled = []
    for row in components:
        item = dict(row)
        item["strength_label"] = strength_label(item.get("strength_score"))
        labeled.append(item)
    _write_new(manifest_path(session, repo=repo), encode_json(body))
    _write_new(
        components_path(session, repo=repo),
        encode_json({"schema": "duji_strength_components.v1", "module_id": MODULE_ID, "rows": labeled}),
    )
    _write_new(replay_table_path(session, repo=repo), table_text)
    return {
        "manifest_sha256": sha256_file(manifest_path(session, repo=repo)),
        "components_sha256": sha256_file(components_path(session, repo=repo)),
        "replay_table_sha256": table_sha,
    }


def load_session_evidence(session: date, *, repo: Path) -> dict[str, Any]:
    man = manifest_path(session, repo=repo)
    comp = components_path(session, repo=repo)
    table = replay_table_path(session, repo=repo)
    if not man.is_file():
        raise StrengthEvidenceError("STRENGTH_MANIFEST_MISSING", str(man))
    if not comp.is_file():
        raise StrengthEvidenceError("STRENGTH_COMPONENTS_MISSING", str(comp))
    if not table.is_file():
        raise StrengthEvidenceError("STRENGTH_REPLAY_TABLE_MISSING", str(table))
    components = json.loads(comp.read_text(encoding="utf-8"))
    rows = list(components.get("rows") or [])
    if not rows and components.get("schema") != "duji_strength_components.v1":
        raise StrengthEvidenceError("STRENGTH_COMPONENTS_MISSING", "component rows missing")
    replay_rows = []
    for line in table.read_text(encoding="utf-8").splitlines():
        if line.strip():
            replay_rows.append(json.loads(line))
    return {
        "manifest": json.loads(man.read_text(encoding="utf-8")),
        "components": rows,
        "replay_table": replay_rows,
    }


def attach_to_s9_rows(rows: list[dict[str, Any]], components: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return attach_component_fields(rows, components)

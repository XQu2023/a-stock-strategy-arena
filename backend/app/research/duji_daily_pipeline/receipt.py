"""Machine-readable local receipts. No secrets."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.research.forward_evidence.atomic import atomic_write_bytes
from app.research.forward_evidence.hashes import canonical_json

PIPELINE_VERSION = "DUJI-DAILY-PIPELINE-V1"
RECEIPT_SCHEMA = "duji_daily_pipeline_receipt.v1"
SECRET_KEYS = (
    "TUSHARE_TOKEN",
    "VERCEL_TOKEN",
    "DATABASE_PASSWORD",
    "DATABASE_URL",
    "SUPABASE",
    "PASSWORD",
    "SECRET",
    "TOKEN",
    "CREDENTIAL",
)


def audit_root(repo: Path) -> Path:
    return repo / "tmp" / "audit" / "duji_daily_pipeline"


def receipt_path(repo: Path, run_id: str) -> Path:
    return audit_root(repo) / "receipts" / f"{run_id}.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def strip_secrets(payload: Any) -> Any:
    if isinstance(payload, dict):
        out: dict[str, Any] = {}
        for key, value in payload.items():
            upper = str(key).upper()
            if any(token in upper for token in SECRET_KEYS):
                continue
            out[str(key)] = strip_secrets(value)
        return out
    if isinstance(payload, list):
        return [strip_secrets(item) for item in payload]
    return payload


def new_receipt(*, run_id: str, dry_run: bool) -> dict[str, Any]:
    return {
        "schema": RECEIPT_SCHEMA,
        "pipeline_version": PIPELINE_VERSION,
        "run_id": run_id,
        "run_started_at": utc_now(),
        "dry_run": bool(dry_run),
        "target_session": None,
        "research_git_head": None,
        "website_git_head": None,
        "stages": [],
        "fe": {},
        "double_trend": {},
        "perf": {},
        "publisher": {},
        "website": {},
        "test_result": None,
        "preview": {},
        "production_status": "NOT_RUN",
        "lock": {},
        "final_status": None,
    }


def append_stage(receipt: dict[str, Any], name: str, status: str, **extra: Any) -> None:
    row = {"name": name, "status": status, **extra}
    receipt.setdefault("stages", []).append(strip_secrets(row))


def write_receipt(repo: Path, receipt: dict[str, Any]) -> Path:
    run_id = str(receipt.get("run_id") or "unknown")
    dest = receipt_path(repo, run_id)
    dest.parent.mkdir(parents=True, exist_ok=True)
    body = strip_secrets(dict(receipt))
    body["written_at"] = utc_now()
    payload = (canonical_json(body) + "\n").encode("utf-8")
    atomic_write_bytes(dest, payload, overwrite=True)
    latest = audit_root(repo) / "latest_receipt.json"
    atomic_write_bytes(latest, payload, overwrite=True)
    return dest


def load_receipt(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("receipt is not an object")
    return payload

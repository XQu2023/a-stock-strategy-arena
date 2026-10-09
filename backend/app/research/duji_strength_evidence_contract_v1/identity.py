"""Capture immutable Strength input identities. No scoring."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

from app.research.duji_strength_evidence_contract_v1.constants import (
    CONTRACT_VERSION,
    ELIGIBLE_EVENTS_REL,
    EXPECTED_ELIGIBLE_EVENTS_SHA256,
    MODULE_ID,
)
from app.research.duji_strength_evidence_contract_v1.errors import StrengthEvidenceError
from app.research.s9_signal_strength_absolute_scale_v1.display import PROTOCOL_SHA256
from app.research.tushare.mapping import yyyymmdd


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).replace(microsecond=0).isoformat()


def default_cache_root() -> Path:
    from app.research.tushare.cache import default_cache_root as _root

    return _root()


def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def dirty_tree_digest(repo: Path) -> str:
    status = _git(repo, "status", "-uno", "--short")
    head = _git(repo, "rev-parse", "HEAD")
    payload = f"{head}\n{status}\n".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def require_reference_identity(*, repo: Path, events: Path | None = None) -> str:
    path = Path(events or (repo / ELIGIBLE_EVENTS_REL))
    if not path.is_file():
        raise StrengthEvidenceError("BLOCKED_STRENGTH_REFERENCE", "eligible_events_v1.jsonl missing")
    digest = sha256_file(path)
    if digest != EXPECTED_ELIGIBLE_EVENTS_SHA256:
        raise StrengthEvidenceError("BLOCKED_STRENGTH_REFERENCE", "eligible_events_v1.jsonl identity mismatch")
    return digest


def forward_raw_hashes(repo: Path, session: date, extra_days: list[date] | None = None) -> dict[str, str]:
    raw = repo / "data" / "forward_evidence" / "raw"
    out: dict[str, str] = {}
    for name in ("trade_cal.parquet", "stock_basic.parquet"):
        path = raw / name
        if path.is_file():
            out[name] = sha256_file(path)
    days = list(extra_days or []) + [session]
    for day in sorted(set(days)):
        ymd = yyyymmdd(day)
        for api in ("daily", "adj_factor", "daily_basic", "stock_st", "suspend_d"):
            path = raw / f"{api}_{ymd}.parquet"
            if path.is_file():
                out[f"{api}_{ymd}.parquet"] = sha256_file(path)
    return out


def capture_input_manifest(
    *,
    repo: Path,
    session: date,
    report: dict[str, Any] | None = None,
    extended: Any = None,
    extra_days: list[date] | None = None,
    replay_table_sha256: str | None = None,
) -> dict[str, Any]:
    report = report or {}
    ref_sha = require_reference_identity(repo=repo)
    cache_root = default_cache_root()
    parquet_n = 0
    if cache_root.is_dir():
        parquet_n = sum(1 for path in cache_root.rglob("*.parquet") if path.is_file())
    universe = getattr(extended, "universe_sha", None) if extended is not None else None
    source_hashes = dict(report.get("source_snapshot_hashes") or {})
    raw_hashes = forward_raw_hashes(repo, session, extra_days)
    return {
        "schema": "duji_strength_input_manifest.v1",
        "module_id": MODULE_ID,
        "contract_version": CONTRACT_VERSION,
        "generated_at": utc_now(),
        "signal_session": session.isoformat(),
        "reference_artifact_sha256": ref_sha,
        "expected_reference_sha256": EXPECTED_ELIGIBLE_EVENTS_SHA256,
        "protocol_sha256": PROTOCOL_SHA256,
        "research_head": report.get("git_head") or _git(repo, "rev-parse", "HEAD"),
        "dirty_tree_digest": dirty_tree_digest(repo),
        "historical_research_cache_identity": {
            "cache_root": str(cache_root),
            "parquet_count": parquet_n,
            "replay_table_sha256": replay_table_sha256,
        },
        "universe_sha": universe,
        "trade_cal_hash": source_hashes.get("trade_cal_hash"),
        "stock_basic_hash": source_hashes.get("stock_basic_hash"),
        "source_snapshot_hashes": source_hashes,
        "forward_raw_hashes": raw_hashes,
        "market_input_identities": {
            "source_snapshot_hashes": source_hashes,
            "forward_raw_hashes": raw_hashes,
        },
        "append_only": True,
    }

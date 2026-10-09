"""Append-only Strength evidence paths. Never overwrite a prior session."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from app.research.duji_strength_evidence_contract_v1.constants import (
    COMPONENTS_NAME,
    CONTRACT_START_AFTER,
    EVIDENCE_REL,
    INCIDENT_SESSION,
    MANIFEST_NAME,
    REPLAY_TABLE_NAME,
)
from app.research.duji_strength_evidence_contract_v1.errors import StrengthEvidenceError
from app.research.forward_evidence.paths import repo_root


def contract_required(session: date) -> bool:
    return session > CONTRACT_START_AFTER


def historical_frozen(session: date) -> bool:
    return session <= INCIDENT_SESSION


def evidence_dir(session: date, *, repo: Path | None = None) -> Path:
    root = Path(repo or repo_root())
    return root / EVIDENCE_REL / session.isoformat()


def manifest_path(session: date, *, repo: Path | None = None) -> Path:
    return evidence_dir(session, repo=repo) / MANIFEST_NAME


def components_path(session: date, *, repo: Path | None = None) -> Path:
    return evidence_dir(session, repo=repo) / COMPONENTS_NAME


def replay_table_path(session: date, *, repo: Path | None = None) -> Path:
    return evidence_dir(session, repo=repo) / REPLAY_TABLE_NAME


def assert_not_historical_write(session: date) -> None:
    if historical_frozen(session):
        raise StrengthEvidenceError(
            "HISTORICAL_STRENGTH_WRITE_FORBIDDEN",
            f"refused Strength evidence write for frozen session {session.isoformat()}",
        )

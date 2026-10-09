"""Prospective Strength evidence contract. No historical retrofit. No math change."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from app.research.duji_strength_evidence_contract_v1.constants import (
    ELIGIBLE_EVENTS_REL,
    INCIDENT_ID,
    INCIDENT_REASON,
    INCIDENT_REL,
    INCIDENT_SESSION,
    INCIDENT_STATUS,
    MODULE_ID,
    STATUS_BLOCKED,
    STATUS_PASS,
)
from app.research.duji_strength_evidence_contract_v1.errors import StrengthEvidenceError
from app.research.duji_strength_evidence_contract_v1.identity import (
    capture_input_manifest,
    require_reference_identity,
)
from app.research.duji_strength_evidence_contract_v1.paths import (
    components_path,
    contract_required,
    historical_frozen,
    manifest_path,
)
from app.research.duji_strength_evidence_contract_v1.persist import (
    attach_to_s9_rows,
    load_session_evidence,
    write_session_evidence,
)
from app.research.duji_strength_evidence_contract_v1.replay import replay_from_table, verify_replay
from app.research.s9_signal_strength_absolute_scale_v1.daily_strength import (
    StrengthReferenceMissing,
    annotate_daily_s9_rows,
    compute_score_bundle,
)
from app.research.s9_signal_strength_absolute_scale_v1.display import annotate_s9_rows, strength_label


def load_incident(*, repo: Path | None = None) -> dict[str, Any]:
    root = Path(repo) if repo is not None else Path(__file__).resolve().parents[4]
    path = root / INCIDENT_REL
    return json.loads(path.read_text(encoding="utf-8"))


def incident_frozen() -> dict[str, Any]:
    return {
        "incident_id": INCIDENT_ID,
        "session": INCIDENT_SESSION.isoformat(),
        "status": INCIDENT_STATUS,
        "backfill_allowed": False,
        "reason": INCIDENT_REASON,
    }


def apply_strength_contract(
    rows: list[dict[str, Any]],
    *,
    session_date: date,
    computer: Any,
    reports_dir: Path,
    repo: Path,
    report: dict[str, Any] | None = None,
    extra_days: list[date] | None = None,
) -> dict[str, Any]:
    if historical_frozen(session_date):
        annotated = annotate_daily_s9_rows(
            rows,
            session_date=session_date,
            computer=computer,
            reports_dir=reports_dir,
            require_reference=False,
        )
        return {
            "final_status": STATUS_PASS,
            "contract_required": False,
            "historical_frozen": True,
            "rows": annotated,
            "wrote_evidence": False,
        }
    require_reference_identity(repo=repo)
    extended = getattr(computer, "extended", None)
    if extended is None:
        raise StrengthEvidenceError(STATUS_BLOCKED, "extended market unavailable")
    try:
        bundle = compute_score_bundle(
            rows,
            session_date=session_date,
            extended=extended,
            reports_dir=reports_dir,
            historical_events_path=repo / ELIGIBLE_EVENTS_REL,
            require_reference=True,
        )
    except StrengthReferenceMissing as exc:
        raise StrengthEvidenceError("BLOCKED_STRENGTH_REFERENCE", str(exc)) from exc
    annotated = annotate_s9_rows(rows, bundle["scores"])
    annotated = attach_to_s9_rows(annotated, bundle["components"])
    replayed = replay_from_table(bundle["replay_table"], session=session_date)
    labeled = []
    for item in bundle["components"]:
        row = dict(item)
        row["strength_label"] = strength_label(item.get("strength_score"))
        labeled.append(row)
    verify_replay(labeled, replayed)
    manifest = capture_input_manifest(
        repo=repo,
        session=session_date,
        report=report,
        extended=extended,
        extra_days=extra_days,
    )
    hashes = write_session_evidence(
        repo=repo,
        session=session_date,
        manifest=manifest,
        components=labeled,
        replay_table=bundle["replay_table"],
    )
    stored = load_session_evidence(session_date, repo=repo)
    verify_replay(stored["components"], replay_from_table(stored["replay_table"], session=session_date))
    from app.research.duji_daily_pipeline.receipt import strip_secrets

    return strip_secrets(
        {
            "schema": "duji_strength_evidence_contract.v1",
            "module_id": MODULE_ID,
            "final_status": STATUS_PASS,
            "contract_required": True,
            "historical_frozen": False,
            "rows": annotated,
            "wrote_evidence": True,
            "replay_match": "100%",
            "artifact_sha256": hashes,
            "manifest": stored["manifest"],
        }
    )


def assert_session_contract(repo: Path, session: date) -> dict[str, Any]:
    if not contract_required(session):
        return {"final_status": STATUS_PASS, "contract_required": False}
    if not manifest_path(session, repo=repo).is_file():
        raise StrengthEvidenceError("STRENGTH_MANIFEST_MISSING")
    if not components_path(session, repo=repo).is_file():
        raise StrengthEvidenceError("STRENGTH_COMPONENTS_MISSING")
    stored = load_session_evidence(session, repo=repo)
    replayed = replay_from_table(stored["replay_table"], session=session)
    verify_replay(stored["components"], replayed)
    if stored["manifest"].get("reference_artifact_sha256") != stored["manifest"].get("expected_reference_sha256"):
        raise StrengthEvidenceError("BLOCKED_STRENGTH_REFERENCE")
    return {"final_status": STATUS_PASS, "contract_required": True, "replay_match": "100%"}

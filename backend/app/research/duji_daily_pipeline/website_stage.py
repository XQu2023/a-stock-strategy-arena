"""Website identity, ingest, local verify, data commit, Preview. Production is never called."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.duji_daily_pipeline.semantic_gate import (
    classify_same_date_diff,
    coverage,
    independent_repeats,
    validate_candidate,
)
from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.hashes import sha256_file
from app.research.forward_evidence.paths import production_vault_root

WEBSITE_ENV = "DUJI_WEBSITE_REPO"
WEBSITE_LINEAGE = "47680e46d6a21c92d65f6fff048f9809c715ca2a"
VERCEL_PROJECT_ID = "prj_LekiBAx7hg9d49ziIjtBIKzYa9dN"
VERCEL_ORG_ID = "team_VwdAyBY17U05JWM9j2MwSPj5"
VERCEL_PROJECT_NAME = "duji"
VERCEL_PROJECT_REL = ".vercel/project.json"
REQUIRED_MARKERS = (
    "pipeline/production_anti_rollback.py",
    "pipeline/ingest_accepted_publish.py",
    "pipeline/smoke.py",
    "scripts/duji_production_deploy.sh",
    "tests/test_today_history_semantics_v1.py",
)
LEDGER = Path("data/duji_public/v1")
DOUBLE_TREND_LATEST = "data/duji_double_trend/v1/latest.json"
DATA_ALLOWLIST_PREFIXES = (
    "data/duji_public/v1/",
    "data/duji_double_trend/v1/",
)
RELEVANT_TESTS = (
    "tests/test_today_history_semantics_v1.py",
    "tests/test_observation_path_v44.py",
    "tests/test_production_anti_rollback_v1.py",
    "tests/test_public_ledger_home_v1.py",
    "tests/test_pwa_v1.py",
    "tests/test_auto_update_v1.py",
    "tests/test_unified_production_baseline_v1.py",
)

IngestFn = Callable[..., dict[str, Any]]
TestFn = Callable[[Path], dict[str, Any]]
DeployFn = Callable[[Path], dict[str, Any]]
SmokeFn = Callable[..., dict[str, Any]]
CommitFn = Callable[..., str | None]


def resolve_website_root(explicit: Path | None = None) -> Path:
    raw = str(explicit or os.environ.get(WEBSITE_ENV) or "").strip()
    if not raw:
        raise PipelineStop("WEBSITE_REPO_UNSET", f"{WEBSITE_ENV} is required")
    root = Path(raw).expanduser().resolve()
    if not root.is_dir():
        raise PipelineStop("WEBSITE_REPO_INVALID", f"website repo is not a directory: {root}")
    return root


def git_head(root: Path) -> str:
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def assert_website_identity(root: Path) -> dict[str, Any]:
    missing = [rel for rel in REQUIRED_MARKERS if not (root / rel).is_file()]
    if missing:
        raise PipelineStop("WEBSITE_LINEAGE_INVALID", f"missing website markers: {missing}")
    check = subprocess.run(
        ["git", "-C", str(root), "merge-base", "--is-ancestor", WEBSITE_LINEAGE, "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if check.returncode != 0:
        raise PipelineStop(
            "WEBSITE_LINEAGE_INVALID",
            "website HEAD is not a descendant of the Today/History + anti-rollback commit",
        )
    deploy = (root / "scripts/duji_production_deploy.sh").read_text(encoding="utf-8")
    if "npx vercel --prod" not in deploy or "production_anti_rollback" not in deploy:
        raise PipelineStop("WEBSITE_LINEAGE_INVALID", "official Production script missing anti-rollback")
    ledger = (root / "ledger.js").read_text(encoding="utf-8") if (root / "ledger.js").is_file() else ""
    if "function todaySignals" not in ledger or "function historySignals" not in ledger:
        raise PipelineStop("WEBSITE_LINEAGE_INVALID", "Today/History semantic functions missing")
    return {"website_git_head": git_head(root), "lineage": WEBSITE_LINEAGE}


def _porcelain(root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise PipelineStop("WEBSITE_GIT_STATUS", "git status failed in website repo")
    return [line for line in proc.stdout.splitlines() if line.strip()]


def assert_no_unrelated_dirty(root: Path, *, session_date: str) -> list[str]:
    allowed = {
        f"{LEDGER}/latest.json",
        f"{LEDGER}/run_status.json",
        f"{LEDGER}/snapshots/{session_date}.json",
        DOUBLE_TREND_LATEST,
    }
    blocked: list[str] = []
    for raw in _porcelain(root):
        rel = raw[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1]
        rel = rel.replace("\\", "/").strip('"')
        if rel.startswith("tmp/") or "__pycache__/" in rel:
            continue
        if rel in allowed:
            continue
        blocked.append(rel)
    if blocked:
        raise PipelineStop("WEBSITE_DIRTY", "unrelated dirty website files", paths=blocked)
    return blocked


def _import_website(root: Path, name: str):
    website = str(root)
    if website not in sys.path:
        sys.path.insert(0, website)
    return __import__(name, fromlist=["*"])


def website_latest_session(root: Path) -> str | None:
    path = root / LEDGER / "latest.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return str(payload.get("as_of_session") or "") or None


def existing_snapshot(root: Path, session_date: str) -> dict[str, Any] | None:
    path = root / LEDGER / "snapshots" / f"{session_date}.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else None


def run_status_semantic_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Daily-run no-op compare only. generated_at stays in file hashes and other gates."""
    return {key: value for key, value in payload.items() if key != "generated_at"}


def write_run_status_unless_semantic_noop(path: Path, candidate: dict[str, Any]) -> bool:
    """Write run_status.json only when a field other than generated_at changed."""
    if not isinstance(candidate, dict):
        raise PipelineStop("LOCAL_VERIFICATION_FAILED", "candidate run_status is not an object")
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            existing = None
        if isinstance(existing, dict) and run_status_semantic_payload(existing) == run_status_semantic_payload(
            candidate
        ):
            return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(candidate, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return True


def ingest_candidate(
    *,
    artifact_root: Path,
    website_root: Path,
    session_date: str,
    research_root: Path,
    calendar: TradingCalendar | None,
    latest_perf_session: str,
    dry_run: bool,
    ingest_new: IngestFn | None = None,
) -> dict[str, Any]:
    snap_path = artifact_root / "snapshots" / f"{session_date}.json"
    candidate = json.loads(snap_path.read_text(encoding="utf-8"))
    live_session = website_latest_session(website_root)
    if live_session and session_date < live_session:
        raise PipelineStop(
            "OLDER_CANDIDATE_BLOCKED",
            f"candidate {session_date} is older than website latest {live_session}",
        )
    validate_candidate(
        candidate,
        as_of_session=session_date,
        calendar=calendar,
        latest_perf_session=latest_perf_session,
        fe_completeness_pass=True,
    )
    existing = existing_snapshot(website_root, session_date)
    vault = production_vault_root(repo=research_root)
    if existing is None:
        if dry_run:
            return {"status": "WOULD_INGEST_NEW", "classification": "NEW_DATE"}
        ingest = ingest_new or _official_ingest
        result = ingest(
            artifact_root=artifact_root,
            website_root=website_root,
            session_date=session_date,
            vault_root=vault,
            write=True,
        )
        return {"status": "WEBSITE_INGESTED", "classification": "NEW_DATE", "ingest": result}
    incoming = snap_path.read_bytes()
    current = (website_root / LEDGER / "snapshots" / f"{session_date}.json").read_bytes()
    if incoming == current:
        if dry_run:
            return {"status": "IDENTICAL", "classification": "IDENTICAL"}
        ingest = ingest_new or _official_ingest
        result = ingest(
            artifact_root=artifact_root,
            website_root=website_root,
            session_date=session_date,
            vault_root=vault,
            write=True,
        )
        return {"status": "WEBSITE_INGESTED", "classification": "IDENTICAL", "ingest": result}
    classification = classify_same_date_diff(existing, candidate)
    if classification != "PERF_ENRICHMENT_ONLY":
        raise PipelineStop("SAME_DATE_SNAPSHOT_SEMANTIC_CONFLICT", classification)
    if dry_run:
        return {"status": "WOULD_ENRICH", "classification": classification}
    if ingest_new is not None:
        result = ingest_new(
            artifact_root=artifact_root,
            website_root=website_root,
            session_date=session_date,
            vault_root=vault,
            write=True,
            same_date_enrichment=True,
        )
    else:
        result = _same_date_enrichment(
            artifact_root=artifact_root,
            website_root=website_root,
            session_date=session_date,
            vault_root=vault,
        )
    return {"status": "WEBSITE_INGESTED", "classification": classification, "ingest": result}


def _official_ingest(**kwargs: Any) -> dict[str, Any]:
    website_root = Path(kwargs["website_root"])
    module = _import_website(website_root, "pipeline.ingest_accepted_publish")
    return module.ingest_accepted_publish(**kwargs)


def _same_date_enrichment(
    *,
    artifact_root: Path,
    website_root: Path,
    session_date: str,
    vault_root: Path,
) -> dict[str, Any]:
    """Explicit approved same-date path. Official assert_immutable still refuses silent overwrite."""
    acceptance = _import_website(website_root, "pipeline.acceptance")
    ingest_mod = _import_website(website_root, "pipeline.ingest_accepted_publish")
    daily = _import_website(website_root, "pipeline.daily_state")
    errors = _import_website(website_root, "pipeline.errors")
    checked = acceptance.validate_ready_to_ingest(
        artifact_root=artifact_root,
        session_date=session_date,
        vault_root=vault_root,
        latest_completed=session_date,
    )
    incoming = checked["snapshot_bytes"]
    try:
        ingest_mod.assert_immutable(website_root, session_date, incoming)
        raise PipelineStop("SAME_DATE_ENRICHMENT_UNEXPECTED", "immutability passed for different bytes")
    except Exception as exc:
        code = getattr(exc, "code", "")
        if code != getattr(errors, "SNAPSHOT_IMMUTABILITY_VIOLATION", "SNAPSHOT_IMMUTABILITY_VIOLATION"):
            if isinstance(exc, PipelineStop):
                raise
            raise PipelineStop("SNAPSHOT_IMMUTABILITY_VIOLATION", str(exc)) from exc
    dest = ingest_mod.existing_snapshot_path(website_root, session_date)
    ledger = ingest_mod.website_ledger(website_root)
    daily.atomic_write_text(dest, incoming.decode("utf-8"))
    daily.atomic_write_text(ledger / "latest.json", daily.canonical_json(checked["latest"]))
    daily.export_run_status(
        app_root=website_root,
        vault_root=vault_root,
        now=daily.session_finalize_now(session_date),
    )
    return {
        "ok": True,
        "path": "SAME_DATE_PERF_ENRICHMENT",
        "snapshot_sha256": checked["snapshot_sha256"],
    }


def verify_local_ledger(
    website_root: Path,
    *,
    session_date: str,
    calendar: TradingCalendar | None,
    latest_perf_session: str,
) -> dict[str, Any]:
    snap_path = website_root / LEDGER / "snapshots" / f"{session_date}.json"
    latest_path = website_root / LEDGER / "latest.json"
    run_path = website_root / LEDGER / "run_status.json"
    if not snap_path.is_file() or not latest_path.is_file() or not run_path.is_file():
        raise PipelineStop("LOCAL_VERIFICATION_FAILED", "website ledger file missing")
    snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    run_status = json.loads(run_path.read_text(encoding="utf-8"))
    if str(latest.get("as_of_session") or "") != session_date:
        raise PipelineStop("LOCAL_VERIFICATION_FAILED", "latest as_of_session mismatch")
    if str(run_status.get("as_of_session") or "") != session_date:
        raise PipelineStop("LOCAL_VERIFICATION_FAILED", "run_status as_of_session mismatch")
    metrics = validate_candidate(
        snapshot,
        as_of_session=session_date,
        calendar=calendar,
        latest_perf_session=latest_perf_session,
        fe_completeness_pass=True,
    )
    metrics["coverage"] = coverage(snapshot)
    metrics["repeats"] = independent_repeats(snapshot)
    metrics["snapshot_hash"] = sha256_file(snap_path)
    metrics["latest_hash"] = sha256_file(latest_path)
    metrics["run_status_hash"] = sha256_file(run_path)
    return metrics


def run_relevant_tests(website_root: Path, runner: TestFn | None = None) -> dict[str, Any]:
    if runner is not None:
        return runner(website_root)
    py = os.environ.get("DUJI_WEBSITE_PYTHON") or os.environ.get("DUJI_AUTO_PUBLISH_PYTHON") or sys.executable
    cmd = [py, "-m", "pytest", "-q", *RELEVANT_TESTS]
    proc = subprocess.run(cmd, cwd=str(website_root), capture_output=True, text=True, check=False, env=os.environ.copy())
    if proc.returncode != 0:
        raise PipelineStop("LOCAL_VERIFICATION_FAILED", (proc.stdout or proc.stderr or "pytest failed")[-2000:])
    return {"ok": True, "passed": True, "stdout": (proc.stdout or "")[-500:]}


def commit_website_data(
    website_root: Path,
    *,
    session_date: str,
    dry_run: bool,
    committer: CommitFn | None = None,
) -> str | None:
    if committer is not None:
        return committer(website_root, session_date=session_date, dry_run=dry_run)
    if dry_run:
        return None
    proc = subprocess.run(
        ["git", "-C", str(website_root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    changed = []
    for raw in proc.stdout.splitlines():
        rel = raw[3:].strip().replace("\\", "/")
        if any(rel.startswith(prefix) for prefix in DATA_ALLOWLIST_PREFIXES):
            changed.append(rel)
        elif raw.strip():
            raise PipelineStop("NON_DATA_DIFF", f"non-data website change {rel}")
    if not changed:
        return None
    subprocess.run(["git", "-C", str(website_root), "add", "--", *changed], check=True)
    message = f"DUJI data update through {session_date}"
    subprocess.run(["git", "-C", str(website_root), "commit", "-m", message], check=True)
    return git_head(website_root)


def assert_vercel_project_identity(root: Path) -> dict[str, Any]:
    path = Path(root) / VERCEL_PROJECT_REL
    if not path.is_file():
        raise PipelineStop(
            "VERCEL_PROJECT_IDENTITY_INVALID",
            f"missing {VERCEL_PROJECT_REL}; bind once with vercel link, do not auto-link",
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PipelineStop(
            "VERCEL_PROJECT_IDENTITY_INVALID",
            f"{VERCEL_PROJECT_REL} is not valid JSON",
        ) from exc
    if not isinstance(payload, dict):
        raise PipelineStop("VERCEL_PROJECT_IDENTITY_INVALID", f"{VERCEL_PROJECT_REL} is not a JSON object")
    got = {
        "projectId": payload.get("projectId"),
        "orgId": payload.get("orgId"),
        "projectName": payload.get("projectName"),
    }
    expected = {
        "projectId": VERCEL_PROJECT_ID,
        "orgId": VERCEL_ORG_ID,
        "projectName": VERCEL_PROJECT_NAME,
    }
    if got != expected:
        raise PipelineStop(
            "VERCEL_PROJECT_IDENTITY_INVALID",
            f"Vercel project identity mismatch: {got}",
            expected=expected,
            actual=got,
        )
    return {"projectId": VERCEL_PROJECT_ID, "orgId": VERCEL_ORG_ID, "projectName": VERCEL_PROJECT_NAME}


def deploy_preview(website_root: Path, deployer: DeployFn | None = None) -> dict[str, Any]:
    assert_vercel_project_identity(website_root)
    try:
        if deployer is not None:
            result = deployer(website_root)
        else:
            module = _import_website(website_root, "pipeline.auto_publish_v1")
            result = module.vercel_deploy(website_root, False)
            if result.get("production") is True:
                raise PipelineStop("PRODUCTION_DEPLOY_FORBIDDEN", "Preview deployer requested production")
    except PipelineStop:
        raise
    except Exception as exc:
        raise PipelineStop("PREVIEW_FAILED", str(exc)) from exc
    if not result.get("url"):
        raise PipelineStop("PREVIEW_FAILED", "Preview URL missing")
    return {"status": "PREVIEW_DEPLOYED", "id": result.get("id"), "url": result.get("url")}


def smoke_preview(
    website_root: Path,
    *,
    session_date: str,
    url: str,
    smoker: SmokeFn | None = None,
) -> dict[str, Any]:
    latest = json.loads((website_root / LEDGER / "latest.json").read_text(encoding="utf-8"))
    snap_bytes = (website_root / LEDGER / "snapshots" / f"{session_date}.json").read_bytes()
    if smoker is not None:
        checks = smoker(url, session_date=session_date, snapshot_bytes=snap_bytes, latest_payload=latest)
    else:
        module = _import_website(website_root, "pipeline.smoke")
        checks = module.smoke(
            url,
            session_date=session_date,
            snapshot_bytes=snap_bytes,
            latest_payload=latest,
            stage="preview",
            website_root=website_root,
        )
    if not checks:
        raise PipelineStop("PREVIEW_FAILED", "Preview smoke returned empty")
    return {"status": "PREVIEW_VERIFIED", "checks": checks}


def read_only_anti_rollback(website_root: Path) -> dict[str, Any]:
    module = _import_website(website_root, "pipeline.production_anti_rollback")
    return module.check_production_anti_rollback(website_root)

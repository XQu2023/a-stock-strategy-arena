"""DUJI Daily Pipeline V1 orchestrator.

Composes official calendar, Daily FE, run_performance_session, clean Publisher V1,
website ingest, local tests, Preview, then stops for human Production approval.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable

from app.research.duji_daily_pipeline.calendar_resolve import (
    CalendarExtender,
    missing_sessions,
    resolve_target_session,
    trading_sessions_through,
)
from app.research.duji_daily_pipeline.double_trend_stage import (
    run_double_trend_stage,
)
from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.duji_daily_pipeline.fe_stage import FeRunner, run_fe_stage
from app.research.duji_daily_pipeline.lock import acquire_lock, release_lock
from app.research.duji_daily_pipeline.perf_stage import PerfRunner, perf_commit_path, run_perf_stage
from app.research.duji_daily_pipeline.publisher_stage import (
    PublisherRunner,
    isolated_output_root,
    run_publisher_stage,
)
from app.research.duji_daily_pipeline.receipt import (
    PIPELINE_VERSION,
    append_stage,
    new_receipt,
    write_receipt,
)
from app.research.duji_daily_pipeline.semantic_gate import (
    classify_same_date_diff,
    coverage,
    validate_candidate,
)
from app.research.duji_daily_pipeline.website_stage import (
    CommitFn,
    DeployFn,
    IngestFn,
    SmokeFn,
    TestFn,
    assert_no_unrelated_dirty,
    assert_website_identity,
    commit_website_data,
    deploy_preview,
    existing_snapshot,
    ingest_candidate,
    read_only_anti_rollback,
    resolve_website_root,
    run_relevant_tests,
    smoke_preview,
    verify_local_ledger,
    website_latest_session,
)
from app.research.forward_evidence.hashes import canonical_json
from app.research.forward_evidence.manual_live_session import (
    existing_committed_session as _fe_exists,
)
from app.research.forward_evidence.paths import repo_root

PRODUCTION_DEPLOY_FORBIDDEN = True


@dataclass
class PipelineHooks:
    fe_runner: FeRunner | None = None
    perf_runner: PerfRunner | None = None
    publisher_runner: PublisherRunner | None = None
    ingest: IngestFn | None = None
    tests: TestFn | None = None
    preview_deploy: DeployFn | None = None
    preview_smoke: SmokeFn | None = None
    website_commit: CommitFn | None = None
    anti_rollback: Callable[[Path], dict[str, Any]] | None = None
    production_deploy: Callable[[Path], Any] | None = None
    token_available: bool | None = None
    calendar_extender: CalendarExtender | None = None
    double_trend_runner: Callable[..., dict[str, Any]] | None = None


def research_head(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def _session_ready(repo: Path, day: date) -> bool:
    if not _fe_exists(repo, day):
        return False
    if not perf_commit_path(repo, day).is_file():
        return False
    return True


def _needed_sessions(repo: Path, calendar, target: date, website_root: Path | None) -> list[date]:
    official = trading_sessions_through(calendar, target)
    floor: date | None = None
    if website_root is not None:
        latest = website_latest_session(website_root)
        if latest:
            floor = date.fromisoformat(latest)
    if floor is None:
        ready_through = None
        for day in official:
            if _session_ready(repo, day):
                ready_through = day
            else:
                break
        return missing_sessions(calendar, target=target, ready_through=ready_through)
    needed: list[date] = []
    for day in official:
        if day < floor:
            continue
        if day == floor and _session_ready(repo, day):
            continue
        needed.append(day)
    return needed


def _snapshot_hash(snapshot: dict[str, Any]) -> str:
    return hashlib.sha256((canonical_json(snapshot) + "\n").encode("utf-8")).hexdigest()


def run_pipeline_v1(
    *,
    repo: Path | None = None,
    website_root: Path | None = None,
    session: str | None = None,
    dry_run: bool = False,
    now: Any = None,
    hooks: PipelineHooks | None = None,
    python_bin: Path | None = None,
) -> dict[str, Any]:
    root = repo or repo_root()
    hooks = hooks or PipelineHooks()
    if hooks.production_deploy is not None:
        raise PipelineStop("PRODUCTION_DEPLOY_FORBIDDEN", "V1 must not receive a Production deployer")
    run_id = utc_run_id()
    receipt = new_receipt(run_id=run_id, dry_run=dry_run)
    receipt["research_git_head"] = research_head(root)
    locked = False
    try:
        receipt["lock"] = acquire_lock(root, run_id=run_id)
        locked = True
        resolved = resolve_target_session(
            root,
            explicit=session,
            now=now,
            extender=hooks.calendar_extender,
        )
        target = date.fromisoformat(resolved["target_session"])
        calendar = resolved["calendar"]
        receipt["target_session"] = resolved["target_session"]
        append_stage(receipt, "CALENDAR_RESOLVED", "PASS", **{k: v for k, v in resolved.items() if k != "calendar"})

        site = None
        try:
            site = resolve_website_root(website_root)
            identity = assert_website_identity(site)
            receipt["website_git_head"] = identity["website_git_head"]
            assert_no_unrelated_dirty(site, session_date=resolved["target_session"])
        except PipelineStop as exc:
            if dry_run and exc.reason in {"WEBSITE_REPO_UNSET", "WEBSITE_REPO_INVALID"}:
                site = None
            else:
                raise

        needed = _needed_sessions(root, calendar, target, site)
        fe_sessions = needed or [target]
        perf_sessions = needed or [target]

        fe = run_fe_stage(
            root,
            fe_sessions,
            dry_run=dry_run,
            runner=hooks.fe_runner,
            token_available=hooks.token_available,
        )
        receipt["fe"] = {"status": fe["status"], "hash": fe.get("hash"), "latest": fe.get("latest"), "sessions": fe.get("sessions")}
        append_stage(receipt, "FE_READY", "PASS", latest=fe.get("latest"), hash=fe.get("hash"))

        try:
            double_trend = (
                hooks.double_trend_runner or run_double_trend_stage
            )(
                repo=root,
                website_root=site,
                session_date=resolved["target_session"],
                dry_run=dry_run,
            )
            receipt["double_trend"] = double_trend
            append_stage(
                receipt,
                "A20_A40_READY",
                "PASS",
                publication_status=double_trend.get("publication_status"),
                artifact_hash=double_trend.get("artifact_hash"),
            )
        except Exception as exc:
            receipt["double_trend"] = {
                "execution_status": "FAIL",
                "publication_status": "NOT_PUBLISHED",
                "error_code": getattr(exc, "reason", type(exc).__name__),
                "error": str(exc),
                "resolved_session": resolved["target_session"],
            }
            append_stage(
                receipt,
                "A20_A40_READY",
                "FAIL",
                error_code=receipt["double_trend"]["error_code"],
            )

        perf = run_perf_stage(
            root,
            perf_sessions,
            calendar=calendar,
            dry_run=dry_run,
            git_head=receipt["research_git_head"],
            runner=hooks.perf_runner,
        )
        receipt["perf"] = {"status": perf["status"], "hash": perf.get("hash"), "latest": perf.get("latest"), "sessions": perf.get("sessions")}
        append_stage(receipt, "PERF_READY", "PASS", latest=perf.get("latest"), hash=perf.get("hash"))

        if dry_run and any(row.get("status") != "FE_READY" for row in fe.get("sessions") or []):
            raise PipelineStop("FE_NOT_READY", "dry-run found missing FE")
        if dry_run and any(row.get("status") != "PERF_READY" for row in perf.get("sessions") or []):
            raise PipelineStop("PERF_NOT_READY", "dry-run found missing PERF")

        pub = run_publisher_stage(
            root,
            as_of_session=resolved["target_session"],
            dry_run=dry_run,
            runner=hooks.publisher_runner,
            python_bin=python_bin,
        )
        snapshots = (pub.get("result") or {}).get("snapshots") or []
        snapshot = snapshots[-1] if snapshots else None
        if snapshot is None and not dry_run:
            isolated = Path(pub["output_root"]) / "snapshots" / f"{resolved['target_session']}.json"
            snapshot = json.loads(isolated.read_text(encoding="utf-8"))
        if snapshot is None:
            raise PipelineStop("PUBLISHER_FAILED", "Publisher produced no snapshot")
        metrics = validate_candidate(
            snapshot,
            as_of_session=resolved["target_session"],
            calendar=calendar,
            latest_perf_session=resolved["target_session"],
            fe_completeness_pass=True,
        )
        artifact_hash = pub.get("artifact_hash") or _snapshot_hash(snapshot)
        receipt["publisher"] = {
            "status": "PUBLISHER_READY",
            "hash": artifact_hash,
            "loaded_from": pub.get("loaded_from"),
            "signal_count": metrics["signal_count"],
            "today_signal_count": metrics["today_signal_count"],
            "coverage": coverage(snapshot),
        }
        append_stage(receipt, "PUBLISHER_READY", "PASS", hash=artifact_hash)

        already_current = not needed
        if site is not None:
            live = existing_snapshot(site, resolved["target_session"])
            if live is not None:
                if _snapshot_hash(live) != artifact_hash:
                    classify_same_date_diff(live, snapshot)
                already_current = already_current and website_latest_session(site) == resolved["target_session"]
            elif website_latest_session(site) == resolved["target_session"]:
                already_current = already_current
            else:
                already_current = False

        if dry_run:
            receipt["website"] = {"status": "NOT_WRITTEN", "already_current": already_current}
            receipt["test_result"] = "NOT_RUN"
            receipt["preview"] = {"status": "NOT_RUN"}
            receipt["production_status"] = "NOT_RUN"
            receipt["final_status"] = "ALREADY_CURRENT" if already_current else "DRY_RUN_READY"
            append_stage(receipt, "AWAITING_PRODUCTION_APPROVAL", "NOT_RUN")
            write_receipt(root, receipt)
            return receipt

        if site is None:
            raise PipelineStop("WEBSITE_REPO_UNSET", "website repo required after evidence stages")

        ingested = ingest_candidate(
            artifact_root=isolated_output_root(root, resolved["target_session"]),
            website_root=site,
            session_date=resolved["target_session"],
            research_root=root,
            calendar=calendar,
            latest_perf_session=resolved["target_session"],
            dry_run=False,
            ingest_new=hooks.ingest,
        )
        local = verify_local_ledger(
            site,
            session_date=resolved["target_session"],
            calendar=calendar,
            latest_perf_session=resolved["target_session"],
        )
        tests = run_relevant_tests(site, runner=hooks.tests)
        receipt["website"] = {
            "status": ingested.get("status"),
            "classification": ingested.get("classification"),
            "candidate_hash": local.get("snapshot_hash"),
        }
        receipt["test_result"] = "PASS" if tests.get("ok") else "FAIL"
        append_stage(receipt, "WEBSITE_INGESTED", "PASS", classification=ingested.get("classification"))
        append_stage(receipt, "LOCAL_VERIFIED", "PASS", **{k: local[k] for k in ("signal_count", "today_signal_count") if k in local})

        commit_sha = commit_website_data(
            site,
            session_date=resolved["target_session"],
            dry_run=False,
            committer=hooks.website_commit,
        )
        receipt["website"]["commit_sha"] = commit_sha

        if already_current and ingested.get("classification") in {None, "IDENTICAL"}:
            receipt["preview"] = {"status": "NOT_RUN", "reason": "ALREADY_CURRENT"}
            receipt["production_status"] = "NOT_RUN"
            receipt["final_status"] = "ALREADY_CURRENT"
            write_receipt(root, receipt)
            return receipt

        preview = deploy_preview(site, deployer=hooks.preview_deploy)
        receipt["preview"] = {"id": preview.get("id"), "url": preview.get("url"), "status": "PREVIEW_DEPLOYED"}
        append_stage(receipt, "PREVIEW_DEPLOYED", "PASS", preview_id=preview.get("id"), url=preview.get("url"))
        verified = smoke_preview(
            site,
            session_date=resolved["target_session"],
            url=str(preview.get("url")),
            smoker=hooks.preview_smoke,
        )
        receipt["preview"]["verification"] = verified
        append_stage(receipt, "PREVIEW_VERIFIED", "PASS")

        anti = None
        try:
            anti = (hooks.anti_rollback or read_only_anti_rollback)(site)
        except Exception as exc:
            anti = {"ok": False, "code": type(exc).__name__, "message": str(exc)}
        receipt["preview"]["anti_rollback"] = anti
        receipt["production_status"] = "NOT_RUN"
        receipt["final_status"] = "AWAITING_PRODUCTION_APPROVAL"
        append_stage(receipt, "AWAITING_PRODUCTION_APPROVAL", "PASS")
        write_receipt(root, receipt)
        return receipt
    except PipelineStop as exc:
        receipt["final_status"] = exc.stop_code
        receipt["error"] = {"reason": exc.reason, "message": str(exc), "details": exc.details}
        write_receipt(root, receipt)
        raise
    finally:
        if locked:
            release_lock(root, run_id=run_id)


def utc_run_id() -> str:
    return uuid.uuid4().hex[:12]


__all__ = ["PIPELINE_VERSION", "PipelineHooks", "run_pipeline_v1"]

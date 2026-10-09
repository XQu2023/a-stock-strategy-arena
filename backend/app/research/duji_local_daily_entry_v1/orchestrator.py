"""Thin official daily orchestrator. Sequences frozen modules only."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable

from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.duji_daily_pipeline.receipt import strip_secrets, utc_now
from app.research.duji_local_daily_entry_v1.a20_adapter import invoke_a20_a40_forward
from app.research.duji_local_daily_entry_v1.calendar_gate import classify_target_session
from app.research.duji_local_daily_entry_v1.constants import (
    AUTO_RETRY,
    MODULE_ID,
    PRODUCTION_MAX_ATTEMPTS,
    STAGE_ORDER,
    STATUS_DRY_RUN,
    STATUS_INCOMPLETE,
    STATUS_MARKET_CLOSED,
    STATUS_PRODUCTION_PASS,
)
from app.research.duji_local_daily_entry_v1.git_head import resolve_research_git_head
from app.research.duji_local_daily_entry_v1.logging_io import default_log_dir, new_log_path, write_log_line
from app.research.duji_local_daily_entry_v1.market_probe import default_vendor, probe_market_completeness
from app.research.duji_local_daily_entry_v1.prospective_adapter import invoke_double_prospective
from app.research.duji_local_daily_entry_v1.publication_adapter import (
    current_release_sha,
    invoke_commit_website_data,
    invoke_double_trend_publication,
    invoke_ingest_candidate,
    invoke_publisher_stage,
    invoke_strength_sidecar,
    invoke_unified_b1_anti_rollback,
    resolve_release_root,
)
from app.research.duji_local_daily_entry_v1.summary import format_summary
from app.research.duji_unattended_production_auth_v1.errors import AuthBlocked
from app.research.duji_unattended_production_auth_v1.orchestrator import run_unattended_production
from app.research.forward_evidence.paths import repo_root

StageFn = Callable[..., Any]


@dataclass
class DailyHooks:
    calendar_loader: Callable[..., Any] | None = None
    calendar_extender: Callable[..., Any] | None = None
    market_probe: StageFn | None = None
    market_vendor: Any = None
    fe: StageFn | None = None
    perf: StageFn | None = None
    a20: StageFn | None = None
    a20_engine: Callable[..., Any] | None = None
    prospective: StageFn | None = None
    prospective_incremental: StageFn | None = None
    publisher: StageFn | None = None
    ingest: StageFn | None = None
    strength_sidecar: StageFn | None = None
    double_trend: StageFn | None = None
    commit_website: StageFn | None = None
    unified_gates: StageFn | None = None
    data_only_release: StageFn | None = None
    auth_preflight: StageFn | None = None
    production: StageFn | None = None
    deploy_fn: Callable[..., Any] | None = None
    inspect_fn: Callable[..., Any] | None = None
    smoke_fn: Callable[..., Any] | None = None
    runtime_dependency_preflight: StageFn | None = None
    strength_reference_preflight: StageFn | None = None
    auth_env: dict[str, str] | None = None
    keychain_reader: Callable[[], str | None] | None = None
    api_get: Callable[..., Any] | None = None
    website_resolver: Callable[..., Path] | None = None
    git_head_resolver: Callable[[Path], str] | None = None


def _stage(receipt: dict[str, Any], name: str, status: str, **extra: Any) -> dict[str, Any]:
    row = strip_secrets({"name": name, "status": status, "at": utc_now(), **extra})
    receipt.setdefault("stages", []).append(row)
    return row


def _fail(receipt: dict[str, Any], *, gate: str, reason: str, message: str = "") -> dict[str, Any]:
    receipt["failed_gate"] = gate
    receipt["stop_reason"] = reason
    receipt["final_status"] = reason
    if message:
        receipt["message"] = message
    receipt["run_finished_at"] = utc_now()
    return receipt


def run_local_daily(
    *,
    repo: Path | None = None,
    website_root: Path | None = None,
    dry_run: bool = False,
    now: Any = None,
    hooks: DailyHooks | None = None,
    log_dir: Path | None = None,
    execute_production: bool | None = None,
    resume_auto_failure: str | None = None,
    tushare_keychain_reader: Callable[[], str | None] | None = None,
) -> dict[str, Any]:
    root = repo or repo_root()
    hooks = hooks or DailyHooks()
    run_id = uuid.uuid4().hex[:12]
    dest = log_dir or default_log_dir(root)
    log_path = new_log_path(dest, run_id=run_id)
    produce = (not dry_run) if execute_production is None else bool(execute_production) and not dry_run
    from app.research.duji_auto_daily_v1.execution_lock import acquire_execution_lock, release_execution_lock

    lock = acquire_execution_lock(root, holder="duji-daily")
    if lock.blocked:
        return strip_secrets(
            {
                "schema": "duji_local_daily_entry_receipt.v1",
                "module_id": MODULE_ID,
                "final_status": "EXECUTION_LOCK_HELD",
                "stop_reason": "EXECUTION_LOCK_HELD",
                "failed_gate": "EXECUTION_LOCK",
                "production_attempted": False,
                "production_changed": False,
                "deploy_count": 0,
            }
        )
    receipt: dict[str, Any] = {
        "schema": "duji_local_daily_entry_receipt.v1",
        "module_id": MODULE_ID,
        "run_id": run_id,
        "run_started_at": utc_now(),
        "dry_run": bool(dry_run),
        "auto_retry": AUTO_RETRY,
        "production_max_attempts": PRODUCTION_MAX_ATTEMPTS,
        "production_attempted": False,
        "production_changed": False,
        "deploy_count": 0,
        "retry_count": 0,
        "wrote_official_market_files": False,
        "log_path": str(log_path),
        "stages": [],
        "final_status": "RUNNING",
        "auto_failure_resume": resume_auto_failure,
    }
    recovery_original: dict[str, Any] | None = None
    try:
        with log_path.open("w", encoding="utf-8") as log:
            write_log_line(
                log,
                {
                    "event": "run_start",
                    "run_id": run_id,
                    "dry_run": dry_run,
                    "module_id": MODULE_ID,
                },
            )
            try:
                requested_recovery_date: date | None = None
                if resume_auto_failure:
                    from app.research.duji_auto_daily_v1.recovery import authorize_resume_auto_failure

                    recovery_original = authorize_resume_auto_failure(root, str(resume_auto_failure))
                    receipt["original_auto_marker_preserved"] = True
                    receipt["original_auto_final_status"] = recovery_original.get("final_status")
                    try:
                        requested_recovery_date = date.fromisoformat(str(resume_auto_failure))
                    except ValueError as exc:
                        raise PipelineStop(
                            "RESUME_AUTO_FAILURE_DATE_INVALID",
                            f"invalid recovery date {resume_auto_failure!r}",
                        ) from exc
                    receipt["requested_recovery_date"] = requested_recovery_date.isoformat()
                    receipt["target_session"] = requested_recovery_date.isoformat()
                else:
                    from app.research.duji_daily_pipeline.calendar_resolve import natural_date

                    receipt["target_session"] = natural_date(now=now).isoformat()
                from app.research.duji_runtime_dependency_v1 import (
                    STATUS_BLOCKED as RUNTIME_DEPENDENCY_BLOCKED,
                    run_runtime_dependency_preflight,
                )

                dep = (hooks.runtime_dependency_preflight or run_runtime_dependency_preflight)(
                    repo=root,
                    website=website_root,
                )
                _stage(
                    receipt,
                    "RUNTIME_DEPENDENCY_PREFLIGHT",
                    "PASS" if dep.get("final_status") != RUNTIME_DEPENDENCY_BLOCKED else "FAIL",
                    setup_manifest_exists=dep.get("setup_manifest_exists"),
                )
                write_log_line(
                    log,
                    {
                        "event": "stage",
                        "run_id": run_id,
                        "stage": "RUNTIME_DEPENDENCY_PREFLIGHT",
                        "status": dep.get("final_status"),
                    },
                )
                if dep.get("final_status") == RUNTIME_DEPENDENCY_BLOCKED:
                    _fail(
                        receipt,
                        gate="RUNTIME_DEPENDENCY_PREFLIGHT",
                        reason=RUNTIME_DEPENDENCY_BLOCKED,
                        message=str(dep.get("stop_reason") or RUNTIME_DEPENDENCY_BLOCKED),
                    )
                    write_log_line(log, {"event": "final", "run_id": run_id, **receipt})
                    receipt["summary"] = format_summary(receipt)
                    return strip_secrets(receipt)

                classified = classify_target_session(
                    root,
                    now=now,
                    requested_date=requested_recovery_date,
                    extender=hooks.calendar_extender,
                    allow_extend=not dry_run,
                    loader=hooks.calendar_loader,
                )
                session_iso = str(classified["target_session"])
                session = date.fromisoformat(session_iso)
                if requested_recovery_date is not None and session != requested_recovery_date:
                    raise PipelineStop(
                        "RECOVERY_SESSION_DRIFT",
                        f"requested {requested_recovery_date.isoformat()} mutated to {session_iso}",
                    )
                receipt["target_session"] = session_iso
                if requested_recovery_date is not None:
                    receipt["requested_recovery_date"] = requested_recovery_date.isoformat()
                _stage(
                    receipt,
                    "CALENDAR",
                    classified.get("trade_calendar") or "OPEN",
                    trade_calendar=classified.get("trade_calendar"),
                    target_session=session_iso,
                )
                write_log_line(
                    log,
                    {
                        "event": "stage",
                        "run_id": run_id,
                        "target_session": session_iso,
                        "stage": "CALENDAR",
                        "status": classified.get("trade_calendar"),
                    },
                )
                if classified.get("final_status") == STATUS_MARKET_CLOSED:
                    _fail(receipt, gate="CALENDAR", reason=STATUS_MARKET_CLOSED)
                    write_log_line(log, {"event": "final", "run_id": run_id, **receipt})
                    receipt["summary"] = format_summary(receipt)
                    return strip_secrets(receipt)

                from app.research.duji_tushare_credential_v1 import (
                    STATUS_BLOCKED as TUSHARE_CREDENTIAL_BLOCKED,
                    preflight_tushare_credential,
                )

                cred = preflight_tushare_credential(
                    keychain_reader=tushare_keychain_reader,
                    require_vendor=False,
                )
                receipt["tushare_preflight_found"] = cred.get("tushare_preflight_found")
                receipt["tushare_preflight_source"] = cred.get("tushare_preflight_source")
                receipt["tushare_preflight_valid"] = cred.get("tushare_preflight_valid")
                _stage(
                    receipt,
                    "TUSHARE_CREDENTIAL",
                    "PASS" if cred.get("final_status") != TUSHARE_CREDENTIAL_BLOCKED else "FAIL",
                    found=cred.get("tushare_credential_found"),
                    source=cred.get("tushare_credential_source"),
                )
                write_log_line(
                    log,
                    {
                        "event": "stage",
                        "run_id": run_id,
                        "stage": "TUSHARE_CREDENTIAL",
                        "status": cred.get("final_status"),
                        "source": cred.get("tushare_credential_source"),
                    },
                )
                vendor_needed = not (
                    dry_run and hooks.market_probe is None and hooks.fe is None
                )
                if vendor_needed and cred.get("final_status") == TUSHARE_CREDENTIAL_BLOCKED:
                    _fail(
                        receipt,
                        gate="TUSHARE_CREDENTIAL",
                        reason=TUSHARE_CREDENTIAL_BLOCKED,
                        message="TUSHARE credential unavailable",
                    )
                    write_log_line(log, {"event": "final", "run_id": run_id, **receipt})
                    receipt["summary"] = format_summary(receipt)
                    return strip_secrets(receipt)

                from app.research.duji_runtime_dependency_v1 import (
                    STATUS_BLOCKED_STRENGTH_REFERENCE,
                    run_strength_reference_preflight,
                )

                strength_ref = (hooks.strength_reference_preflight or run_strength_reference_preflight)(
                    repo=root,
                )
                _stage(
                    receipt,
                    "STRENGTH_REFERENCE_PREFLIGHT",
                    "PASS" if strength_ref.get("final_status") != STATUS_BLOCKED_STRENGTH_REFERENCE else "FAIL",
                    exists=strength_ref.get("exists"),
                    byte_match=strength_ref.get("byte_match"),
                    protocol_identity_valid=strength_ref.get("protocol_identity_valid"),
                )
                write_log_line(
                    log,
                    {
                        "event": "stage",
                        "run_id": run_id,
                        "stage": "STRENGTH_REFERENCE_PREFLIGHT",
                        "status": strength_ref.get("final_status"),
                    },
                )
                if strength_ref.get("final_status") == STATUS_BLOCKED_STRENGTH_REFERENCE:
                    _fail(
                        receipt,
                        gate="STRENGTH_REFERENCE_PREFLIGHT",
                        reason=STATUS_BLOCKED_STRENGTH_REFERENCE,
                        message=str(strength_ref.get("stop_reason") or STATUS_BLOCKED_STRENGTH_REFERENCE),
                    )
                    write_log_line(log, {"event": "final", "run_id": run_id, **receipt})
                    receipt["summary"] = format_summary(receipt)
                    return strip_secrets(receipt)

                if dry_run and hooks.market_probe is None and hooks.fe is None:
                    already = {row.get("name") for row in receipt.get("stages") or []}
                    for name in STAGE_ORDER:
                        if name in already:
                            continue
                        _stage(receipt, name, "DRY_RUN")
                        write_log_line(
                            log,
                            {
                                "event": "stage",
                                "run_id": run_id,
                                "target_session": session_iso,
                                "stage": name,
                                "status": "DRY_RUN",
                            },
                        )
                    receipt["final_status"] = STATUS_DRY_RUN
                    receipt["run_finished_at"] = utc_now()
                    write_log_line(log, {"event": "final", "run_id": run_id, **receipt})
                    receipt["summary"] = format_summary(receipt)
                    return strip_secrets(receipt)

                if requested_recovery_date is not None and session != requested_recovery_date:
                    raise PipelineStop(
                        "RECOVERY_SESSION_DRIFT",
                        f"requested {requested_recovery_date.isoformat()} mutated before MARKET_PROBE to {session.isoformat()}",
                    )
                probe = hooks.market_probe or (
                    (lambda **_k: probe_market_completeness(
                        session,
                        vendor=hooks.market_vendor or default_vendor(),
                        write=False,
                    ))
                    if not dry_run
                    else (lambda **_k: {"status": "PASS", "wrote_official_market_files": False})
                )
                market = probe(session=session, persist=not dry_run)
                receipt["wrote_official_market_files"] = bool(market.get("wrote_official_market_files"))
                _stage(receipt, "MARKET_PROBE", str(market.get("status") or "PASS"), **{k: market[k] for k in ("daily", "unknown_missing") if k in market})
                write_log_line(log, {"event": "stage", "run_id": run_id, "stage": "MARKET_PROBE", "status": market.get("status")})

                calendar = classified.get("calendar")
                fe = (hooks.fe or _default_fe)(
                    repo=root,
                    session=session,
                    persist=not dry_run,
                    calendar=calendar,
                )
                receipt["fe_action"] = fe.get("fe_action") or fe.get("action")
                _stage(
                    receipt,
                    "FE",
                    str(fe.get("status") or "PASS"),
                    s9_count=fe.get("s9_count"),
                    practical_count=fe.get("practical_count"),
                    d1_status=fe.get("d1_status"),
                    fe_action=receipt.get("fe_action"),
                )
                receipt["s9_count"] = fe.get("s9_count")
                receipt["practical_count"] = fe.get("practical_count")
                write_log_line(
                    log,
                    {
                        "event": "stage",
                        "run_id": run_id,
                        "stage": "FE",
                        "status": fe.get("status"),
                        "fe_action": receipt.get("fe_action"),
                    },
                )
                from app.research.duji_strength_evidence_contract_v1.paths import contract_required

                contract_status = str(
                    ((fe.get("report") or {}).get("strength_evidence_contract") or {}).get("final_status")
                    or fe.get("strength_contract_status")
                    or ("PASS" if not contract_required(session) else "")
                )
                if contract_required(session) and contract_status != "PASS" and str(fe.get("status") or "") == "PASS":
                    contract_status = "FAIL"
                _stage(
                    receipt,
                    "STRENGTH_EVIDENCE_CONTRACT",
                    contract_status or ("SKIP" if not contract_required(session) else "FAIL"),
                )
                write_log_line(
                    log,
                    {
                        "event": "stage",
                        "run_id": run_id,
                        "stage": "STRENGTH_EVIDENCE_CONTRACT",
                        "status": contract_status or "SKIP",
                    },
                )
                if contract_required(session) and contract_status != "PASS":
                    _fail(
                        receipt,
                        gate="STRENGTH_EVIDENCE_CONTRACT",
                        reason="BLOCKED_STRENGTH_EVIDENCE",
                        message="Strength evidence/replay failed before publication",
                    )
                    write_log_line(log, {"event": "final", "run_id": run_id, **receipt})
                    receipt["summary"] = format_summary(receipt)
                    return strip_secrets(receipt)

                git_head = ""
                if not dry_run:
                    git_head = (hooks.git_head_resolver or resolve_research_git_head)(root)
                    receipt["research_git_head"] = git_head
                perf = (hooks.perf or _default_perf)(
                    repo=root,
                    session=session,
                    persist=not dry_run,
                    calendar=calendar,
                    git_head=git_head,
                )
                _stage(receipt, "PERF", str(perf.get("status") or "PASS"))
                write_log_line(log, {"event": "stage", "run_id": run_id, "stage": "PERF", "status": perf.get("status")})

                a20 = (hooks.a20 or _default_a20)(
                    repo=root,
                    session=session,
                    persist=not dry_run,
                    engine=hooks.a20_engine,
                    market=market,
                )
                _stage(receipt, "A20_A40", str(a20.get("status") or "PASS"))
                write_log_line(log, {"event": "stage", "run_id": run_id, "stage": "A20_A40", "status": a20.get("status")})
                if str(a20.get("status") or "") == "BLOCKED" and not dry_run:
                    raise PipelineStop("A20_A40_BLOCKED", "A20/A40 market gate BLOCKED")

                prospective = (hooks.prospective or _default_prospective)(
                    repo=root,
                    session=session,
                    persist=not dry_run,
                    incremental=hooks.prospective_incremental,
                )
                _stage(
                    receipt,
                    "PROSPECTIVE",
                    str(prospective.get("status") or "PASS"),
                    protocol_sha256=prospective.get("protocol_sha256"),
                )
                receipt["protocol_sha256"] = prospective.get("protocol_sha256")
                write_log_line(log, {"event": "stage", "run_id": run_id, "stage": "PROSPECTIVE", "status": prospective.get("status")})

                site: Path | None = None
                if hooks.website_resolver is not None:
                    site = hooks.website_resolver(website_root)
                elif website_root is not None or not dry_run:
                    site = resolve_release_root(website_root)

                pub = (hooks.publisher or _default_publisher)(
                    repo=root,
                    session=session,
                    persist=not dry_run,
                    website_root=site,
                )
                _stage(receipt, "PUBLISHER", str(pub.get("status") or "PASS"))
                write_log_line(log, {"event": "stage", "run_id": run_id, "stage": "PUBLISHER", "status": pub.get("status")})

                ingested = (hooks.ingest or _default_ingest)(
                    repo=root,
                    session=session,
                    persist=not dry_run,
                    website_root=site,
                    artifact=pub,
                    calendar=calendar,
                )
                _stage(receipt, "INGEST", str(ingested.get("status") or "PASS"))
                sidecar = (hooks.strength_sidecar or _default_sidecar)(
                    repo=root,
                    session=session,
                    persist=not dry_run,
                    website_root=site,
                    snapshot=pub.get("snapshot") or ingested.get("snapshot") or {},
                    fe_report=fe.get("report") or {},
                )
                _stage(receipt, "STRENGTH_SIDECAR", str(sidecar.get("status") or "PASS"))
                trend = (hooks.double_trend or _default_double_trend)(
                    repo=root,
                    session=session,
                    persist=not dry_run,
                    website_root=site,
                    a20=a20,
                )
                _stage(receipt, "DOUBLE_TREND_PUBLICATION", str(trend.get("status") or "PASS"))

                committed = (hooks.commit_website or _default_commit)(
                    website_root=site,
                    session=session,
                    persist=not dry_run,
                )
                expected = str(committed.get("expected_release_sha") or (current_release_sha(site) if site is not None else ""))
                receipt["expected_release_sha"] = expected
                receipt["release_sha"] = expected
                receipt["production_root"] = str(site) if site is not None else None
                _stage(receipt, "COMMIT_WEBSITE_DATA", str(committed.get("status") or "PASS"), expected_release_sha=expected)
                write_log_line(
                    log,
                    {
                        "event": "stage",
                        "run_id": run_id,
                        "stage": "COMMIT_WEBSITE_DATA",
                        "status": committed.get("status"),
                        "release_sha": expected,
                    },
                )

                gates = (hooks.unified_gates or _default_unified)(website_root=site, persist=not dry_run)
                _stage(receipt, "UNIFIED_B1_ANTI_ROLLBACK", str(gates.get("status") or "PASS"))
                released = (hooks.data_only_release or _default_release)(
                    website_root=site,
                    expected_release_sha=expected,
                    persist=not dry_run,
                )
                if str(released.get("root_head") or expected) != expected and not dry_run:
                    raise PipelineStop("RELEASE_SHA_GATE", "ROOT_HEAD != EXPECTED_RELEASE_SHA")
                _stage(receipt, "DATA_ONLY_RELEASE", str(released.get("status") or "PASS"), expected_release_sha=expected)

                auth = (hooks.auth_preflight or _default_auth)(
                    website_root=site,
                    expected_release_sha=expected,
                    session=session_iso,
                    persist=not dry_run,
                    hooks=hooks,
                )
                _stage(receipt, "AUTH_PREFLIGHT", str(auth.get("status") or auth.get("final_status") or "PASS"))
                write_log_line(log, {"event": "stage", "run_id": run_id, "stage": "AUTH_PREFLIGHT", "status": auth.get("status") or auth.get("final_status")})
                if str(auth.get("status") or auth.get("final_status") or "") in {"AUTH_BLOCKED", "FAIL"}:
                    receipt["deploy_count"] = 0
                    _fail(receipt, gate="AUTH_PREFLIGHT", reason=str(auth.get("final_status") or "AUTH_BLOCKED"))
                    write_log_line(log, {"event": "final", "run_id": run_id, **receipt})
                    receipt["summary"] = format_summary(receipt)
                    return strip_secrets(receipt)

                if not produce:
                    for name in ("PRODUCTION_DEPLOY", "POST_DEPLOY_SHA", "LIVE_SMOKE"):
                        _stage(receipt, name, "DRY_RUN")
                    receipt["final_status"] = STATUS_DRY_RUN
                    receipt["run_finished_at"] = utc_now()
                    write_log_line(log, {"event": "final", "run_id": run_id, **receipt})
                    receipt["summary"] = format_summary(receipt)
                    return strip_secrets(receipt)

                production = (hooks.production or _default_production)(
                    website_root=site,
                    expected_release_sha=expected,
                    session=session_iso,
                    hooks=hooks,
                )
                receipt["deploy_count"] = int(production.get("deploy_count") or 0)
                receipt["retry_count"] = int(production.get("retry_count") or 0)
                receipt["production_attempted"] = bool(production.get("production_attempted"))
                receipt["production_changed"] = bool(production.get("production_changed"))
                receipt["deployment_id"] = production.get("deployment_id")
                deploy_status = str(production.get("deploy_status") or production.get("final_status") or "PASS")
                _stage(receipt, "PRODUCTION_DEPLOY", deploy_status, deployment_id=production.get("deployment_id"))
                write_log_line(
                    log,
                    {
                        "event": "stage",
                        "run_id": run_id,
                        "stage": "PRODUCTION_DEPLOY",
                        "status": deploy_status,
                        "deployment_id": production.get("deployment_id"),
                        "release_sha": expected,
                    },
                )
                if deploy_status not in {"PASS", STATUS_PRODUCTION_PASS}:
                    _fail(
                        receipt,
                        gate="PRODUCTION_DEPLOY",
                        reason=str(production.get("final_status") or deploy_status),
                    )
                    write_log_line(log, {"event": "final", "run_id": run_id, **receipt})
                    receipt["summary"] = format_summary(receipt)
                    return strip_secrets(receipt)

                sha_status = str(production.get("sha_status") or "PASS")
                _stage(receipt, "POST_DEPLOY_SHA", sha_status, deployment_git_sha=production.get("deployment_git_sha"))
                if sha_status != "PASS":
                    _fail(receipt, gate="POST_DEPLOY_SHA", reason=str(production.get("final_status") or "POST_DEPLOY_SHA_GATE"))
                    write_log_line(log, {"event": "final", "run_id": run_id, **receipt})
                    receipt["summary"] = format_summary(receipt)
                    return strip_secrets(receipt)

                smoke_status = str(production.get("smoke_status") or "PASS")
                _stage(receipt, "LIVE_SMOKE", smoke_status)
                if smoke_status != "PASS" or str(production.get("final_status") or "") != STATUS_PRODUCTION_PASS:
                    _fail(receipt, gate="LIVE_SMOKE", reason=str(production.get("final_status") or "LIVE_SMOKE_GATE"))
                    write_log_line(log, {"event": "final", "run_id": run_id, **receipt})
                    receipt["summary"] = format_summary(receipt)
                    return strip_secrets(receipt)

                receipt["final_status"] = STATUS_PRODUCTION_PASS
                receipt["run_finished_at"] = utc_now()
                write_log_line(log, {"event": "final", "run_id": run_id, **receipt})
                receipt["summary"] = format_summary(receipt)
                return strip_secrets(receipt)
            except PipelineStop as exc:
                gate = receipt["stages"][-1]["name"] if receipt.get("stages") else "UNKNOWN"
                if exc.reason == STATUS_INCOMPLETE:
                    gate = "MARKET_PROBE"
                elif exc.reason in {STATUS_MARKET_CLOSED, "CALENDAR_NOT_AUTHORITATIVE"}:
                    gate = "CALENDAR"
                elif exc.reason == "GIT_HEAD_UNRESOLVED":
                    gate = "PERF"
                elif exc.reason == "BLOCKED_RUNTIME_DEPENDENCY":
                    gate = "RUNTIME_DEPENDENCY_PREFLIGHT"
                elif exc.reason == "BLOCKED_STRENGTH_REFERENCE":
                    gate = "STRENGTH_REFERENCE_PREFLIGHT"
                _fail(receipt, gate=gate, reason=exc.reason, message=str(exc))
                if not any(row.get("name") == gate for row in receipt.get("stages") or []):
                    _stage(receipt, gate, "FAIL", stop_reason=exc.reason)
                write_log_line(log, {"event": "final", "run_id": run_id, **receipt})
                receipt["summary"] = format_summary(receipt)
                return strip_secrets(receipt)
            except AuthBlocked as exc:
                _fail(receipt, gate="AUTH_PREFLIGHT", reason=exc.reason, message=str(exc))
                write_log_line(log, {"event": "final", "run_id": run_id, **receipt})
                receipt["summary"] = format_summary(receipt)
                return strip_secrets(receipt)
            except Exception as exc:
                _fail(receipt, gate="UNKNOWN", reason=type(exc).__name__, message=str(exc))
                write_log_line(log, {"event": "final", "run_id": run_id, **receipt})
                receipt["summary"] = format_summary(receipt)
                return strip_secrets(receipt)
    finally:
        if recovery_original is not None and str(receipt.get("final_status") or "") not in {"", "RUNNING"}:
            from app.research.duji_auto_daily_v1.recovery import write_recovery_marker

            write_recovery_marker(
                root,
                shanghai_date=str(resume_auto_failure),
                original=recovery_original,
                final_status=str(receipt.get("final_status") or "UNKNOWN"),
                exit_code=0 if receipt.get("final_status") == STATUS_PRODUCTION_PASS else 2,
                deployment_id=receipt.get("deployment_id"),
            )
        release_execution_lock(lock)


def _default_fe(*, repo: Path, session: date, persist: bool, calendar: Any = None) -> dict[str, Any]:
    if not persist:
        return {"status": "DRY_RUN", "fe_action": "DRY_RUN"}
    from app.research.duji_daily_pipeline.fe_stage import run_fe_stage
    from app.research.duji_publisher.reader import load_daily_report
    from app.research.forward_evidence.manual_live_session import existing_committed_session
    from app.research.forward_evidence.paths import production_vault_root

    already = existing_committed_session(repo, session)
    result = run_fe_stage(repo, [session], dry_run=False)
    report = load_daily_report(production_vault_root(repo=repo), session.isoformat()) or {}
    rows = list(result.get("sessions") or [])
    action = str((rows[-1] if rows else {}).get("action") or "")
    fe_action = "SKIP_VERIFIED" if already and action == "verified" else "RAN"
    return {
        "status": "PASS",
        "fe_action": fe_action,
        "action": fe_action,
        "s9_count": report.get("new_frozen_s9_signals"),
        "practical_count": report.get("new_practical_v1_signals"),
        "d1_status": "PASS" if report.get("new_d1_entries") is not None else None,
        "report": report,
        **result,
    }


def _default_perf(
    *,
    repo: Path,
    session: date,
    persist: bool,
    calendar: Any = None,
    git_head: str = "",
) -> dict[str, Any]:
    if not persist:
        return {"status": "DRY_RUN"}
    from app.research.duji_daily_pipeline.perf_stage import run_perf_stage

    resolved = str(git_head or "").strip()
    if not resolved:
        resolved = resolve_research_git_head(repo)
    return {
        "status": "PASS",
        "git_head": resolved,
        **run_perf_stage(repo, [session], calendar=calendar, dry_run=False, git_head=resolved),
    }


def _default_a20(
    *,
    repo: Path,
    session: date,
    persist: bool,
    engine: Any = None,
    market: Any = None,
) -> dict[str, Any]:
    if not persist:
        return {"status": "DRY_RUN"}
    return invoke_a20_a40_forward(repo=repo, session=session, persist=True, engine=engine, market=market)


def _default_prospective(*, repo: Path, session: date, persist: bool, incremental: Any = None) -> dict[str, Any]:
    return invoke_double_prospective(repo=repo, session=session, persist=persist, incremental=incremental)


def _default_publisher(**kwargs: Any) -> dict[str, Any]:
    if not kwargs.get("persist"):
        return {"status": "DRY_RUN", "snapshot": {}}
    import json

    result = invoke_publisher_stage(
        kwargs["repo"],
        as_of_session=kwargs["session"].isoformat(),
        dry_run=False,
    )
    snapshots = (result.get("result") or {}).get("snapshots") or []
    snapshot = snapshots[-1] if snapshots else None
    if snapshot is None:
        isolated = Path(str(result.get("output_root") or "")) / "snapshots" / f"{kwargs['session'].isoformat()}.json"
        if isolated.is_file():
            snapshot = json.loads(isolated.read_text(encoding="utf-8"))
    if snapshot is None:
        raise PipelineStop("PUBLISHER_FAILED", "Publisher produced no snapshot")
    return {"status": "PASS", "snapshot": snapshot, **result}


def _default_ingest(**kwargs: Any) -> dict[str, Any]:
    if not kwargs.get("persist"):
        return {"status": "DRY_RUN"}
    from app.research.duji_daily_pipeline.publisher_stage import isolated_output_root

    artifact = kwargs.get("artifact") or {}
    raw_root = artifact.get("output_root")
    artifact_root = Path(raw_root) if raw_root else isolated_output_root(
        kwargs["repo"],
        kwargs["session"].isoformat(),
    )
    return {"status": "PASS", **invoke_ingest_candidate(
        artifact_root=artifact_root,
        website_root=kwargs["website_root"],
        session_date=kwargs["session"].isoformat(),
        research_root=kwargs["repo"],
        calendar=kwargs.get("calendar"),
        latest_perf_session=kwargs["session"].isoformat(),
        dry_run=False,
    )}


def _default_sidecar(**kwargs: Any) -> dict[str, Any]:
    if not kwargs.get("persist"):
        return {"status": "DRY_RUN"}
    return {"status": "PASS", **invoke_strength_sidecar(
        website_root=kwargs["website_root"],
        snapshot=kwargs.get("snapshot") or {},
        fe_report=kwargs.get("fe_report") or {},
        session_date=kwargs["session"].isoformat(),
        write=True,
    )}


def _default_double_trend(**kwargs: Any) -> dict[str, Any]:
    if not kwargs.get("persist"):
        return {"status": "DRY_RUN"}
    from app.research.duji_daily_pipeline.double_trend_stage import resolve_engine_root

    repo: Path = kwargs["repo"]
    session = kwargs["session"].isoformat()
    website = kwargs["website_root"]
    try:
        resolve_engine_root(repo)
    except PipelineStop as exc:
        if exc.reason != "A20_A40_ENGINE_UNAVAILABLE":
            raise
        import json

        a20 = kwargs.get("a20") or {}
        output = repo / "tmp/audit/duji_daily_pipeline/double_trend" / session
        output.mkdir(parents=True, exist_ok=True)
        preview = output / "daily_publication_preview.json"
        preview.write_text(
            json.dumps(
                {
                    "latest": {
                        "as_of_session": session,
                        "a20_new": list(a20.get("A20_NEW") or []),
                        "a40_new": list(a20.get("A40_CONFIRMED") or []),
                    }
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return {
            "status": "PASS",
            **invoke_double_trend_publication(
                website_root=website,
                source=preview,
                session_date=session,
            ),
        }
    return {"status": "PASS", **invoke_double_trend_publication(
        repo=repo,
        website_root=website,
        session_date=session,
        dry_run=False,
    )}


def _default_commit(**kwargs: Any) -> dict[str, Any]:
    site = kwargs.get("website_root")
    if site is None or not kwargs.get("persist"):
        return {"status": "DRY_RUN", "expected_release_sha": ""}
    sha = invoke_commit_website_data(site, session_date=kwargs["session"].isoformat(), dry_run=False)
    return {"status": "PASS", "expected_release_sha": sha or current_release_sha(site)}


def _default_unified(**kwargs: Any) -> dict[str, Any]:
    if not kwargs.get("persist") or kwargs.get("website_root") is None:
        return {"status": "DRY_RUN"}
    return {"status": "PASS", **invoke_unified_b1_anti_rollback(kwargs["website_root"])}


def _default_release(**kwargs: Any) -> dict[str, Any]:
    site = kwargs.get("website_root")
    expected = str(kwargs.get("expected_release_sha") or "")
    if site is None or not kwargs.get("persist"):
        return {"status": "DRY_RUN", "root_head": expected}
    head = current_release_sha(site)
    return {"status": "PASS", "root_head": head}


def _default_auth(**kwargs: Any) -> dict[str, Any]:
    if not kwargs.get("persist"):
        return {"status": "DRY_RUN", "final_status": "AUTH_READY_FOR_UNATTENDED_DEPLOY"}
    from app.research.duji_unattended_production_auth_v1.auth_preflight import run_auth_preflight

    hooks: DailyHooks = kwargs["hooks"]
    result = run_auth_preflight(
        env=hooks.auth_env,
        keychain_reader=hooks.keychain_reader,
        api_get=hooks.api_get,
        require_durable=True,
    )
    status = "PASS" if result.get("auth_ready_for_unattended_deploy") else "AUTH_BLOCKED"
    return {"status": status, "final_status": result.get("final_status") or status, **result}


def _default_production(**kwargs: Any) -> dict[str, Any]:
    hooks: DailyHooks = kwargs["hooks"]
    receipt = run_unattended_production(
        website_root=kwargs["website_root"],
        expected_release_sha=kwargs["expected_release_sha"],
        candidate_session=kwargs["session"],
        execute_production=True,
        env=hooks.auth_env,
        keychain_reader=hooks.keychain_reader,
        api_get=hooks.api_get,
        deploy_fn=hooks.deploy_fn,
        inspect_fn=hooks.inspect_fn,
        smoke_fn=hooks.smoke_fn,
    )
    final = str(receipt.get("final_status") or "")
    attempted = bool(receipt.get("production_attempted"))
    return {
        "final_status": final,
        "production_attempted": attempted,
        "production_changed": bool(receipt.get("production_changed")),
        "deployment_id": receipt.get("deployment_id"),
        "deploy_count": 1 if attempted else 0,
        "retry_count": 0,
        "deploy_status": "FAIL" if final == "PRODUCTION_DEPLOY_FAILED" else ("PASS" if attempted else final),
        "sha_status": "FAIL" if final == "POST_DEPLOY_SHA_GATE" else "PASS",
        "smoke_status": "PASS" if final == STATUS_PRODUCTION_PASS else "FAIL",
        "deployment_git_sha": (receipt.get("error") or {}).get("deployment_git_sha"),
    }

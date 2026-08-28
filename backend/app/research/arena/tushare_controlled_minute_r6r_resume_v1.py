"""SCE-A1C2R6R resume semantics. Acquisition only. No returns."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.research.arena.tushare_controlled_minute_r6r_resume_v1_spec import (
    ELIGIBLE_API_REMAINDER,
    FIRST_LIVE_REQUEST_ID,
    LAST_REQUEST_ID,
    PLAN_D_MANIFEST_HASH,
    PLAN_D_REQUESTS,
    Q1_IMPL_HASH,
    Q1_SPEC_HASH,
    Q1_TERMINAL_SKIP,
    Q2_IMPL_HASH,
    Q2_SPEC_HASH,
    QUALITY_CHECKER_VERSION,
    UNRESOLVED_COUNT,
    UNRESOLVED_MISSING_SESSION,
    exception_manifest_hash,
    load_exception_manifest,
    require_valid_spec,
)
from app.research.tushare.cache import ResearchCache

EXPECTED_NO_BAR_STATUSES = frozenset({
    "EXPECTED_TERMINAL_NO_BAR",
    "EXPECTED_PRE_LISTING_NO_BAR",
    "EXPECTED_SUSPENSION_NO_BAR",
    "VERIFIED_WITH_EXPECTED_NO_BAR",
    "OTHER_CONFIRMED_NON_TRADING_NO_BAR",
})
VERIFIED_COMPLETE_STATUSES = frozenset({"COMPLETE", "QUALITY_FLAGGED"})
FAILED_STATUSES = frozenset({"FINAL_FAILURE", "FAILED_FINAL"})
FORBIDDEN_UNRESOLVED_STATUSES = frozenset({
    "COMPLETE",
    "QUALITY_FLAGGED",
    "VERIFIED_WITH_EXPECTED_NO_BAR",
    "EXPECTED_SUSPENSION_NO_BAR",
    "EXPECTED_TERMINAL_NO_BAR",
    "EXPECTED_PRE_LISTING_NO_BAR",
})
FINGERPRINT_IDS = (
    "A1C1B-D-000001",
    "A1C1B-D-002264",
    "A1C1B-D-003502",
    "A1C1B-D-003928",
    "A1C1B-D-004855",
    "A1C1B-D-004854",
)


def frozen_unresolved_rows() -> tuple[dict[str, Any], ...]:
    require_valid_spec()
    payload = load_exception_manifest()
    return tuple(payload["requests"])


def frozen_unresolved_ids() -> frozenset[str]:
    return frozenset(str(row["request_id"]) for row in frozen_unresolved_rows())


def frozen_unresolved_by_id() -> dict[str, dict[str, Any]]:
    return {str(row["request_id"]): row for row in frozen_unresolved_rows()}


def q1_terminal_skip_ids() -> frozenset[str]:
    return frozenset(Q1_TERMINAL_SKIP)


def is_frozen_unresolved(request_id: str) -> bool:
    return request_id in frozen_unresolved_ids()


def unresolved_identity_ok(rec: dict[str, Any]) -> bool:
    row = frozen_unresolved_by_id().get(str(rec.get("request_id") or ""))
    if row is None:
        return False
    return str(rec.get("ts_code") or "") == str(row["ts_code"])


def write_unresolved_ledger(rec: dict[str, Any], root: Path | None) -> dict[str, Any]:
    from app.research.arena.tushare_controlled_minute_acquisition_v1 import _now, write_ledger

    if not unresolved_identity_ok(rec):
        return {
            **rec,
            "status": "HARD_STOP",
            "error_code": "UNRESOLVED_IDENTITY",
            "api_called": False,
            "skipped": True,
            "skip_reason": "FROZEN_UNRESOLVED_IDENTITY_MISMATCH",
        }
    row = frozen_unresolved_by_id()[str(rec["request_id"])]
    payload = {
        **rec,
        "status": UNRESOLVED_MISSING_SESSION,
        "quality_flags": [UNRESOLVED_MISSING_SESSION],
        "quality_checker_version": QUALITY_CHECKER_VERSION,
        "api_called": False,
        "skipped": True,
        "skip_reason": "FROZEN_UNRESOLVED_BJ_EXCEPTION",
        "attempt_count": 0,
        "actual_rows": 0,
        "checksum": "",
        "file_sha": "",
        "exception_manifest_hash": exception_manifest_hash(),
        "unresolved_dates": list(row["dates"]),
        "q2_evidence_reference": load_exception_manifest()["q2_evidence_reference"],
        "completed_at": _now(),
        "verified": False,
    }
    write_ledger(payload, root)
    return payload


def shadow_skip_q1_terminal(rec: dict[str, Any], existing: dict[str, Any] | None) -> dict[str, Any] | None:
    rid = str(rec.get("request_id") or "")
    if rid not in q1_terminal_skip_ids():
        return None
    if not existing:
        return None
    return {
        **existing,
        "skipped": True,
        "skip_reason": "Q1_SHADOW_EXPECTED_TERMINAL_NO_BAR",
        "api_called": False,
        "historical_ledger_rewritten": False,
        "shadow_status": "EXPECTED_TERMINAL_NO_BAR",
    }


def exclusive_bucket(status: str | None) -> str:
    if status == "COMPLETE":
        return "normal"
    if status == "QUALITY_FLAGGED":
        return "flagged"
    if status in EXPECTED_NO_BAR_STATUSES:
        return "expected_no_bar"
    if status == UNRESOLVED_MISSING_SESSION:
        return "unresolved"
    if status == "QUARANTINED":
        return "quarantined"
    if status in FAILED_STATUSES:
        return "failed"
    return "remaining"


def account_plan_d(root: Path | None = None) -> dict[str, Any]:
    from app.research.arena.tushare_controlled_minute_acquisition_v1 import iter_manifest, load_ledger

    require_valid_spec()
    counts: Counter[str] = Counter()
    first_remaining = None
    n = 0
    for rec in iter_manifest(root):
        n += 1
        ledger = load_ledger(rec["request_id"], root)
        status = None if ledger is None else str(ledger.get("status") or "")
        bucket = exclusive_bucket(status)
        counts[bucket] += 1
        if bucket == "remaining" and first_remaining is None:
            first_remaining = rec["request_id"]
    total = int(sum(counts.values()))
    return {
        "plan_d_requests": n,
        "normal": int(counts["normal"]),
        "flagged": int(counts["flagged"]),
        "expected_no_bar": int(counts["expected_no_bar"]),
        "unresolved": int(counts["unresolved"]),
        "quarantined": int(counts["quarantined"]),
        "failed": int(counts["failed"]),
        "remaining": int(counts["remaining"]),
        "next": first_remaining,
        "sum": total,
        "sum_ok": total == n,
        "plan_d_denominator_ok": n == PLAN_D_REQUESTS,
        "unresolved_frozen_count": UNRESOLVED_COUNT,
        "q1_terminal_skip_count": len(Q1_TERMINAL_SKIP),
    }


def first_live_eligible(root: Path | None = None) -> str | None:
    """Next live request. HARD_STOP is never skipped; 011373 stays first until remediated."""
    from app.research.arena.tushare_controlled_minute_acquisition_v1 import (
        iter_manifest,
        load_ledger,
        should_skip,
    )

    skip_status = VERIFIED_COMPLETE_STATUSES | EXPECTED_NO_BAR_STATUSES | {
        "QUARANTINED",
        "FINAL_FAILURE",
        UNRESOLVED_MISSING_SESSION,
    }
    for rec in iter_manifest(root):
        rid = rec["request_id"]
        if should_skip(rec, root)[0]:
            continue
        existing = load_ledger(rid, root)
        if existing and existing.get("status") in skip_status:
            continue
        if is_frozen_unresolved(rid):
            continue
        return rid
    return None


def first_live_eligible_identity_state(root: Path | None = None) -> dict[str, Any]:
    from app.research.arena.tushare_controlled_minute_acquisition_v1 import ledger_path, load_ledger
    from app.research.arena.sce_historical_identity_production_resolver_v1 import (
        first_live_identity_gate,
        load_remediation_authorization,
    )

    rid = first_live_eligible(root)
    existing = load_ledger(rid, root) if rid else None
    return first_live_identity_gate(
        request_id=rid,
        existing=existing,
        ledger_file=ledger_path(rid, root) if rid else None,
        manifest=load_remediation_authorization(root),
    )


def corpus_fingerprint(root: Path | None = None) -> dict[str, str]:
    from app.research.arena.tushare_controlled_minute_acquisition_v1 import ledger_path, parquet_path

    out: dict[str, str] = {}
    for rid in FINGERPRINT_IDS:
        for kind, path in (("ledger", ledger_path(rid, root)), ("parquet", parquet_path(rid, root))):
            key = f"{rid}:{kind}"
            if not path.exists():
                out[key] = "ABSENT"
                continue
            out[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def fingerprints_unchanged(before: dict[str, str], after: dict[str, str]) -> bool:
    return before == after


def _pmset_ac() -> bool:
    try:
        text = subprocess.check_output(["pmset", "-g", "ps"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return False
    return "AC Power" in text


def _caffeinate_ok() -> bool:
    return shutil.which("caffeinate") is not None


def _tmp_partial(root: Path | None) -> list[str]:
    from app.research.arena.tushare_controlled_minute_acquisition_v1 import acquisition_root

    cache = acquisition_root(root)
    hits = []
    for folder in (cache / "parquet", cache / "ledger"):
        if not folder.exists():
            continue
        hits.extend(str(path.name) for path in folder.glob("*.tmp"))
    return hits


def prelive_gates(root: Path | None = None) -> dict[str, Any]:
    from app.research.arena.tushare_controlled_minute_acquisition_v1 import (
        _head,
        _branch,
        canonical_cache_root,
        dry_run_resume,
        free_disk_gb,
        verify_manifest_frozen,
        verify_protected,
    )
    from app.research.arena.tushare_controlled_minute_bulk_runner_v1 import (
        pid_alive,
        read_health,
        stop_requested,
        validate_lock,
    )
    from app.research.arena.tushare_controlled_minute_lifecycle_session_v1_spec import (
        implementation_hash as q1_impl,
        spec_hash as q1_spec,
    )
    from app.research.arena.tushare_controlled_minute_suspension_session_v1_spec import (
        implementation_hash as q2_impl,
        spec_hash as q2_spec,
    )

    require_valid_spec()
    man = verify_manifest_frozen(root)
    prot = verify_protected()
    disk = dry_run_resume(root, write_checkpoint=False)
    account = account_plan_d(root)
    eligible = first_live_eligible(root)
    health = read_health(root)
    lock = validate_lock(root)
    runner_pid = int((health or {}).get("pid") or 0)
    tmp = _tmp_partial(root)
    free = free_disk_gb(canonical_cache_root() if root is None else Path(str(root)))
    ac = _pmset_ac()
    caff = _caffeinate_ok()
    gates = {
        "plan_d_match": man["manifest_match"] and man["manifest_hash"] == PLAN_D_MANIFEST_HASH,
        "hybrid_match": man["hybrid_match"],
        "protected_match": prot["ok"],
        "q1_spec_match": q1_spec() == Q1_SPEC_HASH,
        "q1_impl_match": q1_impl() == Q1_IMPL_HASH,
        "q2_spec_match": q2_spec() == Q2_SPEC_HASH,
        "q2_impl_match": q2_impl() == Q2_IMPL_HASH,
        "exception_hash_ok": bool(exception_manifest_hash()),
        "runner_dead": (not runner_pid) or (not pid_alive(runner_pid)) or str((health or {}).get("status") or "") in {"STOPPED", "HARD_STOP", "REFUSED"},
        "lock_absent": lock.get("state") in {"ABSENT", "STALE_DEAD_PID"},
        "stop_absent": not stop_requested(root),
        "no_tmp_partial": not tmp,
        "free_disk_70": free >= 70.0,
        "ac_power": ac,
        "caffeinate_available": caff,
        "accounting_sum_ok": account["sum_ok"] and account["plan_d_denominator_ok"],
        "resume_eligible_ok": eligible is not None or account["remaining"] == 0,
        "head_ok": __import__("subprocess").run(["git","merge-base","--is-ancestor","97bd52d3d03486aa9b174a25f8b3fabdcf9d2cb6","HEAD"], stdout=__import__("subprocess").DEVNULL, stderr=__import__("subprocess").DEVNULL).returncode == 0,
    }
    failed = [name for name, ok in gates.items() if not ok]
    return {
        "ok": not failed,
        "failed": failed,
        "HEAD": _head(),
        "branch": _branch(),
        "manifest": man,
        "protected_ok": prot["ok"],
        "disk": disk,
        "account": account,
        "first_live_eligible": eligible,
        "lock": lock,
        "health_status": None if health is None else health.get("status"),
        "tmp_partial": tmp,
        "free_gb": free,
        "ac_power": ac,
        "caffeinate_available": caff,
        "exception_manifest_hash": exception_manifest_hash(),
        "exception_path": str(Path(__file__).with_name("tushare_controlled_minute_r6r_unresolved_bj_v1.json")),
        "eligible_api_remainder": ELIGIBLE_API_REMAINDER,
        "last_request_id": LAST_REQUEST_ID,
        "shadow_remaining": account["remaining"],
        "gates": gates,
        "checked_at": datetime.now(UTC).isoformat(),
        "cache": str(ResearchCache.default().root),
    }


def simulate_r6r_action(rec: dict[str, Any], existing: dict[str, Any] | None, *, verified: bool) -> str:
    if verified:
        return "SKIP_VERIFIED"
    q1 = shadow_skip_q1_terminal(rec, existing)
    if q1 is not None:
        return "SKIP_Q1_TERMINAL"
    if existing and existing.get("status") == UNRESOLVED_MISSING_SESSION:
        return "SKIP_UNRESOLVED"
    if is_frozen_unresolved(str(rec.get("request_id") or "")):
        return "WRITE_UNRESOLVED"
    return "DOWNLOAD"

"""Complete duji-daily local dependency inventory, repair, and preflight.

Read-only at preflight. No market vendor access. No research calculations.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from app.research.duji_daily_pipeline.receipt import strip_secrets, utc_now
from app.research.duji_runtime_roots_v1 import census_runtime, research_runtime, website_runtime

MODULE_ID = "DUJI_RUNTIME_DEPENDENCY_V1"
STATUS_BLOCKED = "BLOCKED_RUNTIME_DEPENDENCY"
STATUS_PASS = "PASS"
MANIFEST_REL = Path("tmp/audit/duji_runtime_dependency_manifest.json")

SETUP_MANIFEST_REL = "data/forward_exit_evidence/protocol/setup_manifest.json"
EXPECTED_SETUP_MANIFEST_SHA256 = (
    "df1ae69acccc06987f62018bd8ad6a36227467d7a1bc1428d7363e9521c9b5ae"
)
EXPECTED_SPEC_HASHES = {
    "S9-FORWARD-EXIT-V1-ENTRY": (
        "1f5de83b0ba973ef25dbc0372eabb0628a461d9496701c35a29d15d89a513e3e"
    ),
    "S9-FORWARD-EXIT-V1-H22": (
        "8cd2a7bf1a7f1eb316f4e3fd6f7879609729622910ae7f76e7425886850580c7"
    ),
    "S9-FORWARD-EXIT-V1-H23": (
        "910fdae02b4a501477d2ffa0a1011d3bda60ae91efff6ef531d25ff0225664ea"
    ),
    "S9-FORWARD-EXIT-V1-H24": (
        "139c1bd23604666cbaa74e31d29aaf20e6ea927d86f78a16fbc44bb5b94de364"
    ),
    "S9-FORWARD-EXIT-V1-SIGNAL": (
        "6ec275d8b17d94f1313bc7c99fc5e7b25108168947b744ce18e83e751b925f7f"
    ),
}
EXPECTED_FILE_SHA256 = {
    SETUP_MANIFEST_REL: EXPECTED_SETUP_MANIFEST_SHA256,
    "data/forward_exit_evidence/protocol/S9-FORWARD-EXIT-V1-SIGNAL.json": (
        "57e69260e5984eb7bf26024c54de764ea7c0b035a830b794449d6b989edbebcd"
    ),
    "data/forward_exit_evidence/protocol/S9-FORWARD-EXIT-V1-ENTRY.json": (
        "c03bf3e78239266c7f294adf73ef6c7c5e52098c8707cc634df613c97c67f3a3"
    ),
    "data/forward_exit_evidence/protocol/S9-FORWARD-EXIT-V1-H22.json": (
        "a23afad864c205b28e358c65b0065c1276df5cea246795e2c8a8308425a4a0da"
    ),
    "data/forward_exit_evidence/protocol/S9-FORWARD-EXIT-V1-H23.json": (
        "eb267ec58d94ca179f1e0413359b7527b2681f74526979974d8858d3081845dd"
    ),
    "data/forward_exit_evidence/protocol/S9-FORWARD-EXIT-V1-H24.json": (
        "ef96a0912e4813e2e5e3d195617aee6a7583ae36598c218bd2f369593a0c5add"
    ),
    "data/forward_exit_evidence/protocol/report.md": (
        "fd21a01b242d2ec6e88ffd49008378b36282ee4d27be4107764d17f2bf9fb23b"
    ),
    "data/forward_exit_evidence/audits/pre_protocol_forward_era.json": (
        "481f09e06415cf3c57102d335032374fdf40b6965da82a09e514f6ae571ba7b7"
    ),
    "data/research/double_stock_continuous_discovery_v1/prospective_v1/protocol.json": (
        "3fcd612ebc151aba33a2775ef5d76a871c3c37a8057c8a673dc9ddb716938b88"
    ),
    "backend/tests/research/test_s9_forward_oos_v1.py": (
        "f82f67b3f0e939455a25a3dc6becbc68832a8098665a6e01a1f3d6e312664c95"
    ),
    "data/research/buy_timing_v1/eligible_events_v1.jsonl": (
        "d4a49fd8a0a5b9e67b262fdc5e27c849fd4f8da799e85b01a140c86cca637a6b"
    ),
    "backend/app/research/duji_strength_evidence_contract_v1/__init__.py": (
        "f3a417ae9f9f57e19862dbe0b63838ad8dcdb110e954ef652aff6fe17c086ab3"
    ),
    "backend/app/research/duji_strength_evidence_contract_v1/constants.py": (
        "87b6bf098a0433b536aac94d828393bcbdfea8465ddc30c4eb19d85c46e34252"
    ),
    "backend/app/research/duji_strength_evidence_contract_v1/contract.py": (
        "5a7549e6c9aeea59e2d7f4c3095c83cc53978f5ffa24980a5d7f3452c9351a3b"
    ),
    "backend/app/research/duji_strength_evidence_contract_v1/display_attach.py": (
        "2509f3ad1086c329454ee09fbd606b439caaf9383bb458e626897b3e258d6d3e"
    ),
    "backend/app/research/duji_strength_evidence_contract_v1/errors.py": (
        "9101b6de5b95590f27a459330904ebf0d46a5e4c9ab0b71993f1334406c4a3d7"
    ),
    "backend/app/research/duji_strength_evidence_contract_v1/identity.py": (
        "f849a5e5271370d731a38bc610ee8238d72c8a9eeeedaad4188a4908213fe269"
    ),
    "backend/app/research/duji_strength_evidence_contract_v1/paths.py": (
        "4b3b46c7e220fa8203852e6683dc6ea50aa3855d1ae6031da8917ab586d56ccc"
    ),
    "backend/app/research/duji_strength_evidence_contract_v1/persist.py": (
        "ca670c94f33bfa2a893460552641554b66dfbac4d0349843ad52d4549e39946e"
    ),
    "backend/app/research/duji_strength_evidence_contract_v1/replay.py": (
        "60f73a3639d48f7d938d4c14c042bfff9d0a05f109f8192ce613c6c845754266"
    ),
    "backend/app/research/duji_strength_evidence_contract_v1/strength_incident_20260930.json": (
        "c72d7337ec5f16dfeeb03a8fd5c369cb4d6426ec90dc4f76b5b88360c8e15891"
    ),
}
OOS_TESTS_REL = "backend/tests/research/test_s9_forward_oos_v1.py"
ELIGIBLE_EVENTS_REL = "data/research/buy_timing_v1/eligible_events_v1.jsonl"
EXPECTED_ELIGIBLE_EVENTS_SHA256 = (
    "d4a49fd8a0a5b9e67b262fdc5e27c849fd4f8da799e85b01a140c86cca637a6b"
)
EXPECTED_ELIGIBLE_EVENTS_N = 28140
STRENGTH_PARENT_PROTOCOL_REL = (
    "backend/app/research/s9_signal_strength_v1/s9_signal_strength_v1_protocol.json"
)
KIND_UNTRACKED_FROZEN_PROTECTED = "UNTRACKED_FROZEN_PROTECTED_ARTIFACT"
KIND_PRODUCTION_RESEARCH_REFERENCE = "PRODUCTION_RESEARCH_REFERENCE_ARTIFACT"
IDENTITY_KINDS = frozenset({"IMMUTABLE_FILE", KIND_UNTRACKED_FROZEN_PROTECTED})
STRENGTH_REFERENCE_ID = "eligible_events"
STATUS_BLOCKED_STRENGTH_REFERENCE = "BLOCKED_STRENGTH_REFERENCE"
FROZEN_STRENGTH_PROTOCOL = "S9_SIGNAL_STRENGTH_ABSOLUTE_SCALE_V1"
FROZEN_STRENGTH_METHOD = "PAST_ONLY_EXPANDING_PERCENTILE_EQUAL_WEIGHT_V1"

DEFAULT_RESEARCH_SOURCE = Path("/Users/user/Desktop/a-stock-strategy-arena")
DEFAULT_WEBSITE_SOURCE = Path("/Users/user/Desktop/duji-release-20260923-final-ui-freeze-v1")
DEFAULT_CENSUS_SOURCE = Path("/Users/user/Desktop/a-share-double-census-v1")

# Production-critical local files/dirs outside tracked Python source.
DEPENDENCIES: tuple[dict[str, str], ...] = (
    {"id": "daily_launcher", "tree": "research", "rel": "scripts/duji_daily.sh", "kind": "IMMUTABLE_FILE", "stage": "ALL"},
    {"id": "auto_launcher", "tree": "research", "rel": "scripts/duji_auto_daily.sh", "kind": "IMMUTABLE_FILE", "stage": "AUTO"},
    {"id": "venv_python", "tree": "research", "rel": "backend/.venv/bin/python", "kind": "GENERATED_BIN", "stage": "ALL"},
    {"id": "research_git_head", "tree": "research", "rel": ".git/HEAD", "kind": "MUTABLE_FILE", "stage": "PERF"},
    {"id": "trade_cal", "tree": "research", "rel": "data/forward_evidence/raw/trade_cal.parquet", "kind": "MUTABLE_FILE", "stage": "CALENDAR"},
    {"id": "fe_vault", "tree": "research", "rel": "data/forward_evidence", "kind": "REQUIRED_DIR", "stage": "FE"},
    {"id": "fe_events", "tree": "research", "rel": "data/forward_evidence/events", "kind": "REQUIRED_DIR", "stage": "FE"},
    {"id": "fe_sessions", "tree": "research", "rel": "data/forward_evidence/sessions", "kind": "REQUIRED_DIR", "stage": "FE"},
    {"id": "fe_reports", "tree": "research", "rel": "data/forward_evidence/daily_reports", "kind": "REQUIRED_DIR", "stage": "FE"},
    {"id": "setup_manifest", "tree": "research", "rel": SETUP_MANIFEST_REL, "kind": "IMMUTABLE_FILE", "stage": "FORWARD_EXIT"},
    {"id": "exit_spec_signal", "tree": "research", "rel": "data/forward_exit_evidence/protocol/S9-FORWARD-EXIT-V1-SIGNAL.json", "kind": "IMMUTABLE_FILE", "stage": "FORWARD_EXIT"},
    {"id": "exit_spec_entry", "tree": "research", "rel": "data/forward_exit_evidence/protocol/S9-FORWARD-EXIT-V1-ENTRY.json", "kind": "IMMUTABLE_FILE", "stage": "FORWARD_EXIT"},
    {"id": "exit_spec_h22", "tree": "research", "rel": "data/forward_exit_evidence/protocol/S9-FORWARD-EXIT-V1-H22.json", "kind": "IMMUTABLE_FILE", "stage": "FORWARD_EXIT"},
    {"id": "exit_spec_h23", "tree": "research", "rel": "data/forward_exit_evidence/protocol/S9-FORWARD-EXIT-V1-H23.json", "kind": "IMMUTABLE_FILE", "stage": "FORWARD_EXIT"},
    {"id": "exit_spec_h24", "tree": "research", "rel": "data/forward_exit_evidence/protocol/S9-FORWARD-EXIT-V1-H24.json", "kind": "IMMUTABLE_FILE", "stage": "FORWARD_EXIT"},
    {"id": "exit_protocol_report", "tree": "research", "rel": "data/forward_exit_evidence/protocol/report.md", "kind": "IMMUTABLE_FILE", "stage": "FORWARD_EXIT"},
    {"id": "exit_pre_protocol_audit", "tree": "research", "rel": "data/forward_exit_evidence/audits/pre_protocol_forward_era.json", "kind": "IMMUTABLE_FILE", "stage": "FORWARD_EXIT"},
    {"id": "exit_code_spec_signal", "tree": "research", "rel": "backend/app/research/forward_exit_evidence/specs/S9-FORWARD-EXIT-V1-SIGNAL.json", "kind": "IMMUTABLE_FILE", "stage": "FORWARD_EXIT"},
    {
        "id": "oos_tests",
        "tree": "research",
        "rel": OOS_TESTS_REL,
        "kind": KIND_UNTRACKED_FROZEN_PROTECTED,
        "stage": "FE",
        "production_class": KIND_UNTRACKED_FROZEN_PROTECTED,
    },
    {
        "id": STRENGTH_REFERENCE_ID,
        "tree": "research",
        "rel": ELIGIBLE_EVENTS_REL,
        "kind": KIND_PRODUCTION_RESEARCH_REFERENCE,
        "stage": "STRENGTH_REFERENCE_PREFLIGHT",
        "production_class": KIND_PRODUCTION_RESEARCH_REFERENCE,
    },
    {"id": "strength_contract_init", "tree": "research", "rel": "backend/app/research/duji_strength_evidence_contract_v1/__init__.py", "kind": "IMMUTABLE_FILE", "stage": "STRENGTH_EVIDENCE_CONTRACT"},
    {"id": "strength_contract_constants", "tree": "research", "rel": "backend/app/research/duji_strength_evidence_contract_v1/constants.py", "kind": "IMMUTABLE_FILE", "stage": "STRENGTH_EVIDENCE_CONTRACT"},
    {"id": "strength_contract_py", "tree": "research", "rel": "backend/app/research/duji_strength_evidence_contract_v1/contract.py", "kind": "IMMUTABLE_FILE", "stage": "STRENGTH_EVIDENCE_CONTRACT"},
    {"id": "strength_contract_display", "tree": "research", "rel": "backend/app/research/duji_strength_evidence_contract_v1/display_attach.py", "kind": "IMMUTABLE_FILE", "stage": "STRENGTH_EVIDENCE_CONTRACT"},
    {"id": "strength_contract_errors", "tree": "research", "rel": "backend/app/research/duji_strength_evidence_contract_v1/errors.py", "kind": "IMMUTABLE_FILE", "stage": "STRENGTH_EVIDENCE_CONTRACT"},
    {"id": "strength_contract_identity", "tree": "research", "rel": "backend/app/research/duji_strength_evidence_contract_v1/identity.py", "kind": "IMMUTABLE_FILE", "stage": "STRENGTH_EVIDENCE_CONTRACT"},
    {"id": "strength_contract_paths", "tree": "research", "rel": "backend/app/research/duji_strength_evidence_contract_v1/paths.py", "kind": "IMMUTABLE_FILE", "stage": "STRENGTH_EVIDENCE_CONTRACT"},
    {"id": "strength_contract_persist", "tree": "research", "rel": "backend/app/research/duji_strength_evidence_contract_v1/persist.py", "kind": "IMMUTABLE_FILE", "stage": "STRENGTH_EVIDENCE_CONTRACT"},
    {"id": "strength_contract_replay", "tree": "research", "rel": "backend/app/research/duji_strength_evidence_contract_v1/replay.py", "kind": "IMMUTABLE_FILE", "stage": "STRENGTH_EVIDENCE_CONTRACT"},
    {"id": "strength_contract_incident", "tree": "research", "rel": "backend/app/research/duji_strength_evidence_contract_v1/strength_incident_20260930.json", "kind": "IMMUTABLE_FILE", "stage": "STRENGTH_EVIDENCE_CONTRACT"},
    {"id": "perf_evidence", "tree": "research", "rel": "data/performance_evidence", "kind": "REQUIRED_DIR", "stage": "PERF"},
    {"id": "tushare_raw", "tree": "research", "rel": "data/research/tushare/raw", "kind": "REQUIRED_DIR", "stage": "MARKET_PROBE"},
    {"id": "a20_ledger", "tree": "research", "rel": "data/research/duji_a20_a40_forward_live_v1/forward_ledger.jsonl", "kind": "MUTABLE_FILE", "stage": "A20_A40"},
    {"id": "prospective_protocol", "tree": "research", "rel": "data/research/double_stock_continuous_discovery_v1/prospective_v1/protocol.json", "kind": "IMMUTABLE_FILE", "stage": "PROSPECTIVE"},
    {"id": "prospective_protocol_sha", "tree": "research", "rel": "data/research/double_stock_continuous_discovery_v1/prospective_v1/protocol.sha256", "kind": "IMMUTABLE_FILE", "stage": "PROSPECTIVE"},
    {"id": "prospective_ledger", "tree": "research", "rel": "data/research/double_stock_continuous_discovery_v1/prospective_v1/forward_ledger.jsonl", "kind": "MUTABLE_FILE", "stage": "PROSPECTIVE"},
    {"id": "prospective_state", "tree": "research", "rel": "data/research/double_stock_continuous_discovery_v1/prospective_v1/state.json", "kind": "MUTABLE_FILE", "stage": "PROSPECTIVE"},
    {"id": "auto_markers", "tree": "research", "rel": "tmp/audit/duji_auto_daily/markers", "kind": "REQUIRED_DIR", "stage": "AUTO"},
    {"id": "website_git_head", "tree": "website", "rel": ".git/HEAD", "kind": "MUTABLE_FILE", "stage": "WEBSITE"},
    {"id": "vercel_project", "tree": "website", "rel": ".vercel/project.json", "kind": "IMMUTABLE_FILE", "stage": "AUTH_PREFLIGHT"},
    {"id": "public_latest", "tree": "website", "rel": "data/duji_public/v1/latest.json", "kind": "MUTABLE_FILE", "stage": "PUBLISHER"},
    {"id": "double_trend_latest", "tree": "website", "rel": "data/duji_double_trend/v1/latest.json", "kind": "MUTABLE_FILE", "stage": "DOUBLE_TREND_PUBLICATION"},
    {"id": "anti_rollback", "tree": "website", "rel": "pipeline/production_anti_rollback.py", "kind": "IMMUTABLE_FILE", "stage": "UNIFIED_B1_ANTI_ROLLBACK"},
    {"id": "ingest_script", "tree": "website", "rel": "pipeline/ingest_accepted_publish.py", "kind": "IMMUTABLE_FILE", "stage": "INGEST"},
    {"id": "smoke_script", "tree": "website", "rel": "pipeline/smoke.py", "kind": "IMMUTABLE_FILE", "stage": "LIVE_SMOKE"},
    {"id": "deploy_script", "tree": "website", "rel": "scripts/duji_production_deploy.sh", "kind": "IMMUTABLE_FILE", "stage": "PRODUCTION_DEPLOY"},
    {"id": "website_semantics_test", "tree": "website", "rel": "tests/test_today_history_semantics_v1.py", "kind": "IMMUTABLE_FILE", "stage": "WEBSITE"},
    {"id": "census_bridge", "tree": "census", "rel": "scripts/run_duji_a20_a40_live_data_bridge_v1.py", "kind": "IMMUTABLE_FILE", "stage": "A20_A40"},
    {"id": "bse_listing", "tree": "census", "rel": "research/double_stock/census_v1/audits/bse_listing_date_authority.csv", "kind": "IMMUTABLE_FILE", "stage": "A20_A40"},
    {"id": "a20_live_report", "tree": "census", "rel": "research/double_stock/census_v1/duji_a20_a40_trend_live_2026_v1/live_selection_report.csv", "kind": "IMMUTABLE_FILE", "stage": "A20_A40"},
)

WEBSITE_VERCEL_SHA256 = "1abfca2424a43e2c1f8fcba7f59dc0eb57511c4e5cd69c1472f46a1e7ea2fda3"

_SECRET_FRAGMENTS = ("token", "secret", "password", "credential", "authorization")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _roots(
    *,
    repo: Path | None = None,
    website: Path | None = None,
    census: Path | None = None,
) -> dict[str, Path]:
    return {
        "research": Path(repo or research_runtime()).expanduser().resolve(),
        "website": Path(website or website_runtime()).expanduser().resolve(),
        "census": Path(census or census_runtime()).expanduser().resolve(),
    }


def _source_roots(
    *,
    research_source: Path | None = None,
    website_source: Path | None = None,
    census_source: Path | None = None,
) -> dict[str, Path]:
    return {
        "research": Path(research_source or DEFAULT_RESEARCH_SOURCE).expanduser().resolve(),
        "website": Path(website_source or DEFAULT_WEBSITE_SOURCE).expanduser().resolve(),
        "census": Path(census_source or DEFAULT_CENSUS_SOURCE).expanduser().resolve(),
    }


def classify_git(repo: Path, rel: str) -> str:
    import subprocess

    tracked = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "--error-unmatch", rel],
        capture_output=True,
    )
    if tracked.returncode == 0:
        return "TRACKED"
    ignored = subprocess.run(
        ["git", "-C", str(repo), "check-ignore", "-q", rel],
        capture_output=True,
    )
    if ignored.returncode == 0:
        return "GITIGNORED"
    path = repo / rel
    if not path.exists():
        return "ABSENT"
    return "UNTRACKED"


def _row(
    spec: dict[str, str],
    *,
    source_root: Path,
    runtime_root: Path,
) -> dict[str, Any]:
    rel = spec["rel"]
    source = source_root / rel
    runtime = runtime_root / rel
    source_exists = source.exists()
    runtime_exists = runtime.exists()
    source_hash = sha256_file(source) if source.is_file() else None
    runtime_hash = sha256_file(runtime) if runtime.is_file() else None
    expected = EXPECTED_FILE_SHA256.get(rel)
    if spec["id"] == "vercel_project":
        expected = WEBSITE_VERCEL_SHA256
    return {
        "id": spec["id"],
        "tree": spec["tree"],
        "rel": rel,
        "source_path": str(source),
        "runtime_path": str(runtime),
        "source_exists": source_exists,
        "runtime_exists": runtime_exists,
        "type": spec["kind"],
        "production_class": spec.get("production_class") or spec["kind"],
        "source_class": spec.get("production_class")
        or (classify_git(source_root, rel) if source_root.is_dir() else "UNKNOWN"),
        "runtime_class": spec.get("production_class")
        or (classify_git(runtime_root, rel) if runtime_root.is_dir() else "UNKNOWN"),
        "source_sha256": source_hash,
        "runtime_sha256": runtime_hash,
        "expected_sha256": expected,
        "byte_match": bool(source_hash and runtime_hash and source_hash == runtime_hash),
        "required_by_stage": spec["stage"],
    }


def inventory(
    *,
    repo: Path | None = None,
    website: Path | None = None,
    census: Path | None = None,
    research_source: Path | None = None,
    website_source: Path | None = None,
    census_source: Path | None = None,
) -> dict[str, Any]:
    runtime = _roots(repo=repo, website=website, census=census)
    source = _source_roots(
        research_source=research_source,
        website_source=website_source,
        census_source=census_source,
    )
    rows = [
        _row(spec, source_root=source[spec["tree"]], runtime_root=runtime[spec["tree"]])
        for spec in DEPENDENCIES
    ]
    missing = [row for row in rows if not row["runtime_exists"]]
    return strip_secrets(
        {
            "schema": "duji_runtime_dependency_manifest.v1",
            "module_id": MODULE_ID,
            "generated_at": utc_now(),
            "runtime_roots": {key: str(path) for key, path in runtime.items()},
            "source_roots": {key: str(path) for key, path in source.items()},
            "dependencies": rows,
            "total": len(rows),
            "missing_runtime": [row["id"] for row in missing],
            "missing_count": len(missing),
        }
    )


def setup_manifest_references(manifest: dict[str, Any], *, protocol_dir: Path) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    spec_ids = list(manifest.get("SPEC_IDS") or [])
    hashes = dict(manifest.get("SPEC_HASHES") or {})
    for spec_id in spec_ids:
        dest = protocol_dir / f"{spec_id}.json"
        payload = json.loads(dest.read_text(encoding="utf-8")) if dest.is_file() else {}
        refs.append(
            {
                "spec_id": spec_id,
                "path": str(dest),
                "exists": dest.is_file(),
                "expected_spec_hash": hashes.get(spec_id) or EXPECTED_SPEC_HASHES.get(spec_id),
                "file_spec_hash": payload.get("spec_hash"),
            }
        )
    return refs


def _identity_ok(row: dict[str, Any]) -> bool:
    if row["type"] not in IDENTITY_KINDS:
        return True
    expected = row.get("expected_sha256")
    runtime_hash = row.get("runtime_sha256")
    if expected and runtime_hash:
        return expected == runtime_hash
    return True


def frozen_protected_artifacts(repo: Path) -> list[dict[str, Any]]:
    """Authoritative protected_manifest.json contract. Git tracking is ignored."""
    from app.research.autonomous.manifest import load_manifest

    spec = load_manifest()
    rows: list[dict[str, Any]] = []
    for item in spec["artifacts"]:
        rel = str(item["path"])
        dest = repo / rel
        current = sha256_file(dest) if dest.is_file() else None
        production_class = (
            KIND_UNTRACKED_FROZEN_PROTECTED if item.get("id") == "oos_tests" else "PROTECTED_MANIFEST_ARTIFACT"
        )
        rows.append(
            {
                "id": item.get("id"),
                "rel": rel,
                "runtime_path": str(dest),
                "exists": dest.is_file(),
                "expected_sha256": item.get("sha256"),
                "runtime_sha256": current,
                "match": bool(current and current == item.get("sha256")),
                "production_class": production_class,
            }
        )
    return rows


def run_runtime_dependency_preflight(
    *,
    repo: Path | None = None,
    website: Path | None = None,
    census: Path | None = None,
) -> dict[str, Any]:
    """Read-only filesystem contract. No Tushare/vendor/deploy."""
    snap = inventory(repo=repo, website=website, census=census)
    missing = [
        row
        for row in snap["dependencies"]
        if not row["runtime_exists"] and row["id"] != STRENGTH_REFERENCE_ID
    ]
    identity_fail = [
        row
        for row in snap["dependencies"]
        if row["type"] in IDENTITY_KINDS
        and row["id"] != STRENGTH_REFERENCE_ID
        and row["runtime_exists"]
        and not _identity_ok(row)
    ]
    roots = _roots(repo=repo, website=website, census=census)
    protected = frozen_protected_artifacts(roots["research"])
    protected_missing = [row["id"] for row in protected if not row["exists"]]
    protected_mismatch = [row["id"] for row in protected if row["exists"] and not row["match"]]
    setup = roots["research"] / SETUP_MANIFEST_REL
    refs: list[dict[str, Any]] = []
    dangling: list[str] = []
    if setup.is_file():
        body = json.loads(setup.read_text(encoding="utf-8"))
        refs = setup_manifest_references(body, protocol_dir=setup.parent)
        dangling = [item["spec_id"] for item in refs if not item["exists"]]
        hash_mismatch = [
            item["spec_id"]
            for item in refs
            if item["exists"]
            and item.get("expected_spec_hash")
            and item.get("file_spec_hash") != item.get("expected_spec_hash")
        ]
    else:
        hash_mismatch = []
    from app.research.duji_local_daily_entry_v1.constants import STAGE_ORDER

    if "STRENGTH_EVIDENCE_CONTRACT" not in STAGE_ORDER:
        identity_fail.append({"id": "strength_evidence_contract_stage"})
    desktop = [
        row["runtime_path"]
        for row in snap["dependencies"]
        if "Desktop" in str(row["runtime_path"])
    ]
    blocked = bool(
        missing or identity_fail or dangling or hash_mismatch or protected_missing or protected_mismatch
    )
    receipt = {
        "schema": "duji_runtime_dependency_preflight.v1",
        "module_id": MODULE_ID,
        "generated_at": utc_now(),
        "final_status": STATUS_BLOCKED if blocked else STATUS_PASS,
        "setup_manifest_exists": setup.is_file(),
        "setup_manifest_sha256": sha256_file(setup) if setup.is_file() else None,
        "setup_manifest_byte_match": (
            sha256_file(setup) == EXPECTED_SETUP_MANIFEST_SHA256 if setup.is_file() else False
        ),
        "forward_exit_references_complete": bool(setup.is_file() and not dangling and not hash_mismatch),
        "missing": [row["id"] for row in missing],
        "identity_failures": [row["id"] for row in identity_fail],
        "dangling_references": dangling,
        "spec_hash_mismatches": hash_mismatch,
        "desktop_runtime_paths": desktop,
        "protected_missing": protected_missing,
        "protected_mismatch": protected_mismatch,
        "protected_match_count": sum(1 for row in protected if row["match"]),
        "protected_object_count": len(protected),
        "checked": len(snap["dependencies"]),
        "vendor_accessed": False,
        "mutated": False,
    }
    if blocked:
        receipt["failed_gate"] = "RUNTIME_DEPENDENCY_PREFLIGHT"
        receipt["stop_reason"] = STATUS_BLOCKED
    return strip_secrets(receipt)


def _count_jsonl_rows(path: Path) -> int:
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def run_strength_reference_preflight(*, repo: Path | None = None) -> dict[str, Any]:
    """Read-only Strength reference gate. No market. No FE write. No scoring."""
    from app.research.s9_signal_strength_absolute_scale_v1.constants import (
        PARENT_UNIVERSE_N,
        PROTOCOL,
    )
    from app.research.s9_signal_strength_absolute_scale_v1.display import METHOD

    root = Path(repo or research_runtime()).expanduser().resolve()
    dest = root / ELIGIBLE_EVENTS_REL
    proto_path = root / STRENGTH_PARENT_PROTOCOL_REL
    exists = dest.is_file()
    digest = sha256_file(dest) if exists else None
    row_count = _count_jsonl_rows(dest) if exists else None
    proto_sha = None
    proto_n = None
    if proto_path.is_file():
        body = json.loads(proto_path.read_text(encoding="utf-8"))
        universe = body.get("universe") or {}
        proto_sha = universe.get("s9_source_sha256")
        proto_n = universe.get("s9_count")
    protocol_ok = (
        PROTOCOL == FROZEN_STRENGTH_PROTOCOL
        and METHOD == FROZEN_STRENGTH_METHOD
        and proto_sha == EXPECTED_ELIGIBLE_EVENTS_SHA256
        and int(proto_n or 0) == EXPECTED_ELIGIBLE_EVENTS_N
        and PARENT_UNIVERSE_N == EXPECTED_ELIGIBLE_EVENTS_N
    )
    identity_ok = bool(
        exists
        and digest == EXPECTED_ELIGIBLE_EVENTS_SHA256
        and row_count == EXPECTED_ELIGIBLE_EVENTS_N
        and protocol_ok
    )
    receipt = {
        "schema": "duji_strength_reference_preflight.v1",
        "module_id": MODULE_ID,
        "generated_at": utc_now(),
        "production_class": KIND_PRODUCTION_RESEARCH_REFERENCE,
        "rel": ELIGIBLE_EVENTS_REL,
        "runtime_path": str(dest),
        "exists": exists,
        "runtime_sha256": digest,
        "expected_sha256": EXPECTED_ELIGIBLE_EVENTS_SHA256,
        "row_count": row_count,
        "expected_row_count": EXPECTED_ELIGIBLE_EVENTS_N,
        "protocol": PROTOCOL,
        "method": METHOD,
        "parent_protocol_sha256": proto_sha,
        "protocol_identity_valid": protocol_ok,
        "byte_match": bool(digest and digest == EXPECTED_ELIGIBLE_EVENTS_SHA256),
        "final_status": STATUS_PASS if identity_ok else STATUS_BLOCKED_STRENGTH_REFERENCE,
        "vendor_accessed": False,
        "mutated": False,
    }
    if not identity_ok:
        receipt["failed_gate"] = "STRENGTH_REFERENCE_PREFLIGHT"
        receipt["stop_reason"] = STATUS_BLOCKED_STRENGTH_REFERENCE
    return strip_secrets(receipt)


def repair_missing_dependencies(
    *,
    repo: Path | None = None,
    website: Path | None = None,
    census: Path | None = None,
    research_source: Path | None = None,
    website_source: Path | None = None,
    census_source: Path | None = None,
) -> dict[str, Any]:
    snap = inventory(
        repo=repo,
        website=website,
        census=census,
        research_source=research_source,
        website_source=website_source,
        census_source=census_source,
    )
    repaired: list[str] = []
    skipped: list[dict[str, str]] = []
    ambiguous: list[dict[str, str]] = []
    for row in snap["dependencies"]:
        if row["runtime_exists"]:
            if (
                row["type"] == "IMMUTABLE_FILE"
                and row["source_exists"]
                and row["source_sha256"]
                and row["runtime_sha256"]
                and row["source_sha256"] != row["runtime_sha256"]
                and row.get("expected_sha256")
                and row["runtime_sha256"] != row["expected_sha256"]
            ):
                ambiguous.append(
                    {
                        "id": row["id"],
                        "reason": "immutable_source_runtime_hash_mismatch",
                    }
                )
            continue
        if not row["source_exists"]:
            skipped.append({"id": row["id"], "reason": "source_absent"})
            continue
        source = Path(row["source_path"])
        dest = Path(row["runtime_path"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(source, dest)
        repaired.append(row["id"])
    after = inventory(
        repo=repo,
        website=website,
        census=census,
        research_source=research_source,
        website_source=website_source,
        census_source=census_source,
    )
    return strip_secrets(
        {
            "schema": "duji_runtime_dependency_repair.v1",
            "repaired": repaired,
            "repaired_count": len(repaired),
            "skipped": skipped,
            "ambiguous": ambiguous,
            "missing_after": after["missing_runtime"],
            "missing_after_count": after["missing_count"],
            "inventory": after,
        }
    )


def write_dependency_manifest(payload: dict[str, Any], *, repo: Path | None = None) -> Path:
    root = Path(repo or research_runtime())
    dest = root / MANIFEST_REL
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dest


def walk_orchestration_boundaries(
    *,
    repo: Path | None = None,
    website: Path | None = None,
    census: Path | None = None,
) -> dict[str, Any]:
    """No-mutation stage-boundary walk. No vendor, no deploy, no FE write."""
    preflight = run_runtime_dependency_preflight(repo=repo, website=website, census=census)
    roots = _roots(repo=repo, website=website, census=census)
    stages = [
        ("RUNTIME_DEPENDENCY_PREFLIGHT", preflight.get("final_status") == STATUS_PASS),
        ("CALENDAR", (roots["research"] / "data/forward_evidence/raw/trade_cal.parquet").is_file()),
        ("MARKET_ADAPTER", (roots["research"] / "data/research/tushare/raw").is_dir()),
        ("FE", (roots["research"] / "data/forward_evidence").is_dir()),
        ("PROTECTED_OOS_TESTS", (roots["research"] / OOS_TESTS_REL).is_file()),
        (
            "STRENGTH_REFERENCE_PREFLIGHT",
            run_strength_reference_preflight(repo=roots["research"]).get("final_status") == STATUS_PASS,
        ),
        (
            "STRENGTH_EVIDENCE_CONTRACT",
            (roots["research"] / "backend/app/research/duji_strength_evidence_contract_v1/contract.py").is_file(),
        ),
        ("PERF", (roots["research"] / "data/performance_evidence").is_dir()),
        ("FORWARD_EXIT", (roots["research"] / SETUP_MANIFEST_REL).is_file()),
        ("A20_A40", (roots["census"] / "scripts/run_duji_a20_a40_live_data_bridge_v1.py").is_file()),
        (
            "PROSPECTIVE",
            (
                roots["research"]
                / "data/research/double_stock_continuous_discovery_v1/prospective_v1/protocol.json"
            ).is_file(),
        ),
        ("PUBLICATION", (roots["website"] / "data/duji_public/v1/latest.json").is_file()),
        ("WEBSITE_RELEASE", (roots["website"] / "pipeline/ingest_accepted_publish.py").is_file()),
        ("AUTH", (roots["website"] / ".vercel/project.json").is_file()),
        ("DEPLOY_ADAPTER", (roots["website"] / "scripts/duji_production_deploy.sh").is_file()),
        ("POST_DEPLOY_ADAPTER", (roots["website"] / "pipeline/smoke.py").is_file()),
    ]
    desktop = [
        str(path)
        for path in roots.values()
        if "Desktop" in str(path)
    ]
    ok = preflight.get("final_status") == STATUS_PASS and all(flag for _name, flag in stages)
    return strip_secrets(
        {
            "schema": "duji_runtime_dependency_walk.v1",
            "final_status": STATUS_PASS if ok else STATUS_BLOCKED,
            "stages": [{"name": name, "present": flag} for name, flag in stages],
            "desktop_roots": desktop,
            "vendor_accessed": False,
            "deploy_attempted": False,
            "mutated": False,
            "preflight": preflight,
        }
    )


def production_desktop_path_dependencies(
    *,
    repo: Path | None = None,
    website: Path | None = None,
    census: Path | None = None,
) -> list[str]:
    snap = inventory(repo=repo, website=website, census=census)
    hits = [
        row["runtime_path"]
        for row in snap["dependencies"]
        if "Desktop" in str(row["runtime_path"])
    ]
    for value in snap["runtime_roots"].values():
        if "Desktop" in str(value):
            hits.append(str(value))
    return sorted(set(hits))


def contains_secret(payload: Any) -> bool:
    blob = json.dumps(payload, default=str).lower()
    return any(fragment in blob for fragment in _SECRET_FRAGMENTS if fragment != "authorization")


def fingerprint_paths(paths: list[Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    for path in paths:
        if path.is_file():
            out[str(path)] = sha256_file(path)
    return out

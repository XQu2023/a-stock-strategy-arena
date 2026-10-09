"""python -m app.research.duji_local_daily_entry_v1"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.research.duji_runtime_roots_v1 import apply_runtime_roots

apply_runtime_roots()

from app.research.duji_local_daily_entry_v1.orchestrator import run_local_daily
from app.research.forward_evidence.paths import repo_root


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DUJI official daily entry. Thin orchestrator.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--website-root", default=None)
    parser.add_argument("--log-dir", default=None)
    parser.add_argument(
        "--resume-auto-failure",
        default=None,
        metavar="YYYY-MM-DD",
        help="Human-only recovery of a FAILED auto marker. Not used by launchd.",
    )
    parser.add_argument("--tushare-preflight", action="store_true", help="Credential preflight only. No daily.")
    parser.add_argument(
        "--runtime-dependency-preflight",
        action="store_true",
        help="Filesystem dependency preflight only. No market. No daily.",
    )
    parser.add_argument(
        "--dependency-walk",
        action="store_true",
        help="No-mutation stage-boundary walk. No market. No deploy.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.status:
        from app.research.duji_auto_daily_v1.status import format_status

        print(format_status(repo_root()), flush=True)
        return 0
    if args.runtime_dependency_preflight:
        from app.research.duji_runtime_dependency_v1 import run_runtime_dependency_preflight

        dep = run_runtime_dependency_preflight()
        print(
            "RUNTIME_DEPENDENCY_PREFLIGHT  "
            f"{dep.get('final_status')}\n"
            "SETUP_MANIFEST_EXISTS         "
            f"{dep.get('setup_manifest_exists')}\n"
            "FORWARD_EXIT_REFS_COMPLETE    "
            f"{dep.get('forward_exit_references_complete')}\n"
            f"FINAL_STATUS                 {dep.get('final_status')}",
            flush=True,
        )
        return 0 if dep.get("final_status") != "BLOCKED_RUNTIME_DEPENDENCY" else 2
    if args.dependency_walk:
        from app.research.duji_runtime_dependency_v1 import walk_orchestration_boundaries

        walk = walk_orchestration_boundaries()
        print(
            "NO_MUTATION_STAGE_WALK  "
            f"{walk.get('final_status')}\n"
            f"FINAL_STATUS           {walk.get('final_status')}",
            flush=True,
        )
        return 0 if walk.get("final_status") != "BLOCKED_RUNTIME_DEPENDENCY" else 2
    if args.tushare_preflight:
        from app.research.duji_tushare_credential_v1 import preflight_tushare_credential

        cred = preflight_tushare_credential(require_vendor=False)
        print(
            "TUSHARE_CREDENTIAL_FOUND   "
            f"{cred.get('tushare_preflight_found')}\n"
            "TUSHARE_CREDENTIAL_SOURCE  "
            f"{cred.get('tushare_preflight_source')}\n"
            "TUSHARE_CREDENTIAL_VALID   "
            f"{cred.get('tushare_preflight_valid')}\n"
            f"FINAL_STATUS              {cred.get('final_status')}",
            flush=True,
        )
        return 0 if cred.get("final_status") != "BLOCKED_TUSHARE_CREDENTIAL" else 2
    website = Path(args.website_root).expanduser() if args.website_root else None
    log_dir = Path(args.log_dir).expanduser() if args.log_dir else None
    receipt = run_local_daily(
        repo=repo_root(),
        website_root=website,
        dry_run=bool(args.dry_run),
        log_dir=log_dir,
        resume_auto_failure=args.resume_auto_failure,
    )
    print(receipt.get("summary") or "", flush=True)
    status = str(receipt.get("final_status") or "")
    if status in {"PRODUCTION_PASS", "DRY_RUN_OK", "MARKET_CLOSED"}:
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

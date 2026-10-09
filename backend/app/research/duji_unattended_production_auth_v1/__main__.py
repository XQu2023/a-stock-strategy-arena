"""python -m app.research.duji_unattended_production_auth_v1"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from app.research.duji_unattended_production_auth_v1.auth_preflight import run_auth_preflight
from app.research.duji_unattended_production_auth_v1.constants import (
    KNOWN_GOOD_RELEASE_SHA,
    KNOWN_GOOD_SESSION,
    MODULE_ID,
    ONE_TIME_HUMAN_ACTION,
)
from app.research.duji_unattended_production_auth_v1.orchestrator import run_unattended_production


def _website_root(explicit: str | None) -> Path | None:
    raw = (
        explicit
        or os.environ.get("DUJI_PRODUCTION_WEBSITE_ROOT")
        or os.environ.get("DUJI_WEBSITE_REPO")
        or ""
    ).strip()
    return Path(raw).expanduser() if raw else None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=MODULE_ID)
    parser.add_argument("--preflight", action="store_true", help="Auth + release gates only. Never deploys.")
    parser.add_argument("--execute-production", action="store_true", help="One Production deploy after all gates.")
    parser.add_argument("--website-root", default=None)
    parser.add_argument("--expected-release-sha", default=None)
    parser.add_argument("--candidate-session", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.execute_production and args.preflight:
        print(json.dumps({"ok": False, "final_status": "AUTH_BLOCKED", "message": "choose one of --preflight or --execute-production"}))
        return 2
    if args.execute_production:
        root = _website_root(args.website_root)
        if root is None:
            print(json.dumps({"ok": False, "final_status": "AUTH_BLOCKED", "message": "website root required"}))
            return 2
        receipt = run_unattended_production(
            website_root=root,
            expected_release_sha=str(args.expected_release_sha or ""),
            candidate_session=str(args.candidate_session or ""),
            execute_production=True,
        )
        print(
            json.dumps(
                {
                    "ok": receipt.get("final_status") == "PRODUCTION_PASS",
                    "module_id": MODULE_ID,
                    "final_status": receipt.get("final_status"),
                    "production_attempted": receipt.get("production_attempted"),
                    "production_changed": receipt.get("production_changed"),
                    "deployment_id": receipt.get("deployment_id"),
                    "auth_status": (receipt.get("auth") or {}).get("auth_status"),
                },
                ensure_ascii=False,
            )
        )
        return 0 if receipt.get("final_status") == "PRODUCTION_PASS" else 2

    auth = run_auth_preflight(require_durable=True)
    payload: dict[str, object] = {
        "ok": auth.get("final_status") == "AUTH_READY_FOR_UNATTENDED_DEPLOY",
        "module_id": MODULE_ID,
        "auth_status": auth.get("auth_status"),
        "auth_identity": auth.get("auth_identity"),
        "auth_storage_model": auth.get("auth_storage_model"),
        "durable": auth.get("durable"),
        "auth_ready_for_unattended_deploy": auth.get("auth_ready_for_unattended_deploy"),
        "one_time_human_action_required": auth.get("one_time_human_action_required"),
        "final_status": auth.get("final_status"),
    }
    root = _website_root(args.website_root)
    expected = args.expected_release_sha or (KNOWN_GOOD_RELEASE_SHA if args.preflight else None)
    session = args.candidate_session or (KNOWN_GOOD_SESSION if args.preflight else None)
    if root is not None and expected and session:
        receipt = run_unattended_production(
            website_root=root,
            expected_release_sha=expected,
            candidate_session=session,
            execute_production=False,
        )
        payload["release_final_status"] = receipt.get("final_status")
        payload["production_attempted"] = receipt.get("production_attempted")
        payload["production_changed"] = receipt.get("production_changed")
        payload["final_status"] = receipt.get("final_status")
        payload["ok"] = receipt.get("final_status") == "AUTH_READY_FOR_UNATTENDED_DEPLOY"
    if payload.get("one_time_human_action_required"):
        payload["one_time_human_action"] = ONE_TIME_HUMAN_ACTION
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if payload.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

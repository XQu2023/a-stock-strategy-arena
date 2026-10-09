"""Final daily Production state machine. One deploy attempt. No auto-retry."""
from __future__ import annotations

import json
import os
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from app.research.duji_daily_pipeline.receipt import strip_secrets
from app.research.duji_unattended_production_auth_v1.auth_preflight import (
    require_unattended_auth,
    run_auth_preflight,
    token_for_child_env,
)
from app.research.duji_unattended_production_auth_v1.constants import (
    AUTO_RETRY,
    LIVE_PRODUCTION_URL,
    MODULE_ID,
    PINNED_CLI,
    VERCEL_ORG_ID,
)
from app.research.duji_unattended_production_auth_v1.errors import AuthBlocked
from app.research.duji_unattended_production_auth_v1.release_gates import (
    assert_clean_root,
    assert_official_deploy_script,
    assert_release_sha,
    assert_vercel_project_link,
    inspect_deployment_sha,
)

DeployFn = Callable[[Path, dict[str, str]], dict[str, Any]]
SmokeFn = Callable[[Path, str, str], dict[str, Any]]
InspectFn = Callable[[str], dict[str, Any]]


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _new_receipt() -> dict[str, Any]:
    return {
        "schema": "duji_unattended_production_auth_receipt.v1",
        "module_id": MODULE_ID,
        "run_id": uuid.uuid4().hex[:12],
        "run_started_at": _utc_now(),
        "pinned_cli": PINNED_CLI,
        "auto_retry": AUTO_RETRY,
        "stages": [],
        "production_attempted": False,
        "production_changed": False,
        "final_status": "RUNNING",
    }


def _stage(receipt: dict[str, Any], name: str, status: str, **extra: Any) -> None:
    receipt.setdefault("stages", []).append(
        strip_secrets({"name": name, "status": status, **extra})
    )


def _public_latest(website_root: Path) -> dict[str, Any]:
    path = website_root / "data" / "duji_public" / "v1" / "latest.json"
    if not path.is_file():
        raise AuthBlocked("LIVE_SMOKE_GATE", "missing public latest.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise AuthBlocked("LIVE_SMOKE_GATE", "latest.json is not an object")
    return payload


def _assert_candidate_session(website_root: Path, candidate_session: str) -> dict[str, Any]:
    latest = _public_latest(website_root)
    as_of = str(latest.get("as_of_session") or latest.get("session_date") or "")
    if as_of != candidate_session:
        raise AuthBlocked(
            "LIVE_SMOKE_GATE",
            "candidate session does not match accepted latest",
            candidate_session=candidate_session,
            latest_session=as_of,
        )
    snap = website_root / "data" / "duji_public" / "v1" / "snapshots" / f"{candidate_session}.json"
    if not snap.is_file():
        raise AuthBlocked("LIVE_SMOKE_GATE", "missing accepted snapshot for candidate session")
    sidecar = website_root / "data" / "duji_public" / "v1" / "strength_display.json"
    sidecar_ok = False
    if sidecar.is_file():
        try:
            body = json.loads(sidecar.read_text(encoding="utf-8"))
            sidecar_ok = isinstance(body, dict) and str(
                body.get("as_of_session") or body.get("session") or body.get("session_date") or ""
            ) == candidate_session
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            sidecar_ok = False
    if not sidecar_ok:
        raise AuthBlocked("LIVE_SMOKE_GATE", "strength sidecar session does not match candidate")
    return {"candidate_session": candidate_session, "latest_session": as_of}


def _default_deploy(website_root: Path, child_env: dict[str, str]) -> dict[str, Any]:
    script = assert_official_deploy_script(website_root)
    merged = os.environ.copy()
    merged.update(child_env)
    merged["DUJI_PRODUCTION_WEBSITE_ROOT"] = str(website_root)
    proc = subprocess.run(
        ["sh", str(script)],
        cwd=str(website_root),
        env=merged,
        capture_output=True,
        text=True,
        check=False,
    )
    blob = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    ident = ""
    if "dpl_" in blob:
        rest = blob.split("dpl_", 1)[1]
        acc: list[str] = []
        for ch in rest:
            if ch.isalnum() or ch == "_":
                acc.append(ch)
            else:
                break
        ident = "dpl_" + "".join(acc) if acc else ""
    if proc.returncode != 0:
        raise AuthBlocked(
            "PRODUCTION_DEPLOY_FAILED",
            "official Production deploy returned non-zero",
            exit_code=proc.returncode,
            deployment_id=ident or None,
        )
    return {"ok": True, "id": ident, "exit_code": 0}


def _default_inspect(deployment_id: str) -> dict[str, Any]:
    import urllib.error
    import urllib.request

    from app.research.duji_unattended_production_auth_v1.auth_preflight import (
        resolve_credential,
    )

    cred = resolve_credential()
    token = cred.get("token")
    if not token:
        raise AuthBlocked("POST_DEPLOY_SHA_GATE", "cannot inspect deployment without auth")
    url = f"https://api.vercel.com/v13/deployments/{deployment_id}?teamId={VERCEL_ORG_ID}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (OSError, urllib.error.HTTPError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuthBlocked("POST_DEPLOY_SHA_GATE", "deployment inspect failed") from exc


def _default_smoke(website_root: Path, session_date: str, url: str) -> dict[str, Any]:
    import sys

    pipeline_dir = str(website_root)
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)
    from pipeline.smoke import smoke  # type: ignore

    latest = _public_latest(website_root)
    snap_bytes = (website_root / "data" / "duji_public" / "v1" / "snapshots" / f"{session_date}.json").read_bytes()
    checks = smoke(
        url,
        session_date=session_date,
        snapshot_bytes=snap_bytes,
        latest_payload=latest,
        stage="production",
        website_root=website_root,
    )
    if not checks:
        raise AuthBlocked("LIVE_SMOKE_GATE", "live smoke returned empty")
    return {"ok": True, "checks": checks}


def run_unattended_production(
    *,
    website_root: Path,
    expected_release_sha: str,
    candidate_session: str,
    execute_production: bool = False,
    env: dict[str, str] | None = None,
    home: Path | None = None,
    keychain_reader: Callable[[], str | None] | None = None,
    api_get: Callable[[str], tuple[int, dict[str, Any]]] | None = None,
    deploy_fn: DeployFn | None = None,
    inspect_fn: InspectFn | None = None,
    smoke_fn: SmokeFn | None = None,
) -> dict[str, Any]:
    receipt = _new_receipt()
    receipt["expected_release_sha"] = expected_release_sha
    receipt["candidate_session"] = candidate_session
    receipt["execute_production"] = bool(execute_production)
    root = Path(website_root)
    try:
        sha = assert_release_sha(root, expected_release_sha)
        _stage(receipt, "RELEASE_SHA_GATE", "PASS", **sha)
        clean = assert_clean_root(root)
        _stage(receipt, "CLEAN_ROOT_GATE", "PASS", **clean)
        link = assert_vercel_project_link(root)
        _stage(receipt, "PROJECT_IDENTITY", "PASS", **link)
        session = _assert_candidate_session(root, candidate_session)
        _stage(receipt, "CANDIDATE_SESSION", "PASS", **session)

        auth = run_auth_preflight(
            env=env,
            home=home,
            keychain_reader=keychain_reader,
            api_get=api_get,
            require_durable=True,
        )
        receipt["auth"] = {k: v for k, v in auth.items() if "token" not in str(k).lower()}
        if not auth.get("auth_ready_for_unattended_deploy"):
            _stage(receipt, "AUTH_PREFLIGHT_GATE", "FAIL", auth_status=auth.get("auth_status"))
            receipt["final_status"] = "AUTH_BLOCKED"
            receipt["one_time_human_action_required"] = True
            return strip_secrets(receipt)
        _stage(receipt, "AUTH_PREFLIGHT_GATE", "PASS", auth_status=auth.get("auth_status"))

        if not execute_production:
            receipt["final_status"] = "AUTH_READY_FOR_UNATTENDED_DEPLOY"
            receipt["automatic_production_deploy_enabled"] = True
            return strip_secrets(receipt)

        require_unattended_auth(
            env=env,
            home=home,
            keychain_reader=keychain_reader,
            api_get=api_get,
            require_durable=True,
        )
        child_env: dict[str, str] = {"DUJI_PRODUCTION_WEBSITE_ROOT": str(root)}
        token = token_for_child_env(env=env, home=home, keychain_reader=keychain_reader)
        if token:
            child_env["VERCEL_TOKEN"] = token
        receipt["production_attempted"] = True
        deployed = (deploy_fn or _default_deploy)(root, child_env)
        _stage(receipt, "PRODUCTION_DEPLOY", "PASS", deployment_id=deployed.get("id"))
        receipt["deployment_id"] = deployed.get("id")

        inspected = (inspect_fn or _default_inspect)(str(deployed.get("id") or ""))
        live_sha = inspect_deployment_sha(inspected)
        if not live_sha and isinstance(inspected, dict):
            live_sha = inspect_deployment_sha({"meta": inspected.get("meta") or {}})
        if str(live_sha or "") != expected_release_sha:
            raise AuthBlocked(
                "POST_DEPLOY_SHA_GATE",
                "DEPLOYMENT_GIT_SHA does not match EXPECTED_RELEASE_SHA",
                deployment_git_sha=live_sha,
                expected_release_sha=expected_release_sha,
            )
        _stage(receipt, "POST_DEPLOY_SHA_GATE", "PASS", deployment_git_sha=live_sha)

        smoke = (smoke_fn or _default_smoke)(root, candidate_session, LIVE_PRODUCTION_URL)
        _stage(receipt, "LIVE_SMOKE_GATE", "PASS", ok=bool(smoke.get("ok")))
        receipt["production_changed"] = True
        receipt["final_status"] = "PRODUCTION_PASS"
        receipt["automatic_production_deploy_enabled"] = True
        return strip_secrets(receipt)
    except AuthBlocked as exc:
        receipt["final_status"] = exc.reason
        receipt["error"] = strip_secrets({"reason": exc.reason, "message": str(exc), **exc.details})
        return strip_secrets(receipt)

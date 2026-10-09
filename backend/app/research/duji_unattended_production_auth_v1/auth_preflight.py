"""Non-interactive Vercel auth preflight. Never prints or returns secret values."""
from __future__ import annotations

import json
import os
import subprocess
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from app.research.duji_unattended_production_auth_v1.constants import (
    CLI_AUTH_REL,
    CLI_SOURCE,
    DURABLE_SOURCES,
    KEYCHAIN_SERVICE,
    TOKEN_FILE_REL,
    VERCEL_ORG_ID,
    VERCEL_PROJECT,
    VERCEL_PROJECT_ID,
)
from app.research.duji_unattended_production_auth_v1.errors import AuthBlocked

ApiGet = Callable[[str], tuple[int, dict[str, Any]]]
KeychainReader = Callable[[], str | None]


def _home() -> Path:
    return Path(os.environ.get("HOME") or Path.home()).expanduser()


def token_file_path(home: Path | None = None) -> Path:
    return (home or _home()) / TOKEN_FILE_REL


def cli_auth_path(home: Path | None = None) -> Path:
    return (home or _home()) / CLI_AUTH_REL


def _expires_at_utc(raw: Any) -> datetime | None:
    if raw is None:
        return None
    try:
        ts = float(raw)
    except (TypeError, ValueError):
        return None
    if ts > 1e12:
        ts /= 1000.0
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def _token_present(value: str | None) -> bool:
    return bool(value and str(value).strip())


def _read_file_token(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text or None


def _read_cli_auth(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _read_keychain(reader: KeychainReader | None = None) -> str | None:
    if reader is not None:
        return reader()
    account = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    cmd = ["security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-w"]
    if account:
        cmd[2:2] = ["-a", account]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    text = (proc.stdout or "").strip()
    return text or None


def default_api_get(token: str) -> ApiGet:
    def _get(url: str) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return int(resp.status), body if isinstance(body, dict) else {}
        except urllib.error.HTTPError as exc:
            return int(exc.code), {}
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return 0, {}

    return _get


def _username(payload: dict[str, Any]) -> str | None:
    user = payload.get("user")
    if isinstance(user, dict) and user.get("username"):
        return str(user["username"])
    if payload.get("username"):
        return str(payload["username"])
    return None


def _project_username(payload: dict[str, Any]) -> str | None:
    targets = payload.get("targets")
    if isinstance(targets, dict):
        production = targets.get("production")
        if isinstance(production, dict):
            creator = production.get("creator")
            if isinstance(creator, dict) and creator.get("username"):
                return str(creator["username"])
    latest = payload.get("latestDeployments")
    if isinstance(latest, list) and latest:
        first = latest[0] if isinstance(latest[0], dict) else {}
        creator = first.get("creator")
        if isinstance(creator, dict) and creator.get("username"):
            return str(creator["username"])
    creator = payload.get("creator")
    if isinstance(creator, dict) and creator.get("username"):
        return str(creator["username"])
    return None


def _project_identity_ok(payload: dict[str, Any]) -> bool:
    return payload.get("id") == VERCEL_PROJECT_ID and payload.get("name") == VERCEL_PROJECT


def resolve_credential(
    *,
    env: dict[str, str] | None = None,
    home: Path | None = None,
    keychain_reader: KeychainReader | None = None,
) -> dict[str, Any]:
    """Locate a credential. Returns metadata only; caller must not log token."""
    environ = env if env is not None else os.environ
    root = home or _home()
    env_token = str(environ.get("VERCEL_TOKEN") or "").strip()
    if _token_present(env_token):
        return {"source": "ENV", "token": env_token, "cli_expires_at_utc": None, "cli_expired": None}
    file_token = _read_file_token(token_file_path(root))
    if _token_present(file_token):
        return {"source": "FILE", "token": file_token, "cli_expires_at_utc": None, "cli_expired": None}
    key_token = _read_keychain(keychain_reader)
    if _token_present(key_token):
        return {"source": "KEYCHAIN", "token": key_token, "cli_expires_at_utc": None, "cli_expired": None}
    cli = _read_cli_auth(cli_auth_path(root))
    if cli is None:
        return {"source": None, "token": None, "cli_expires_at_utc": None, "cli_expired": None}
    expires = _expires_at_utc(cli.get("expiresAt"))
    now = datetime.now(timezone.utc)
    expired = bool(expires is not None and expires <= now)
    token = str(cli.get("token") or "").strip() or None
    return {
        "source": CLI_SOURCE if _token_present(token) else None,
        "token": token,
        "cli_expires_at_utc": expires.isoformat() if expires else None,
        "cli_expired": expired,
    }


def run_auth_preflight(
    *,
    env: dict[str, str] | None = None,
    home: Path | None = None,
    keychain_reader: KeychainReader | None = None,
    api_get: ApiGet | None = None,
    require_durable: bool = True,
) -> dict[str, Any]:
    cred = resolve_credential(env=env, home=home, keychain_reader=keychain_reader)
    token = cred.get("token")
    source = cred.get("source")
    result: dict[str, Any] = {
        "auth_source": source,
        "auth_storage_model": (
            "MACHINE_ENV"
            if source == "ENV"
            else "HOME_CONFIG_FILE"
            if source == "FILE"
            else "MACOS_KEYCHAIN"
            if source == "KEYCHAIN"
            else "CLI_AUTH_JSON"
            if source == CLI_SOURCE
            else "NONE"
        ),
        "auth_identity": None,
        "project_access": False,
        "project_identity_ok": False,
        "cli_expires_at_utc": cred.get("cli_expires_at_utc"),
        "cli_access_expired": cred.get("cli_expired"),
        "durable": source in DURABLE_SOURCES,
        "interactive_login_required_now": False,
        "one_time_human_action_required": False,
        "auth_ready_for_unattended_deploy": False,
        "auth_status": "AUTH_MISSING",
        "final_status": "AUTH_BLOCKED",
    }
    if not _token_present(str(token) if token else None):
        result["interactive_login_required_now"] = False
        result["one_time_human_action_required"] = True
        result["auth_status"] = "AUTH_MISSING"
        return result

    getter = api_get or default_api_get(str(token))
    user_status, user_body = getter("https://api.vercel.com/v2/user")
    result["auth_identity"] = _username(user_body)

    project_url = (
        f"https://api.vercel.com/v9/projects/{VERCEL_PROJECT_ID}?teamId={VERCEL_ORG_ID}"
    )
    proj_status, proj_body = getter(project_url)
    result["project_access"] = proj_status == 200
    result["project_identity_ok"] = bool(proj_status == 200 and _project_identity_ok(proj_body))
    if not result["auth_identity"]:
        result["auth_identity"] = _project_username(proj_body)

    if not result["project_identity_ok"]:
        if user_status not in {200, 404} and not result["auth_identity"]:
            result["auth_status"] = "EXPIRED_OR_REVOKED_CREDENTIAL"
            result["one_time_human_action_required"] = True
            result["interactive_login_required_now"] = source == CLI_SOURCE
            return result
        result["auth_status"] = "PROJECT_ACCESS_MISMATCH"
        result["one_time_human_action_required"] = True
        return result
    if not result["auth_identity"]:
        result["auth_status"] = "EXPIRED_OR_REVOKED_CREDENTIAL"
        result["one_time_human_action_required"] = True
        return result

    durable_ok = source in DURABLE_SOURCES
    result["durable"] = durable_ok
    if durable_ok:
        result["auth_status"] = "AUTH_VALID_DURABLE"
        result["auth_ready_for_unattended_deploy"] = True
        result["final_status"] = "AUTH_READY_FOR_UNATTENDED_DEPLOY"
        return result
    result["auth_status"] = "CLI_SESSION_VALID_NOT_DURABLE"
    result["one_time_human_action_required"] = True
    if require_durable:
        result["auth_ready_for_unattended_deploy"] = False
        result["final_status"] = "AUTH_BLOCKED"
        return result
    result["auth_ready_for_unattended_deploy"] = True
    result["final_status"] = "AUTH_READY_FOR_UNATTENDED_DEPLOY"
    return result


def require_unattended_auth(**kwargs: Any) -> dict[str, Any]:
    result = run_auth_preflight(**kwargs)
    if not result.get("auth_ready_for_unattended_deploy"):
        raise AuthBlocked(
            "AUTH_BLOCKED",
            "Vercel authentication is not ready for unattended Production deploy",
            **{k: v for k, v in result.items() if k != "token"},
        )
    return result


def token_for_child_env(
    *,
    env: dict[str, str] | None = None,
    home: Path | None = None,
    keychain_reader: KeychainReader | None = None,
) -> str | None:
    """Return credential for a child process env. Caller must not print it."""
    cred = resolve_credential(env=env, home=home, keychain_reader=keychain_reader)
    token = cred.get("token")
    if cred.get("source") not in DURABLE_SOURCES:
        return None
    return str(token) if _token_present(str(token) if token else None) else None

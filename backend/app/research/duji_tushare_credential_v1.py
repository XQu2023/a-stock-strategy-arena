"""Runtime Tushare credential adapter. Ops only. Does not change Tushare modules."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from typing import Any, Callable

from app.research.duji_daily_pipeline.receipt import strip_secrets

MODULE_ID = "DUJI_TUSHARE_CREDENTIAL_V1"
KEYCHAIN_SERVICE = "duji-tushare-token"
ENV_NAME = "TUSHARE_TOKEN"
STATUS_BLOCKED = "BLOCKED_TUSHARE_CREDENTIAL"
SOURCE_ENV = "ENV"
SOURCE_KEYCHAIN = "KEYCHAIN"

KeychainReader = Callable[[], str | None]
KeychainWriter = Callable[[str], bool]


def keychain_account() -> str:
    return str(os.environ.get("USER") or os.environ.get("LOGNAME") or "").strip()


def _token_present(value: str | None) -> bool:
    return bool(value and str(value).strip())


def read_keychain(reader: KeychainReader | None = None) -> str | None:
    if reader is not None:
        return reader()
    account = keychain_account()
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


def write_keychain(token: str, writer: KeychainWriter | None = None) -> bool:
    if writer is not None:
        return bool(writer(token))
    if not _token_present(token):
        return False
    account = keychain_account()
    if not account:
        return False
    cmd = [
        "security",
        "add-generic-password",
        "-U",
        "-a",
        account,
        "-s",
        KEYCHAIN_SERVICE,
        "-w",
        str(token).strip(),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError:
        return False
    return proc.returncode == 0


def resolve_tushare_credential(
    *,
    env: dict[str, str] | None = None,
    keychain_reader: KeychainReader | None = None,
) -> dict[str, Any]:
    """Locate credential. Caller must not log token."""
    environ = env if env is not None else os.environ
    env_token = str(environ.get(ENV_NAME) or "").strip()
    if _token_present(env_token):
        return {"source": SOURCE_ENV, "token": env_token}
    key_token = read_keychain(keychain_reader)
    if _token_present(key_token):
        return {"source": SOURCE_KEYCHAIN, "token": key_token}
    return {"source": None, "token": None}


def apply_tushare_credential(
    *,
    env: dict[str, str] | None = None,
    keychain_reader: KeychainReader | None = None,
) -> dict[str, Any]:
    """Inject TUSHARE_TOKEN into process env from Keychain when unset. Never returns token."""
    target = env if env is not None else os.environ
    cred = resolve_tushare_credential(env=dict(target), keychain_reader=keychain_reader)
    token = cred.get("token")
    source = cred.get("source")
    if not str(target.get(ENV_NAME) or "").strip() and _token_present(str(token) if token else None):
        target[ENV_NAME] = str(token).strip()
    return strip_secrets(
        {
            "module_id": MODULE_ID,
            "found": bool(str(target.get(ENV_NAME) or "").strip()),
            "source": source,
            "storage_model": (
                "MACHINE_ENV"
                if source == SOURCE_ENV
                else "MACOS_KEYCHAIN"
                if source == SOURCE_KEYCHAIN
                else "NONE"
            ),
            "keychain_service": KEYCHAIN_SERVICE,
            "keychain_account": keychain_account() or None,
        }
    )


def migrate_env_to_keychain(
    *,
    env: dict[str, str] | None = None,
    writer: KeychainWriter | None = None,
) -> dict[str, Any]:
    """One-time copy of process-env token into Keychain. Never prints token."""
    environ = env if env is not None else os.environ
    token = str(environ.get(ENV_NAME) or "").strip()
    if not _token_present(token):
        return {"migrated": False, "reason": "ENV_TOKEN_ABSENT", "user_keychain_input_required": True}
    existing = read_keychain()
    if _token_present(existing) and existing == token:
        return {"migrated": False, "reason": "ALREADY_PRESENT", "user_keychain_input_required": False}
    ok = write_keychain(token, writer=writer)
    return {
        "migrated": bool(ok),
        "reason": "STORED" if ok else "KEYCHAIN_WRITE_FAILED",
        "user_keychain_input_required": not ok,
    }


def safe_vendor_probe(*, validate: Callable[[], bool] | None = None) -> dict[str, Any]:
    """Read-only vendor check. No market-file writes. No token in result."""
    if validate is not None:
        ok = bool(validate())
        return {"ok": ok, "probe": "INJECTED"}
    token = str(os.environ.get(ENV_NAME) or "").strip()
    if not _token_present(token):
        return {"ok": False, "probe": "NO_TOKEN"}
    try:
        from app.research.tushare.client import TushareClient

        client = TushareClient()
        frame = client.query(
            "trade_cal",
            {"exchange": "SSE", "start_date": "20260929", "end_date": "20260929"},
            "cal_date,is_open",
        )
        rows = list(frame.to_dicts()) if hasattr(frame, "to_dicts") else []
        return {"ok": bool(rows), "probe": "TRADE_CAL", "row_count": len(rows)}
    except Exception as exc:  # noqa: BLE001 — metadata only
        return {"ok": False, "probe": "TRADE_CAL", "error_type": type(exc).__name__}


def preflight_tushare_credential(
    *,
    env: dict[str, str] | None = None,
    keychain_reader: KeychainReader | None = None,
    validate: Callable[[], bool] | None = None,
    require_vendor: bool = False,
) -> dict[str, Any]:
    applied = apply_tushare_credential(env=env, keychain_reader=keychain_reader)
    found = bool(applied.get("found"))
    source = applied.get("source")
    storage = str(applied.get("storage_model") or "NONE")
    valid: bool | None = None
    if found and (require_vendor or validate is not None):
        probe = safe_vendor_probe(validate=validate)
        valid = bool(probe.get("ok"))
    elif found:
        valid = True
    else:
        valid = False
    status = "PASS" if found and valid else STATUS_BLOCKED
    return strip_secrets(
        {
            "tushare_preflight_found": "YES" if found else "NO",
            "tushare_preflight_source": (
                "MACOS_KEYCHAIN"
                if source == SOURCE_KEYCHAIN or (found and storage == "MACOS_KEYCHAIN")
                else "ENV"
                if source == SOURCE_ENV
                else "NONE"
            ),
            "tushare_preflight_valid": "YES" if valid else "NO",
            "final_status": status,
            "found": found,
            "source": source,
            "storage_model": storage,
            **applied,
        }
    )


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=MODULE_ID)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--safe-probe", action="store_true")
    args = parser.parse_args(argv)
    cred = preflight_tushare_credential(require_vendor=bool(args.safe_probe))
    print(
        f"TUSHARE_CREDENTIAL_FOUND   {cred.get('tushare_preflight_found')}\n"
        f"TUSHARE_CREDENTIAL_SOURCE  {cred.get('tushare_preflight_source')}\n"
        f"TUSHARE_CREDENTIAL_VALID   {cred.get('tushare_preflight_valid')}\n"
        f"FINAL_STATUS              {cred.get('final_status')}",
        flush=True,
    )
    if args.safe_probe:
        probe = safe_vendor_probe()
        print(
            f"TUSHARE_SAFE_VENDOR_PROBE  {'PASS' if probe.get('ok') else 'FAIL'}\n"
            f"PROBE                      {probe.get('probe')}",
            flush=True,
        )
        if not probe.get("ok"):
            return 2
    return 0 if cred.get("final_status") != STATUS_BLOCKED else 2


if __name__ == "__main__":
    raise SystemExit(_cli(sys.argv[1:]))

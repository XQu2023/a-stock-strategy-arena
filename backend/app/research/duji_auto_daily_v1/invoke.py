"""Invoke official duji-daily only. No daily semantics here."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable

from app.research.duji_auto_daily_v1.constants import OFFICIAL_LAUNCHER
from app.research.duji_daily_pipeline.receipt import strip_secrets

InvokeFn = Callable[..., dict[str, Any]]

_STATUS_RE = re.compile(r"FINAL_STATUS\s+(\S+)")
_DEPLOY_RE = re.compile(r"Deployment ID\s+(\S+)")


def parse_daily_output(text: str) -> dict[str, str | None]:
    status = None
    deploy = None
    match = _STATUS_RE.search(text or "")
    if match:
        status = match.group(1)
    match = _DEPLOY_RE.search(text or "")
    if match:
        deploy = match.group(1)
    return {"final_status": status, "deployment_id": deploy}


def invoke_duji_daily(
    *,
    launcher: str | None = None,
    env: dict[str, str] | None = None,
    extra_args: list[str] | None = None,
    timeout: int | None = None,
) -> dict[str, Any]:
    cmd = [launcher or OFFICIAL_LAUNCHER, *(extra_args or [])]
    from app.research.duji_tushare_credential_v1 import apply_tushare_credential

    merged = os.environ.copy()
    if env:
        merged.update(env)
    apply_tushare_credential(env=merged)
    # Drop deploy secrets. Keep TUSHARE_TOKEN from the shared adapter.
    keep = {"TUSHARE_TOKEN"}
    merged = {
        key: value
        for key, value in merged.items()
        if key in keep
        or (
            "TOKEN" not in key.upper()
            and "SECRET" not in key.upper()
            and "PASSWORD" not in key.upper()
        )
    }
    # Official launcher still needs Keychain for Vercel; do not pass VERCEL_TOKEN.
    proc = subprocess.run(
        cmd,
        cwd=str(Path.home()),
        capture_output=True,
        text=True,
        check=False,
        env=merged,
        timeout=timeout,
    )
    parsed = parse_daily_output((proc.stdout or "") + "\n" + (proc.stderr or ""))
    return strip_secrets(
        {
            "exit_code": int(proc.returncode),
            "final_status": parsed.get("final_status") or ("UNKNOWN" if proc.returncode else "UNKNOWN"),
            "deployment_id": parsed.get("deployment_id"),
            "stdout_tail": (proc.stdout or "")[-2000:],
            "stderr_tail": (proc.stderr or "")[-2000:],
        }
    )

"""Thin auto orchestrator: decide, then optionally invoke official duji-daily."""

from __future__ import annotations

import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from app.research.duji_auto_daily_v1.constants import AUTO_RETRY, MODULE_ID
from app.research.duji_auto_daily_v1.decide import Decision, decide
from app.research.duji_auto_daily_v1.invoke import InvokeFn, invoke_duji_daily
from app.research.duji_auto_daily_v1.logging_io import default_log_dir, new_log_path, write_log_line
from app.research.duji_auto_daily_v1.markers import write_marker
from app.research.duji_daily_pipeline.receipt import strip_secrets
from app.research.forward_evidence.paths import repo_root


def run_auto_daily(
    *,
    repo: Path | None = None,
    now: datetime | None = None,
    simulate: bool = False,
    invoke: InvokeFn | None = None,
    log_dir: Path | None = None,
) -> dict[str, Any]:
    root = repo or repo_root()
    run_id = uuid.uuid4().hex[:12]
    dest = log_dir or default_log_dir(root)
    log_path = new_log_path(dest, run_id=run_id, now=now)
    started = time.monotonic()
    receipt: dict[str, Any] = {
        "schema": "duji_auto_daily_receipt.v1",
        "module_id": MODULE_ID,
        "run_id": run_id,
        "auto_retry": AUTO_RETRY,
        "simulate": bool(simulate),
        "invoked": False,
        "log_path": str(log_path),
    }
    dest.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        decision = decide(root, now=now)
        clocks = decision.clocks
        receipt.update(
            {
                "trigger_utc": clocks.utc.replace(microsecond=0).isoformat(),
                "shanghai": clocks.shanghai.replace(microsecond=0).isoformat(),
                "london": clocks.london.replace(microsecond=0).isoformat(),
                "shanghai_date": decision.shanghai_date,
                "decision": decision.reason,
                "recovered_stale_lock": decision.recovered_stale_lock,
            }
        )
        write_log_line(
            log,
            {
                "event": "decision",
                "run_id": run_id,
                **{k: receipt[k] for k in ("trigger_utc", "shanghai", "london", "shanghai_date", "decision") if k in receipt},
            },
        )
        if not decision.invoke:
            receipt["final_status"] = f"SKIP_{decision.reason}"
            receipt["duration_seconds"] = round(time.monotonic() - started, 3)
            write_log_line(log, {"event": "final", "run_id": run_id, **receipt})
            return strip_secrets(receipt)

        if simulate and invoke is None:
            invoked = {
                "exit_code": 0,
                "final_status": "SIMULATED_INVOKE",
                "deployment_id": None,
            }
        else:
            invoked = (invoke or invoke_duji_daily)()
        receipt["invoked"] = True
        receipt["duji_exit_code"] = invoked.get("exit_code")
        receipt["daily_final_status"] = invoked.get("final_status")
        receipt["deployment_id"] = invoked.get("deployment_id")
        marker = write_marker(
            root,
            shanghai_date=decision.shanghai_date,
            final_status=str(invoked.get("final_status") or "UNKNOWN"),
            exit_code=int(invoked.get("exit_code") or 1),
            deployment_id=invoked.get("deployment_id"),
            invoked=True,
            now=now,
        )
        receipt["marker_kind"] = marker.get("kind")
        receipt["final_status"] = str(invoked.get("final_status") or "UNKNOWN")
        receipt["duration_seconds"] = round(time.monotonic() - started, 3)
        write_log_line(
            log,
            {
                "event": "final",
                "run_id": run_id,
                "invoked": True,
                "duji_exit_code": receipt.get("duji_exit_code"),
                "final_status": receipt.get("final_status"),
                "duration_seconds": receipt.get("duration_seconds"),
            },
        )
        return strip_secrets(receipt)

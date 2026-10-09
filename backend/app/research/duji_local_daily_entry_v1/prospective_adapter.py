"""Thin Double Prospective invocation. Frozen functions only; protocol SHA frozen."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Callable

from app.research.double_stock_continuous_discovery_v1.constants import (
    PHASE5_PARENT_PROTOCOL_SHA256,
    PROSPECTIVE_REL,
)
from app.research.double_stock_continuous_discovery_v1.prospective import (
    assert_no_prestart_events,
    inspect_session_completeness,
    ledger_row_count,
)
from app.research.double_stock_continuous_discovery_v1.recent_month_screen import (
    EXPECTED_PROTOCOL_SHA256,
    verify_protocol,
)
from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.duji_local_daily_entry_v1.constants import (
    EXPECTED_DOUBLE_PROSPECTIVE_PROTOCOL_SHA256,
)

IncrementalFn = Callable[..., dict[str, Any]]


def assert_protocol_sha_preserved(repo: Path | None = None) -> str:
    if PHASE5_PARENT_PROTOCOL_SHA256 != EXPECTED_DOUBLE_PROSPECTIVE_PROTOCOL_SHA256:
        raise PipelineStop("PROTOCOL_SHA_DRIFT", "PHASE5 parent protocol SHA drifted")
    if EXPECTED_PROTOCOL_SHA256 != EXPECTED_DOUBLE_PROSPECTIVE_PROTOCOL_SHA256:
        raise PipelineStop("PROTOCOL_SHA_DRIFT", "recent_month_screen protocol SHA drifted")
    if repo is not None:
        proto = repo / PROSPECTIVE_REL / "protocol.json"
        if proto.is_file():
            digest = verify_protocol(repo)
            if digest != EXPECTED_DOUBLE_PROSPECTIVE_PROTOCOL_SHA256:
                raise PipelineStop("PROTOCOL_SHA_DRIFT", f"protocol.json sha {digest}")
    return EXPECTED_DOUBLE_PROSPECTIVE_PROTOCOL_SHA256


def invoke_double_prospective(
    *,
    repo: Path,
    session: date,
    persist: bool,
    incremental: IncrementalFn | None = None,
) -> dict[str, Any]:
    sha = assert_protocol_sha_preserved(repo if persist else None)
    if incremental is not None:
        result = incremental(repo=repo, session=session, persist=persist)
        result.setdefault("protocol_sha256", sha)
        return result
    if not persist:
        return {
            "status": "DRY_RUN",
            "session": session.isoformat(),
            "protocol_sha256": sha,
            "wrote": False,
        }
    from app.research.duji_local_daily_entry_v1.prospective_incremental import (
        run_frozen_prospective_incremental,
    )

    return run_frozen_prospective_incremental(repo=repo, session=session, persist=True)

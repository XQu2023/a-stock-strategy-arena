"""Duji Publisher V0 constants. Read-only translation of accepted Forward Evidence."""
from __future__ import annotations

from app.research.forward_evidence.constants import (
    APPROVED_PRACTICAL_SPEC_HASH,
    APPROVED_S9_ENGINE_HASH,
    APPROVED_S9_SPEC_HASH,
)

PUBLIC_ROOT_RELATIVE = "data/duji_public"
SNAPSHOT_SCHEMA = "duji_public_snapshot.v0"
LATEST_SCHEMA = "duji_public_latest.v0"
PRACTICAL_SPEC_ID = "S9-PRACTICAL-V1"
ENTRY_SPEC_ID = "S9-ENTRY-D1-OPEN"
ENTRY_RULE = "D+1_OPEN"
GATE_PASS = "PASS"
PROTECTED_OK = "37/37"
RUN_STATUS_COMMITTED = "SESSION_COMMITTED"
INTEGRITY_OK = "OK"
SESSION_ACCEPTED = "ACCEPTED"

REJECTION_REASONS = (
    "REJECT_NO_COMMIT",
    "REJECT_HASH_NOT_IN_COMMIT",
    "REJECT_EVENT_FILE_MISMATCH",
    "REJECT_DATA_QUALITY_FAILED",
    "REJECT_NO_SOURCE_SNAPSHOT",
    "REJECT_COMPLETENESS_NOT_PASS",
    "REJECT_IDENTITY_HASH_MISMATCH",
    "REJECT_PROTECTED_INTEGRITY_UNVERIFIED",
    "REJECT_SESSION_INVALIDATED",
    "REJECT_NOT_PRACTICAL_SIGNAL",
    "REJECT_SOURCE_CONFLICT",
)

APPROVED_IDENTITY = {
    "s9_spec_hash": APPROVED_S9_SPEC_HASH,
    "engine_hash": APPROVED_S9_ENGINE_HASH,
    "practical_spec_hash": APPROVED_PRACTICAL_SPEC_HASH,
}

FORBIDDEN_PUBLIC_KEYS = frozenset(
    {
        "git_head",
        "git_status",
        "branch",
        "files_created",
        "files_modified",
        "api_failures",
        "traceback",
        "traceback_type",
        "TUSHARE_TOKEN available",
        "TUSHARE_TOKEN",
        "real_account_touched",
        "wrote_research_cache",
        "research_parquet_before",
        "research_parquet_after",
        "code_hash",
        "blocking_reasons",
        "universe_count",
        "scoring_days",
        "from_existing_raw",
        "legacy_oos_date",
        "old_oos_touched",
        "cn_today",
        "zero_llm",
        "d20_return",
        "mfe20",
        "path_highs",
        "win_rate",
        "payoff",
        "mdd",
        "NO_ENTRY",
    }
)

FORBIDDEN_PUBLIC_SUBSTRINGS = (
    "d+3",
    "d+5",
    "d+10",
    "d+20",
    "mfe",
    "vwap",
    "win_rate",
    "payoff",
    "max_drawdown",
    "no_entry",
)

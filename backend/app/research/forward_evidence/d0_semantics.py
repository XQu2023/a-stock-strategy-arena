"""Phase D0 source-semantics helpers. No live I/O. No Vault writes."""
from __future__ import annotations

from datetime import date
from typing import Any

from app.research.forward_evidence.dates import is_valid_symbol, parse_ymd
from app.research.tushare.mapping import RESEARCH_START_DATE

# Existing project PIT membership (dynamic_universe.listed_on):
# list_status is ignored; delist excludes when day >= delist_date.
DELIST_LISTED_IFF = "T < delist_date or delist_date is empty"
LIST_INCLUDED_IFF = "list_date is known and list_date <= T"

ALLOWED_SUSPEND_PIT_FIELDS = (
    "ts_code",
    "trade_date",
    "suspend_type",
    "suspend_timing",
)
FORBIDDEN_SUSPEND_PIT_FIELDS = (
    "resume_date",
    "resume_time",
    "resumetime",
    "resume_date_ann",
    "future_status",
)

SUSPEND_TYPE_HALT = "S"
SUSPEND_TYPE_RESUME = "R"


def reconstruct_universe_from_master(
    master_rows: list[dict[str, Any]],
    session_date: date,
    *,
    study_start: date = RESEARCH_START_DATE,
) -> dict[str, Any]:
    """Rebuild T-day universe from a master table. Not a historical snapshot.

    Uses only list_date / delist_date. Current list_status must not decide T.
    """
    expected: list[str] = []
    not_yet: list[str] = []
    delisted: list[str] = []
    unknown_list: list[str] = []
    unknown_delist: list[str] = []
    malformed: list[str] = []
    for row in master_rows:
        symbol = str(row.get("ts_code") or "").strip()
        if not is_valid_symbol(symbol):
            malformed.append(symbol or "<empty>")
            continue
        listed = parse_ymd(row.get("list_date"))
        delist = parse_ymd(row.get("delist_date"))
        if listed is None:
            unknown_list.append(symbol)
            continue
        if session_date < listed:
            not_yet.append(symbol)
            continue
        if delist is not None and session_date >= delist:
            delisted.append(symbol)
            continue
        expected.append(symbol)
        if str(row.get("list_status") or "").upper() == "D" and delist is None:
            unknown_delist.append(symbol)
    return {
        "mode": "MASTER_TABLE_RECONSTRUCTION",
        "historical_snapshot": False,
        "list_status_used": False,
        "session_date": session_date.isoformat(),
        "expected_symbols": sorted(set(expected)),
        "excluded_not_yet_listed": sorted(set(not_yet)),
        "excluded_already_delisted": sorted(set(delisted)),
        "excluded_unknown_list_date": sorted(set(unknown_list)),
        "d_status_without_delist_date": sorted(set(unknown_delist)),
        "excluded_malformed": malformed,
        "universe_count": len(set(expected)),
        "list_rule": LIST_INCLUDED_IFF,
        "delist_rule": DELIST_LISTED_IFF,
    }


def classify_suspend_fact(
    rows: list[dict[str, Any]],
    *,
    snapshot_complete: bool,
) -> str:
    """Return SUSPENDED_CONFIRMED / NOT_SUSPENDED / UNKNOWN. Ignores resume fields."""
    if not snapshot_complete:
        return "UNKNOWN"
    halt = False
    for row in rows:
        kind = str(row.get("suspend_type") or "").strip().upper()
        if kind == SUSPEND_TYPE_HALT:
            halt = True
        elif kind and kind not in {SUSPEND_TYPE_HALT, SUSPEND_TYPE_RESUME}:
            return "UNKNOWN"
    if halt:
        return "SUSPENDED_CONFIRMED"
    return "NOT_SUSPENDED"


def pit_suspend_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row.get(key) for key in ALLOWED_SUSPEND_PIT_FIELDS if key in row}

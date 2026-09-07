"""Frozen daily + suspend_d coexistence semantics.

Authority (in order):
1. Tushare suspend_d docs (doc_id 214): suspend_timing is an intraday window;
   it has a value only for intraday halt, otherwise empty.
2. Existing project contract: bj_suspend_forensics.classify_suspend_timing
   and sentinel_remediation (intraday suspend_d is audit-only; the bar is
   not treated as a whole-session halt).
3. Raw API rows / cross-day behavior.

Do not infer a rule from a single calendar day such as 2026-08-19.
"""
from __future__ import annotations

from typing import Any

from app.research.forward_evidence.constants import (
    DAILY_LEGITIMATE_ABSENCE,
    DAILY_PRESENT,
    DAILY_UNKNOWN_ABSENCE,
)
from app.research.forward_evidence.d0_semantics import SUSPEND_TYPE_HALT, SUSPEND_TYPE_RESUME

TIMING_FULL_SESSION = "FULL_SESSION"
TIMING_INTRADAY = "INTRADAY"
TIMING_NONE = "NONE"
TIMING_UNKNOWN = "UNKNOWN"

COEXIST_LEGITIMATE = "LEGITIMATE"
COEXIST_CONFLICT = "CONFLICT"
COEXIST_UNKNOWN = "UNKNOWN"
COEXIST_NOT_APPLICABLE = "NOT_APPLICABLE"

FULL_SESSION_TIMING_TOKENS = frozenset({"", "none", "null", "nan", "全天"})

TUSHARE_SUSPEND_TIMING_DOC = (
    "日内停牌时间段（日内停牌才有值，否则为空值）"
)
PROJECT_INTRADAY_CONTRACT = (
    "intraday suspend_d remains audit-only; bar is not halted"
)


def classify_suspend_timing(suspend_type: object, suspend_timing: object) -> str:
    """Map one suspend_d row to FULL_SESSION / INTRADAY / NONE / UNKNOWN."""
    kind = str(suspend_type or "").strip().upper()
    if kind == SUSPEND_TYPE_RESUME:
        return TIMING_NONE
    if kind != SUSPEND_TYPE_HALT:
        return TIMING_UNKNOWN if kind else TIMING_NONE
    timing = "" if suspend_timing is None else str(suspend_timing).strip()
    if timing.lower() in FULL_SESSION_TIMING_TOKENS:
        return TIMING_FULL_SESSION
    return TIMING_INTRADAY


def summarize_suspend_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    full = False
    intraday = False
    unknown_type = False
    has_r = False
    has_s = False
    timings: list[str] = []
    for row in rows:
        kind = str(row.get("suspend_type") or "").strip().upper()
        classified = classify_suspend_timing(row.get("suspend_type"), row.get("suspend_timing"))
        timings.append(classified)
        if kind == SUSPEND_TYPE_RESUME:
            has_r = True
        elif kind == SUSPEND_TYPE_HALT:
            has_s = True
            if classified == TIMING_FULL_SESSION:
                full = True
            elif classified == TIMING_INTRADAY:
                intraday = True
            else:
                unknown_type = True
        elif kind:
            unknown_type = True
    return {
        "has_s": has_s,
        "has_r": has_r,
        "full_session": full,
        "intraday": intraday,
        "unknown_type": unknown_type,
        "timing_classes": timings,
        "future_resume_fields_ignored": True,
    }


def classify_daily_suspend_coexistence(
    *,
    has_daily: bool,
    suspend_rows: list[dict[str, Any]],
    suspend_complete: bool,
) -> dict[str, Any]:
    """Return daily class, coexistence verdict, and optional block reason.

    Frozen rule:
    - whole-session S + no daily = LEGITIMATE_ABSENCE
    - whole-session S + daily = CONFLICT
    - intraday S only + daily = LEGITIMATE PRESENT
    - intraday S only + no daily = UNKNOWN (bar is expected)
    - unknown type / incomplete suspend explaining a gap = UNKNOWN → BLOCKED
    - R is not a halt
    """
    if not suspend_complete and not has_daily:
        return {
            "daily_class": DAILY_UNKNOWN_ABSENCE,
            "coexistence": COEXIST_UNKNOWN,
            "block_reason": "UNKNOWN_ABSENCE",
            "summary": summarize_suspend_rows(suspend_rows),
        }
    summary = summarize_suspend_rows(suspend_rows)
    if summary["unknown_type"]:
        return {
            "daily_class": DAILY_PRESENT if has_daily else DAILY_UNKNOWN_ABSENCE,
            "coexistence": COEXIST_UNKNOWN,
            "block_reason": "UNKNOWN_SUSPEND_TYPE",
            "summary": summary,
        }
    if has_daily:
        if summary["full_session"]:
            return {
                "daily_class": DAILY_PRESENT,
                "coexistence": COEXIST_CONFLICT,
                "block_reason": "DATA_CONFLICT",
                "summary": summary,
            }
        return {
            "daily_class": DAILY_PRESENT,
            "coexistence": COEXIST_LEGITIMATE if summary["intraday"] else COEXIST_NOT_APPLICABLE,
            "block_reason": None,
            "summary": summary,
        }
    if summary["full_session"]:
        return {
            "daily_class": DAILY_LEGITIMATE_ABSENCE,
            "coexistence": COEXIST_LEGITIMATE,
            "block_reason": None,
            "summary": summary,
        }
    return {
        "daily_class": DAILY_UNKNOWN_ABSENCE,
        "coexistence": COEXIST_UNKNOWN,
        "block_reason": "UNKNOWN_ABSENCE",
        "summary": summary,
    }

"""Daily data completeness gate. PASS or BLOCKED. No best-effort.

suspend_d is an EVENT TABLE. Completeness uniqueness is
(symbol, session, suspend_type, suspend_timing), not (symbol, session).
Distinct events are preserved and passed to classify_daily_suspend_coexistence.
Identical event identities fail closed. daily / adj_factor / stock_st stay
one-row-per-symbol-per-session.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import UTC, date, datetime
from typing import Any

from app.research.forward_evidence.asof_universe import build_asof_universe
from app.research.forward_evidence.calendar import resolve_session
from app.research.forward_evidence.constants import (
    ADJ_REQUIRED_FIELDS,
    BLOCKING_SOURCES,
    DAILY_LEGITIMATE_ABSENCE,
    DAILY_PRESENT,
    DAILY_REQUIRED_FIELDS,
    DAILY_UNKNOWN_ABSENCE,
    GATE_BLOCKED,
    GATE_PASS,
    NON_BLOCKING_SOURCES,
    REQUIRED_SOURCES,
    SESSION_NON_TRADING,
    SESSION_TRADING,
    SESSION_UNKNOWN_CALENDAR,
    SOURCE_COMPLETE,
    SOURCE_FAILED,
    SOURCE_PARTIAL,
    SOURCE_UNKNOWN,
    ST_STATUS_NON_ST,
    ST_STATUS_ST,
    ST_STATUS_UNKNOWN,
    STOCK_ST_ROW_CAP,
)
from app.research.forward_evidence.data_provider import ForwardEvidenceDataProvider, SourceSnapshot
from app.research.forward_evidence.dates import is_valid_symbol, parse_ymd
from app.research.forward_evidence.hashes import sha256_canonical
from app.research.forward_evidence.suspend_semantics import (
    FULL_SESSION_TIMING_TOKENS,
    classify_daily_suspend_coexistence,
)

SANITY_EMPTY_DAILY_UNIVERSE_MIN = 50
SUSPEND_EVENT_IDENTITY_FIELDS = ("suspend_type", "suspend_timing")


class ForwardEvidenceCompletenessError(RuntimeError):
    """Session is not complete enough for legal Forward Evidence."""

    def __init__(self, result: dict[str, Any]) -> None:
        self.result = result
        reasons = result.get("blocking_reasons") or ["BLOCKED"]
        super().__init__(f"DAY_EVIDENCE_BLOCKED: {reasons}")


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def snapshot_hash(snapshot: SourceSnapshot) -> str:
    return sha256_canonical(
        {
            "name": snapshot.name,
            "status": snapshot.status,
            "asof_session": None if snapshot.asof_session is None else snapshot.asof_session.isoformat(),
            "truncated": snapshot.truncated,
            "rows": _canonical_rows(snapshot.rows),
        }
    )


def _canonical_rows(rows: tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        item = {str(key): _scalar(row[key]) for key in sorted(row)}
        out.append(item)
    out.sort(key=lambda row: tuple(str(row.get(key) or "") for key in sorted(row)))
    return out


def _scalar(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if hasattr(value, "isoformat") and not isinstance(value, str):
        return value.isoformat()
    return value


def _block(reasons: list[str], reason: str) -> None:
    if reason not in reasons:
        reasons.append(reason)


def _index_by_symbol(
    snapshot: SourceSnapshot,
    session_date: date,
    *,
    date_field: str,
    reasons: list[str],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if snapshot.status != SOURCE_COMPLETE:
        return grouped
    for row in snapshot.rows:
        symbol = str(row.get("ts_code") or "").strip()
        if not is_valid_symbol(symbol):
            _block(reasons, "MALFORMED_SYMBOL")
            continue
        parsed = parse_ymd(row.get(date_field) or row.get("trade_date"))
        if parsed is None:
            _block(reasons, "MISSING_TRADE_DATE")
            continue
        if parsed > session_date:
            _block(reasons, "UNEXPECTED_FUTURE_DATE")
            continue
        if parsed != session_date:
            _block(reasons, "WRONG_TRADE_DATE")
            continue
        grouped[symbol].append(row)
    return grouped


def _require_columns(row: dict[str, Any], required: tuple[str, ...]) -> bool:
    return all(key in row and row[key] not in (None, "") for key in required)


def suspend_event_identity(row: dict[str, Any]) -> tuple[str, str]:
    """Canonical suspend_d event identity: (suspend_type, suspend_timing)."""
    kind = str(row.get("suspend_type") or "").strip().upper()
    timing = "" if row.get("suspend_timing") is None else str(row.get("suspend_timing")).strip()
    if timing.lower() in FULL_SESSION_TIMING_TOKENS:
        timing = ""
    return (kind, timing)


def has_identical_suspend_events(rows: list[dict[str, Any]]) -> bool:
    """True when two rows share the same (suspend_type, suspend_timing) identity."""
    seen: set[tuple[str, str]] = set()
    for row in rows:
        key = suspend_event_identity(row)
        if key in seen:
            return True
        seen.add(key)
    return False


def _classify_daily(
    *,
    universe: list[str],
    daily: dict[str, list[dict[str, Any]]],
    suspend: dict[str, list[dict[str, Any]]],
    suspend_complete: bool,
    reasons: list[str],
) -> dict[str, str]:
    classes: dict[str, str] = {}
    for symbol in universe:
        rows = daily.get(symbol, [])
        if len(rows) > 1:
            _block(reasons, "DUPLICATE_DAILY_SYMBOL")
            classes[symbol] = DAILY_UNKNOWN_ABSENCE
            continue
        verdict = classify_daily_suspend_coexistence(
            has_daily=bool(rows),
            suspend_rows=suspend.get(symbol, []),
            suspend_complete=suspend_complete,
        )
        if rows and not _require_columns(rows[0], DAILY_REQUIRED_FIELDS):
            _block(reasons, "DAILY_SCHEMA_INCOMPLETE")
            classes[symbol] = DAILY_UNKNOWN_ABSENCE
            continue
        if verdict["block_reason"]:
            _block(reasons, verdict["block_reason"])
        classes[symbol] = verdict["daily_class"]
    return classes


def _is_full_session_halt(rows: list[dict[str, Any]]) -> bool:
    verdict = classify_daily_suspend_coexistence(
        has_daily=True,
        suspend_rows=rows,
        suspend_complete=True,
    )
    return verdict["summary"]["full_session"]


def _is_intraday_only(rows: list[dict[str, Any]]) -> bool:
    verdict = classify_daily_suspend_coexistence(
        has_daily=True,
        suspend_rows=rows,
        suspend_complete=True,
    )
    return bool(verdict["summary"]["intraday"] and not verdict["summary"]["full_session"])


def _st_status(
    symbol: str,
    st_rows: dict[str, list[dict[str, Any]]],
    st_snapshot: SourceSnapshot,
    reasons: list[str],
) -> str:
    if st_snapshot.status != SOURCE_COMPLETE or st_snapshot.truncated:
        return ST_STATUS_UNKNOWN
    rows = st_rows.get(symbol, [])
    if len(rows) > 1:
        _block(reasons, "DUPLICATE_STOCK_ST")
        return ST_STATUS_UNKNOWN
    if not rows:
        return ST_STATUS_NON_ST
    kind = str(rows[0].get("type") or rows[0].get("type_name") or "").upper()
    if kind in {"", "NORMAL", "NON_ST", "N"}:
        return ST_STATUS_NON_ST
    return ST_STATUS_ST


def evaluate_completeness(
    session_date: date,
    provider: ForwardEvidenceDataProvider,
    *,
    created_at: str | None = None,
    code_hash: str = "phase-c",
    git_head: str = "phase-c",
) -> dict[str, Any]:
    reasons: list[str] = []
    warnings: list[str] = []
    sources: dict[str, SourceSnapshot] = {}
    source_statuses: dict[str, str] = {}
    source_hashes: dict[str, str] = {}
    for name in REQUIRED_SOURCES:
        snap = provider.load_source(name, session_date)
        sources[name] = snap
        source_statuses[f"{name}_status"] = snap.status
        source_hashes[f"{name}_hash"] = snapshot_hash(snap)
        if name in BLOCKING_SOURCES and snap.status != SOURCE_COMPLETE:
            _block(reasons, f"{name.upper()}_{snap.status}")
        elif name in NON_BLOCKING_SOURCES and snap.status != SOURCE_COMPLETE:
            warnings.append(f"{name}_not_complete:{snap.status}")

    if sources["stock_st"].truncated or (
        sources["stock_st"].status == SOURCE_COMPLETE
        and len(sources["stock_st"].rows) >= STOCK_ST_ROW_CAP
    ):
        _block(reasons, "STOCK_ST_TRUNCATION")
        source_statuses["stock_st_status"] = SOURCE_PARTIAL

    session = resolve_session(session_date, sources["trade_cal"])
    if session["kind"] == SESSION_UNKNOWN_CALENDAR:
        _block(reasons, session["reason"] or SESSION_UNKNOWN_CALENDAR)
        return _result(
            session_date,
            GATE_BLOCKED,
            session,
            source_statuses,
            source_hashes,
            reasons,
            warnings,
            created_at,
            code_hash,
            git_head,
        )
    if session["kind"] == SESSION_NON_TRADING:
        return _result(
            session_date,
            GATE_PASS,
            session,
            source_statuses,
            source_hashes,
            [],
            ["NON_TRADING_DAY_NO_EVIDENCE"],
            created_at,
            code_hash,
            git_head,
            extra={"no_evidence": True},
        )

    universe = build_asof_universe(session_date, sources["stock_basic"])
    if not universe["asof_ok"]:
        _block(reasons, universe["reason"] or "STOCK_BASIC_ASOF_UNPROVEN")
    if universe["malformed_symbols"]:
        warnings.append("malformed_master_symbols_filtered:" + ",".join(universe["malformed_symbols"]))
    if universe["excluded_unknown_list_date"]:
        _block(reasons, "UNKNOWN_LIST_DATE")

    daily_idx = _index_by_symbol(sources["daily"], session_date, date_field="trade_date", reasons=reasons)
    adj_idx = _index_by_symbol(sources["adj_factor"], session_date, date_field="trade_date", reasons=reasons)
    basic_reasons: list[str] = []
    basic_idx = _index_by_symbol(
        sources["daily_basic"], session_date, date_field="trade_date", reasons=basic_reasons,
    )
    if basic_reasons:
        warnings.append("daily_basic_quality:" + ",".join(basic_reasons))
    st_idx = _index_by_symbol(sources["stock_st"], session_date, date_field="trade_date", reasons=reasons)
    sus_idx = _index_by_symbol(sources["suspend_d"], session_date, date_field="trade_date", reasons=reasons)

    for mapping, label in (
        (daily_idx, "DAILY"),
        (adj_idx, "ADJ_FACTOR"),
        (st_idx, "STOCK_ST"),
    ):
        if any(len(rows) > 1 for rows in mapping.values()):
            _block(reasons, f"DUPLICATE_{label}_SYMBOL")
    if any(has_identical_suspend_events(rows) for rows in sus_idx.values()):
        _block(reasons, "DUPLICATE_SUSPEND_D_SYMBOL")

    suspend_complete = sources["suspend_d"].status == SOURCE_COMPLETE and not sources["suspend_d"].truncated
    classes = _classify_daily(
        universe=universe["expected_symbols"],
        daily=daily_idx,
        suspend=sus_idx,
        suspend_complete=suspend_complete,
        reasons=reasons,
    )
    present = [sym for sym, kind in classes.items() if kind == DAILY_PRESENT]
    legitimate = [sym for sym, kind in classes.items() if kind == DAILY_LEGITIMATE_ABSENCE]
    unknown = [sym for sym, kind in classes.items() if kind == DAILY_UNKNOWN_ABSENCE]
    if unknown:
        _block(reasons, "DAY_EVIDENCE_BLOCKED")

    for symbol in present:
        rows = adj_idx.get(symbol, [])
        if len(rows) != 1 or not _require_columns(rows[0], ADJ_REQUIRED_FIELDS):
            _block(reasons, "ADJ_FACTOR_MISSING")

    st_known = 0
    for symbol in universe["expected_symbols"]:
        status = _st_status(symbol, st_idx, sources["stock_st"], reasons)
        if status == ST_STATUS_UNKNOWN:
            _block(reasons, "ST_UNKNOWN")
        else:
            st_known += 1

    duplicate_count = sum(1 for rows in daily_idx.values() if len(rows) > 1)
    conflict_count = sum(
        1
        for symbol in present
        if _is_full_session_halt(sus_idx.get(symbol, []))
    )
    if conflict_count:
        _block(reasons, "DATA_CONFLICT")
    intraday_accepted = [
        symbol for symbol in present if _is_intraday_only(sus_idx.get(symbol, []))
    ]

    if (
        universe["universe_count"] >= SANITY_EMPTY_DAILY_UNIVERSE_MIN
        and len(present) == 0
        and "UNKNOWN_ABSENCE" not in reasons
    ):
        _block(reasons, "SANITY_EMPTY_DAILY")

    classified = len(present) + len(legitimate) + len(unknown)
    if universe["asof_ok"] and classified != universe["universe_count"]:
        _block(reasons, "UNIVERSE_CLASSIFICATION_GAP")

    status = GATE_BLOCKED if reasons else GATE_PASS
    extra = {
        "universe": {
            "expected_symbols": universe["expected_symbols"],
            "excluded_not_yet_listed": universe["excluded_not_yet_listed"],
            "excluded_already_delisted": universe["excluded_already_delisted"],
            "universe_count": universe["universe_count"],
            "snapshot_hash": universe["snapshot_hash"],
            "delist_rule": universe["delist_rule"],
            "universe_mode": universe.get("universe_mode"),
            "list_status_used": universe.get("list_status_used", False),
            "historical_snapshot": universe.get("historical_snapshot", False),
        },
        "intraday_suspend_accepted": intraday_accepted,
        "listed_without_daily": sorted(legitimate + unknown),
        "legitimate_absences": legitimate,
        "unknown_absences": unknown,
        "daily_basic_count": sum(1 for rows in basic_idx.values() if rows),
        "adj_factor_count": sum(1 for rows in adj_idx.values() if rows),
        "suspended_count": len(legitimate),
        "daily_basic_required": False,
        "daily_basic_dependency": "NOT_REQUIRED_FOR_S9_D2_FORWARD_V1",
    }
    return _result(
        session_date,
        status,
        session,
        source_statuses,
        source_hashes,
        reasons,
        warnings,
        created_at,
        code_hash,
        git_head,
        universe_count=universe["universe_count"],
        daily_present=len(present),
        legitimate_absence_count=len(legitimate),
        unknown_absence_count=len(unknown),
        st_known_count=st_known,
        duplicate_count=duplicate_count,
        conflict_count=conflict_count,
        extra=extra,
    )


def _result(
    session_date: date,
    status: str,
    session: dict[str, Any],
    source_statuses: dict[str, str],
    source_hashes: dict[str, str],
    reasons: list[str],
    warnings: list[str],
    created_at: str | None,
    code_hash: str,
    git_head: str,
    *,
    universe_count: int = 0,
    daily_present: int = 0,
    legitimate_absence_count: int = 0,
    unknown_absence_count: int = 0,
    st_known_count: int = 0,
    duplicate_count: int = 0,
    conflict_count: int = 0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if status == GATE_BLOCKED and not reasons:
        reasons = ["BLOCKED"]
    payload = {
        "session_date": session_date.isoformat(),
        "status": status,
        "is_trading_session": bool(session.get("is_trading_session")),
        "session_kind": session.get("kind"),
        "source_statuses": source_statuses,
        "source_hashes": source_hashes,
        "universe_count": universe_count,
        "daily_present": daily_present,
        "legitimate_absence_count": legitimate_absence_count,
        "unknown_absence_count": unknown_absence_count,
        "st_known_count": st_known_count,
        "duplicate_count": duplicate_count,
        "conflict_count": conflict_count,
        "blocking_reasons": list(reasons),
        "warnings": list(warnings),
        "created_at": created_at or utc_now(),
        "code_hash": code_hash,
        "git_head": git_head,
    }
    if extra:
        payload.update(extra)
    return payload


def require_complete_session(result: dict[str, Any]) -> dict[str, Any]:
    if result.get("status") != GATE_PASS:
        raise ForwardEvidenceCompletenessError(result)
    return result


def require_trading_complete_session(result: dict[str, Any]) -> dict[str, Any]:
    require_complete_session(result)
    if not result.get("is_trading_session"):
        raise ForwardEvidenceCompletenessError({**result, "blocking_reasons": ["NOT_A_TRADING_SESSION"]})
    return result

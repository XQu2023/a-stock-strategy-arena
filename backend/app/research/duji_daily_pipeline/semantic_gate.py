"""Candidate semantic gate and same-date PERF enrichment classification."""
from __future__ import annotations

from collections import Counter
from datetime import date
from typing import Any

from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.duji_publisher.constants import APPROVED_IDENTITY, PRACTICAL_SPEC_ID
from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.constants import (
    APPROVED_PRACTICAL_SPEC_HASH,
    APPROVED_S9_ENGINE_HASH,
    APPROVED_S9_SPEC_HASH,
)

ALLOWED_SAME_DATE_SIGNAL_FIELDS = frozenset({"performance", "evidence_status"})
ALLOWED_SAME_DATE_TOP = frozenset({"snapshot_id", "published_at", "signals"})


def _selection(row: dict[str, Any]) -> dict[str, Any]:
    value = row.get("selection")
    return value if isinstance(value, dict) else {}


def _path(row: dict[str, Any], key: str) -> dict[str, Any]:
    performance = row.get("performance") if isinstance(row.get("performance"), dict) else {}
    path = performance.get("observation_path") if isinstance(performance.get("observation_path"), dict) else {}
    item = path.get(key) if isinstance(path.get(key), dict) else {}
    return item


def assert_strategy_identity(snapshot: dict[str, Any]) -> None:
    for row in snapshot.get("signals") or []:
        selection = _selection(row)
        if str(selection.get("spec_id") or "") != PRACTICAL_SPEC_ID:
            raise PipelineStop("STRATEGY_SPEC_CHANGED", "spec_id is not S9-PRACTICAL-V1")
        if str(selection.get("s9_spec_hash") or selection.get("spec_hash") or "") not in {
            APPROVED_S9_SPEC_HASH,
            APPROVED_IDENTITY.get("s9_spec_hash", APPROVED_S9_SPEC_HASH),
        }:
            if str(selection.get("s9_spec_hash") or "") != APPROVED_S9_SPEC_HASH:
                raise PipelineStop("STRATEGY_SPEC_CHANGED", "s9_spec_hash mismatch")
        if str(selection.get("engine_hash") or "") != APPROVED_S9_ENGINE_HASH:
            raise PipelineStop("STRATEGY_SPEC_CHANGED", "engine_hash mismatch")
        if str(selection.get("practical_spec_hash") or "") != APPROVED_PRACTICAL_SPEC_HASH:
            raise PipelineStop("STRATEGY_SPEC_CHANGED", "practical_spec_hash mismatch")


def validate_candidate(
    snapshot: dict[str, Any],
    *,
    as_of_session: str,
    calendar: TradingCalendar | None = None,
    latest_perf_session: str | None = None,
    fe_completeness_pass: bool = True,
) -> dict[str, Any]:
    if str(snapshot.get("as_of_session") or "") != as_of_session:
        raise PipelineStop("PUBLISHER_GATE_FAIL", "snapshot as_of_session mismatch")
    if snapshot.get("gate") != "PASS":
        raise PipelineStop("PUBLISHER_GATE_FAIL", "snapshot.gate is not PASS")
    signals = list(snapshot.get("signals") or [])
    today_ids = [str(item) for item in snapshot.get("today_signal_ids") or []]
    ids = [str(row.get("signal_id") or "") for row in signals]
    if any(not item for item in ids):
        raise PipelineStop("SIGNAL_IDENTITY", "blank signal_id")
    if len(ids) != len(set(ids)):
        raise PipelineStop("SIGNAL_IDENTITY", "duplicate signal_id")
    expected_today = [str(row.get("signal_id") or "") for row in signals if str(row.get("signal_date") or "") == as_of_session]
    if today_ids != expected_today:
        raise PipelineStop("TODAY_HISTORY_SEMANTIC", "Today must equal today_signal_ids / same-date signal ids")
    pairs = [(str(row.get("symbol") or ""), str(row.get("signal_date") or "")) for row in signals]
    # Independent repeats allowed; (symbol, date) may not collapse distinct signal_ids.
    by_pair: dict[tuple[str, str], list[str]] = {}
    for row in signals:
        key = (str(row.get("symbol") or ""), str(row.get("signal_date") or ""))
        by_pair.setdefault(key, []).append(str(row.get("signal_id") or ""))
    for key, values in by_pair.items():
        if len(values) != len(set(values)):
            raise PipelineStop("SYMBOL_DEDUPE", f"symbol dedupe at {key}")
    assert_strategy_identity(snapshot)
    if today_ids == [] and not fe_completeness_pass:
        raise PipelineStop("NO_SIGNAL_WITHOUT_COMPLETENESS", "zero-signal requires FE completeness PASS")
    current_sessions = []
    for row in signals:
        current = _path(row, "current")
        status = str(current.get("status") or "")
        session = str(current.get("session") or "")
        if status == "observed" and session:
            if session > as_of_session:
                raise PipelineStop("CURRENT_AFTER_AS_OF", f"CURRENT {session} after as_of {as_of_session}")
            if latest_perf_session and session > latest_perf_session:
                raise PipelineStop("CURRENT_AFTER_PERF", f"CURRENT {session} after accepted PERF {latest_perf_session}")
            current_sessions.append(session)
        evidence = str(row.get("evidence_status") or "")
        if evidence not in {"", "PERFORMANCE_OBSERVED", "D1_RECORDED"}:
            if "UNAVAIL" in evidence or "SUSPEND" in evidence:
                raise PipelineStop("FALSE_UNAVAILABLE", f"unexpected evidence_status={evidence}")
        d5 = _path(row, "d5")
        if str(d5.get("status") or "") == "observed" and calendar is not None:
            signal_day = date.fromisoformat(str(row.get("signal_date")))
            due = calendar.offset(signal_day, 5)
            if due is not None and due.isoformat() > as_of_session:
                raise PipelineStop("FABRICATED_OBSERVATION", "D5 observed before it is due")
    history_ids = [item for item in ids if item not in set(today_ids)]
    return {
        "ok": True,
        "signal_count": len(ids),
        "today_signal_count": len(today_ids),
        "history_count": len(history_ids),
        "current_observed": sum(1 for row in signals if str(_path(row, "current").get("status") or "") == "observed"),
        "d2_observed": sum(1 for row in signals if str(_path(row, "d2").get("status") or "") == "observed"),
        "d3_observed": sum(1 for row in signals if str(_path(row, "d3").get("status") or "") == "observed"),
        "d5_observed": sum(1 for row in signals if str(_path(row, "d5").get("status") or "") == "observed"),
        "d5_pending": sum(1 for row in signals if str(_path(row, "d5").get("status") or "") == "pending"),
        "performance_observed": sum(1 for row in signals if row.get("evidence_status") == "PERFORMANCE_OBSERVED"),
    }


def _walk(old: Any, new: Any, prefix: str = "") -> list[tuple[str, str, Any, Any]]:
    if type(old) is not type(new):
        return [(prefix, "TYPE", type(old).__name__, type(new).__name__)]
    if isinstance(old, dict):
        diffs: list[tuple[str, str, Any, Any]] = []
        for key in sorted(set(old) | set(new)):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in old:
                diffs.append((path, "ADDED", None, type(new[key]).__name__))
            elif key not in new:
                diffs.append((path, "REMOVED", type(old[key]).__name__, None))
            else:
                diffs.extend(_walk(old[key], new[key], path))
        return diffs
    if isinstance(old, list):
        diffs = []
        for idx, (left, right) in enumerate(zip(old, new)):
            diffs.extend(_walk(left, right, f"{prefix}[{idx}]"))
        if len(old) != len(new):
            diffs.append((prefix, "LEN", len(old), len(new)))
        return diffs
    if old != new:
        return [(prefix, "CHG", old, new)]
    return []


def classify_same_date_diff(existing: dict[str, Any], candidate: dict[str, Any]) -> str:
    old_ids = [str(row.get("signal_id") or "") for row in existing.get("signals") or []]
    new_ids = [str(row.get("signal_id") or "") for row in candidate.get("signals") or []]
    if set(old_ids) != set(new_ids):
        raise PipelineStop("SAME_DATE_SNAPSHOT_SEMANTIC_CONFLICT", "signal identity set changed")
    if list(existing.get("today_signal_ids") or []) != list(candidate.get("today_signal_ids") or []):
        raise PipelineStop("SAME_DATE_SNAPSHOT_SEMANTIC_CONFLICT", "today_signal_ids changed")
    assert_strategy_identity(existing)
    assert_strategy_identity(candidate)
    old_by = {str(row.get("signal_id")): row for row in existing.get("signals") or []}
    new_by = {str(row.get("signal_id")): row for row in candidate.get("signals") or []}
    old_perf = 0
    new_perf = 0
    for sid in old_ids:
        old = old_by[sid]
        new = new_by[sid]
        for key in ("signal_id", "symbol", "signal_date", "name"):
            if old.get(key) != new.get(key):
                raise PipelineStop("SAME_DATE_SNAPSHOT_SEMANTIC_CONFLICT", f"{key} changed")
        if old.get("entry") != new.get("entry"):
            raise PipelineStop("SAME_DATE_SNAPSHOT_SEMANTIC_CONFLICT", "entry identity changed")
        if _selection(old) != _selection(new):
            raise PipelineStop("SAME_DATE_SNAPSHOT_SEMANTIC_CONFLICT", "strategy/spec identity changed")
        if old.get("performance"):
            old_perf += 1
            if not new.get("performance"):
                raise PipelineStop("SAME_DATE_SNAPSHOT_SEMANTIC_CONFLICT", "PERF evidence deleted")
        if new.get("performance"):
            new_perf += 1
        keys = set(old) | set(new)
        for key in keys:
            if key in {"signal_id", "symbol", "signal_date", "name", "selection", "entry", "performance", "evidence_status"}:
                continue
            if old.get(key) != new.get(key):
                raise PipelineStop("SAME_DATE_SNAPSHOT_SEMANTIC_CONFLICT", f"disallowed field {key}")
    top_changed = {
        key
        for key in set(existing) | set(candidate)
        if key != "signals" and existing.get(key) != candidate.get(key)
    }
    if top_changed - ALLOWED_SAME_DATE_TOP:
        raise PipelineStop("SAME_DATE_SNAPSHOT_SEMANTIC_CONFLICT", f"disallowed top-level {sorted(top_changed)}")
    if new_perf < old_perf:
        raise PipelineStop("SAME_DATE_SNAPSHOT_SEMANTIC_CONFLICT", "weaker PERF evidence")
    return "PERF_ENRICHMENT_ONLY"


def coverage(snapshot: dict[str, Any]) -> dict[str, int]:
    signals = list(snapshot.get("signals") or [])
    return {
        "signal_count": len(signals),
        "today_signal_count": len(snapshot.get("today_signal_ids") or []),
        "current": sum(1 for row in signals if str(_path(row, "current").get("status") or "") == "observed"),
        "d2": sum(1 for row in signals if str(_path(row, "d2").get("status") or "") == "observed"),
        "d3": sum(1 for row in signals if str(_path(row, "d3").get("status") or "") == "observed"),
        "d5_observed": sum(1 for row in signals if str(_path(row, "d5").get("status") or "") == "observed"),
        "d5_pending": sum(1 for row in signals if str(_path(row, "d5").get("status") or "") == "pending"),
        "performance_observed": sum(1 for row in signals if row.get("evidence_status") == "PERFORMANCE_OBSERVED"),
    }


def independent_repeats(snapshot: dict[str, Any]) -> dict[str, int]:
    counts = Counter(str(row.get("symbol") or "") for row in snapshot.get("signals") or [])
    return {symbol: n for symbol, n in counts.items() if n > 1}

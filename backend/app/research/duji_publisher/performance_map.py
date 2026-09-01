"""Map accepted PERFORMANCE_OBSERVED events into the public V1 performance object.

Read-only. Never recomputes returns. Never writes the PERF vault.
Peak is derived for the snapshot only.
"""
from __future__ import annotations

from typing import Any

from app.research.duji_publisher.errors import RejectedError
from app.research.forward_evidence.constants import SPEC_PERF_DAILY
from app.research.forward_evidence.performance import peak_from_observations

PUBLIC_PERFORMANCE_KEYS = (
    "as_of_session",
    "recorded_at",
    "close",
    "return_from_entry",
    "peak_return_from_entry",
    "peak_session",
)


def _values(event: dict[str, Any]) -> dict[str, Any]:
    inner = event.get("values")
    return inner if isinstance(inner, dict) else {}


def _fail_binding(message: str, **details: Any) -> None:
    raise RejectedError("REJECT_SOURCE_CONFLICT", message, **details)


def public_signal_ids_by_symbol(signals: list[dict[str, Any]]) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = {}
    for row in signals:
        symbol = str(row.get("symbol") or "")
        signal_id = str(row.get("signal_id") or "")
        if not symbol or not signal_id:
            continue
        mapping.setdefault(symbol, set()).add(signal_id)
    return mapping


def observations_for_public_signal(
    row: dict[str, Any],
    accepted: list[dict[str, Any]],
    *,
    as_of_session: str,
    signal_ids_by_symbol: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    signal_id = str(row.get("signal_id") or "")
    symbol = str(row.get("symbol") or "")
    allowed = (signal_ids_by_symbol or {}).get(symbol) or {signal_id}
    related: list[dict[str, Any]] = []
    for event in accepted:
        if event.get("event_type") != "PERFORMANCE_OBSERVED":
            continue
        values = _values(event)
        obs = str(values.get("observation_session") or "")
        if not obs or obs > as_of_session:
            continue
        event_symbol = str(event.get("symbol") or "")
        event_signal = str(values.get("signal_event_id") or "")
        if event_signal != signal_id:
            if event_symbol == symbol and event_signal not in allowed:
                _fail_binding(
                    "performance signal_event_id does not match public SIGNAL",
                    symbol=symbol,
                    signal_id=signal_id,
                    performance_signal_event_id=event_signal,
                )
            continue
        related.append(event)
    return related


def public_performance_for_signal(
    row: dict[str, Any],
    accepted: list[dict[str, Any]],
    *,
    as_of_session: str,
    signal_ids_by_symbol: dict[str, set[str]] | None = None,
) -> dict[str, Any] | None:
    related = observations_for_public_signal(
        row,
        accepted,
        as_of_session=as_of_session,
        signal_ids_by_symbol=signal_ids_by_symbol,
    )
    if not related:
        return None

    signal_id = str(row.get("signal_id") or "")
    symbol = str(row.get("symbol") or "")
    entry = row.get("entry") if isinstance(row.get("entry"), dict) else {}
    public_entry_id = entry.get("entry_event_id")
    if entry.get("status") != "D1_RECORDED" or not public_entry_id:
        _fail_binding(
            "accepted PERFORMANCE requires a public D1_RECORDED ENTRY",
            signal_id=signal_id,
        )

    by_session: dict[str, list[dict[str, Any]]] = {}
    for event in related:
        if event.get("spec_id") != SPEC_PERF_DAILY:
            _fail_binding(
                "performance spec_id is not S9-PERF-DAILY-V1",
                spec_id=event.get("spec_id"),
                signal_id=signal_id,
            )
        if str(event.get("symbol") or "") != symbol:
            _fail_binding(
                "performance symbol does not match public SIGNAL",
                symbol=symbol,
                performance_symbol=event.get("symbol"),
            )
        values = _values(event)
        if str(values.get("signal_event_id") or "") != signal_id:
            _fail_binding("performance signal_event_id does not match public SIGNAL", signal_id=signal_id)
        if str(values.get("entry_event_id") or "") != str(public_entry_id):
            _fail_binding(
                "performance entry_event_id does not match public ENTRY",
                signal_id=signal_id,
                entry_event_id=public_entry_id,
                performance_entry_event_id=values.get("entry_event_id"),
            )
        obs = str(values.get("observation_session") or "")
        by_session.setdefault(obs, []).append(event)

    for obs, items in by_session.items():
        if len(items) > 1:
            _fail_binding(
                "multiple PERFORMANCE observations for the same session",
                signal_id=signal_id,
                observation_session=obs,
            )

    latest = max(by_session)
    close_event = by_session[latest][0]
    close_values = _values(close_event)
    peak = peak_from_observations(related)
    if peak is None:
        _fail_binding("unable to derive peak from accepted PERFORMANCE", signal_id=signal_id)

    return {
        "as_of_session": as_of_session,
        "recorded_at": str(close_event.get("created_at") or ""),
        "close": close_values["raw_close"],
        "return_from_entry": close_values["return_from_entry_close"],
        "peak_return_from_entry": peak["peak_return_from_entry"],
        "peak_session": peak["peak_session"],
    }

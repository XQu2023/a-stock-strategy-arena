"""Map accepted PERFORMANCE_OBSERVED events into the public V1 performance object.

Read-only. Never recomputes returns. Never writes the PERF vault.
Peak is derived for the snapshot only.
Observation path is derived from accepted PERF events plus the A-share
trading calendar. Horizons are trading sessions after signal date T:
d1=offset(T,1), d2=offset(T,2), d3=offset(T,3), d5=offset(T,5).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from app.research.duji_publisher.errors import RejectedError
from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.constants import SPEC_PERF_DAILY
from app.research.forward_evidence.dates import parse_ymd
from app.research.forward_evidence.performance import peak_from_observations

PUBLIC_PERFORMANCE_KEYS = (
    "as_of_session",
    "recorded_at",
    "close",
    "return_from_entry",
    "peak_return_from_entry",
    "peak_session",
    "observation_path",
)

# Signal-date D+n → PERF trading_days_since_entry. Entry is D+1 (tds=0).
_PATH_HORIZONS = (("d2", 2, 1), ("d3", 3, 2), ("d5", 5, 4))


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


def load_publisher_calendar(vault_root: Path | None) -> TradingCalendar | None:
    if vault_root is None:
        return None
    path = Path(vault_root) / "raw" / "trade_cal.parquet"
    if not path.is_file():
        return None
    try:
        import polars as pl
    except ImportError:
        return None
    frame = pl.read_parquet(path)
    rows = frame.to_dicts()
    if not rows:
        return None
    return TradingCalendar(rows)


def _session_text(value: object) -> str:
    parsed = parse_ymd(value)
    if parsed is not None:
        return parsed.isoformat()
    text = str(value or "").strip()
    return text[:10] if len(text) >= 10 else text


def _events_by_tds(related: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for event in related:
        values = _values(event)
        tds = values.get("trading_days_since_entry")
        if isinstance(tds, int) and tds not in out:
            out[tds] = event
    return out


def _pending_node() -> dict[str, Any]:
    return {"status": "pending"}


def _horizon_session(calendar: TradingCalendar | None, signal_date: object, n: int) -> str | None:
    if calendar is None:
        return None
    day = parse_ymd(signal_date)
    if day is None:
        return None
    got = calendar.offset(day, n)
    return got.isoformat() if got is not None else None


def observation_path_for_signal(
    row: dict[str, Any],
    related: list[dict[str, Any]],
    *,
    as_of_session: str,
    calendar: TradingCalendar | None = None,
) -> dict[str, Any]:
    entry = row.get("entry") if isinstance(row.get("entry"), dict) else {}
    as_of = parse_ymd(as_of_session)
    by_tds = _events_by_tds(related)
    signal_date = row.get("signal_date")

    d1: dict[str, Any] = _pending_node()
    if entry.get("status") == "D1_RECORDED" and isinstance(entry.get("raw_open"), (int, float)):
        d1 = {
            "status": "observed",
            "session": _session_text(entry.get("entry_session")),
            "raw_open": entry["raw_open"],
        }

    path: dict[str, Any] = {"d1": d1}
    later_tds = set(by_tds)
    for key, horizon_n, tds in _PATH_HORIZONS:
        event = by_tds.get(tds)
        expected = _horizon_session(calendar, signal_date, horizon_n)
        expected_day = parse_ymd(expected) if expected else None
        if event is not None:
            values = _values(event)
            path[key] = {
                "status": "observed",
                "session": _session_text(values.get("observation_session")),
                "return_from_entry": values["return_from_entry_close"],
            }
            continue
        mature = False
        if expected_day is not None and as_of is not None and expected_day <= as_of:
            mature = True
        elif expected_day is None and any(item > tds for item in later_tds):
            mature = True
        if mature:
            node: dict[str, Any] = {"status": "unavailable"}
            if expected:
                node["session"] = expected
            path[key] = node
        else:
            path[key] = _pending_node()

    current: dict[str, Any] = _pending_node()
    if related:
        latest = max(related, key=lambda event: _session_text(_values(event).get("observation_session")))
        values = _values(latest)
        current = {
            "status": "observed",
            "session": _session_text(values.get("observation_session")),
            "return_from_entry": values["return_from_entry_close"],
        }
    path["current"] = current
    return path


def public_performance_for_signal(
    row: dict[str, Any],
    accepted: list[dict[str, Any]],
    *,
    as_of_session: str,
    signal_ids_by_symbol: dict[str, set[str]] | None = None,
    calendar: TradingCalendar | None = None,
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
        "observation_path": observation_path_for_signal(
            row,
            related,
            as_of_session=as_of_session,
            calendar=calendar,
        ),
    }

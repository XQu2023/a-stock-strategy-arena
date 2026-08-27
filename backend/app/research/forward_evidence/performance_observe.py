"""Read-only Historical Performance observer. Default write=False."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from app.research.duji_publisher.errors import RejectedError
from app.research.duji_publisher.gate import commit_for_session, events_in_commit, gate_session
from app.research.duji_publisher.reader import load_all_events, load_commits
from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.completeness import snapshot_hash
from app.research.forward_evidence.constants import SOURCE_COMPLETE
from app.research.forward_evidence.data_provider import SourceSnapshot
from app.research.forward_evidence.dates import parse_ymd, yyyymmdd
from app.research.forward_evidence.events import normalize_event
from app.research.forward_evidence.live_fetch import snapshots_from_fetch
from app.research.forward_evidence.paths import production_vault_root
from app.research.forward_evidence.performance import (
    PerformanceContractError,
    observation_values,
    performance_payload,
    trading_days_since_entry,
)
from app.research.forward_evidence.vault import ForwardEvidenceVault

VINTAGE_SOURCES = ("daily", "adj_factor")


class ObservationVintageUnprovenError(RuntimeError):
    """Observation-day source rows cannot be proven against the accepted snapshot."""


class ProductionObservationWriteBlockedError(RuntimeError):
    """PERFORMANCE events must not be written to the production vault in this phase."""


@dataclass
class ObserveResult:
    observation_session: str
    status: str
    reason: str = ""
    observations: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[dict[str, Any]] = field(default_factory=list)
    vintage: dict[str, Any] = field(default_factory=dict)
    wrote: bool = False


def _finite_float(value: object) -> float | None:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _rows_for(snapshot: SourceSnapshot, symbol: str, session: date) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in snapshot.rows:
        if str(row.get("ts_code") or "").strip() != symbol:
            continue
        parsed = parse_ymd(row.get("trade_date"))
        if parsed == session:
            out.append(row)
    return out


def load_observation_snapshots(vault_root: Path, session: date) -> dict[str, SourceSnapshot]:
    dest = Path(vault_root) / "raw"
    ymd = yyyymmdd(session)
    frames: dict[str, Any] = {}
    day_frames: dict[tuple[str, date], Any] = {}
    try:
        import polars as pl
    except ImportError as exc:
        raise ObservationVintageUnprovenError("polars unavailable; cannot load observation snapshots") from exc
    cal_path = dest / "trade_cal.parquet"
    basic_path = dest / "stock_basic.parquet"
    if cal_path.is_file():
        frames["trade_cal"] = pl.read_parquet(cal_path)
    if basic_path.is_file():
        frames["stock_basic"] = pl.read_parquet(basic_path)
    for name in ("daily", "adj_factor", "daily_basic", "stock_st", "suspend_d"):
        path = dest / f"{name}_{ymd}.parquet"
        if path.is_file():
            day_frames[(name, session)] = pl.read_parquet(path)
    if ("daily", session) not in day_frames or ("adj_factor", session) not in day_frames:
        raise ObservationVintageUnprovenError(
            f"missing observation-day parquet for {session.isoformat()} under {dest}"
        )
    snaps = snapshots_from_fetch(session, {"frames": frames, "day_frames": day_frames}, calendar_days=[session])
    return {name: snaps[(name, session)] for name in ("trade_cal", "daily", "adj_factor") if (name, session) in snaps}


def verify_observation_vintage(
    snapshot_event: dict[str, Any],
    snapshots: dict[str, SourceSnapshot],
) -> dict[str, Any]:
    stored = (snapshot_event.get("values") or {}).get("source_hashes") or {}
    proven: dict[str, str] = {}
    for name in VINTAGE_SOURCES:
        snap = snapshots.get(name)
        key = f"{name}_hash"
        expected = str(stored.get(key) or "")
        if snap is None or not expected:
            raise ObservationVintageUnprovenError(f"cannot prove {name} vintage: missing snapshot or accepted hash")
        if snap.status != SOURCE_COMPLETE:
            raise ObservationVintageUnprovenError(f"{name} snapshot is not COMPLETE")
        got = snapshot_hash(snap)
        if got != expected:
            raise ObservationVintageUnprovenError(
                f"{name} snapshot_hash {got} != accepted SOURCE_SNAPSHOT {expected}"
            )
        proven[key] = got
    cal = snapshots.get("trade_cal")
    cal_expected = str(stored.get("trade_cal_hash") or "")
    if cal is not None and cal_expected:
        cal_got = snapshot_hash(cal)
        if cal_got != cal_expected:
            raise ObservationVintageUnprovenError(
                f"trade_cal snapshot_hash {cal_got} != accepted SOURCE_SNAPSHOT {cal_expected}"
            )
        proven["trade_cal_hash"] = cal_got
    return {
        "proven": True,
        "source_hashes": proven,
        "source_snapshot_hash": str(snapshot_event.get("source_snapshot_hash") or ""),
        "source_snapshot_event_id": str(snapshot_event.get("content_sha256") or ""),
    }


def _observation_commit_context(vault_root: Path, observation_session: str) -> dict[str, Any] | None:
    events_by_hash = load_all_events(vault_root)
    commits = load_commits(vault_root)
    session_id = f"FE-{observation_session}"
    try:
        commit = commit_for_session(commits, session_id)
        if commit is None:
            return None
        events = events_in_commit(commit, events_by_hash)
        gated = gate_session(vault_root=vault_root, commit=commit, events=events)
    except (RejectedError, ValueError):
        return None
    snapshot_events = [event for event in events if event.get("event_type") == "SOURCE_SNAPSHOT_RECORDED"]
    if len(snapshot_events) != 1:
        return None
    accepted: set[str] = set()
    for row in commits:
        for digest in row.get("event_hashes") or []:
            accepted.add(str(digest))
    return {
        "commit": gated["commit"],
        "events": gated["events"],
        "snapshot_event": snapshot_events[0],
        "events_by_hash": events_by_hash,
        "accepted": accepted,
    }


def _accepted_pairs(context: dict[str, Any]) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], list[dict[str, Any]]]:
    skipped: list[dict[str, Any]] = []
    accepted = context["accepted"]
    events_by_hash: dict[str, dict[str, Any]] = context["events_by_hash"]
    signals: dict[tuple[str, str], list[dict[str, Any]]] = {}
    entries: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for event in events_by_hash.values():
        digest = str(event.get("content_sha256") or "")
        if digest not in accepted:
            continue
        key = (str(event.get("signal_date") or ""), str(event.get("symbol") or ""))
        if event.get("event_type") == "SIGNAL_RECORDED" and key[1]:
            signals.setdefault(key, []).append(event)
        if event.get("event_type") == "ENTRY_RECORDED" and key[1]:
            entries.setdefault(key, []).append(event)
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for key, entry_rows in entries.items():
        if len(entry_rows) != 1:
            skipped.append({"symbol": key[1], "reason": "ENTRY_CONFLICT"})
            continue
        signal_rows = signals.get(key) or []
        if len(signal_rows) != 1:
            skipped.append({"symbol": key[1], "reason": "SIGNAL_NOT_ACCEPTED" if not signal_rows else "SIGNAL_CONFLICT"})
            continue
        pairs.append((signal_rows[0], entry_rows[0]))
    for key, signal_rows in signals.items():
        if key not in entries:
            skipped.append({"symbol": key[1], "reason": "ENTRY_NOT_ACCEPTED"})
    return pairs, skipped


def _observe_one(
    *,
    signal: dict[str, Any],
    entry: dict[str, Any],
    observation_session: date,
    snapshots: dict[str, SourceSnapshot],
    calendar: TradingCalendar | None,
    source_snapshot_hash: str,
) -> dict[str, Any] | str:
    entry_values = entry.get("values") or {}
    entry_adj_open = _finite_float(entry_values.get("adj_open"))
    entry_session = parse_ymd(entry_values.get("entry_session"))
    if entry_adj_open is None or entry_session is None:
        return "ENTRY_BASELINE_UNREADABLE"
    if observation_session < entry_session:
        return "OBSERVATION_BEFORE_ENTRY"
    days = trading_days_since_entry(
        entry_session=entry_session,
        observation_session=observation_session,
        calendar=calendar,
    )
    if days is None:
        return "TRADING_DAYS_UNRESOLVED"
    symbol = str(entry.get("symbol") or "")
    daily_rows = _rows_for(snapshots["daily"], symbol, observation_session)
    adj_rows = _rows_for(snapshots["adj_factor"], symbol, observation_session)
    if len(daily_rows) == 0:
        return "MISSING_BAR"
    if len(adj_rows) == 0:
        return "MISSING_ADJ_FACTOR"
    if len(daily_rows) != 1 or len(adj_rows) != 1:
        return "SOURCE_CONFLICT"
    raw_close = _finite_float(daily_rows[0].get("close"))
    raw_high = _finite_float(daily_rows[0].get("high"))
    adj_factor = _finite_float(adj_rows[0].get("adj_factor"))
    if raw_close is None or raw_high is None:
        return "NONFINITE_PRICE"
    if adj_factor is None:
        return "MISSING_ADJ_FACTOR"
    try:
        values = observation_values(
            observation_session=observation_session,
            entry_session=entry_session,
            entry_event_id=str(entry.get("content_sha256") or entry.get("event_id") or ""),
            entry_adj_open=entry_adj_open,
            raw_close=raw_close,
            raw_high=raw_high,
            adj_factor=adj_factor,
            trading_days_since_entry=days,
            source_snapshot_hash=source_snapshot_hash,
        )
    except PerformanceContractError:
        return "CONTRACT_FAILED"
    return performance_payload(
        signal_date=str(signal.get("signal_date") or ""),
        symbol=symbol,
        observation_session=observation_session,
        values=values,
        source_snapshot_hash=source_snapshot_hash,
    )


def observe_session(
    vault_root: Path,
    observation_session: date,
    *,
    snapshots: dict[str, SourceSnapshot] | None = None,
    write: bool = False,
    calendar: TradingCalendar | None = None,
) -> ObserveResult:
    """Generate PERFORMANCE_OBSERVED payloads. Never writes production vault."""
    session_text = observation_session.isoformat()
    context = _observation_commit_context(Path(vault_root), session_text)
    if context is None:
        return ObserveResult(observation_session=session_text, status="NO_OBSERVATION_DAY", reason="SESSION_NOT_TRUSTED")
    loaded = snapshots if snapshots is not None else load_observation_snapshots(Path(vault_root), observation_session)
    vintage = verify_observation_vintage(context["snapshot_event"], loaded)
    cal = calendar
    if cal is None and "trade_cal" in loaded:
        cal = TradingCalendar(list(loaded["trade_cal"].rows))
    pairs, skipped = _accepted_pairs(context)
    observations: list[dict[str, Any]] = []
    source_hash = str(context["snapshot_event"].get("source_snapshot_hash") or "")
    for signal, entry in pairs:
        result = _observe_one(
            signal=signal,
            entry=entry,
            observation_session=observation_session,
            snapshots=loaded,
            calendar=cal,
            source_snapshot_hash=source_hash,
        )
        if isinstance(result, str):
            skipped.append({"symbol": str(entry.get("symbol") or ""), "reason": result})
            continue
        observations.append(normalize_event(result))
    wrote = False
    if write:
        wrote = _write_observations(Path(vault_root), observations)
    return ObserveResult(
        observation_session=session_text,
        status="OBSERVED" if observations else "NO_OBSERVATION",
        reason="",
        observations=observations,
        skipped=skipped,
        vintage=vintage,
        wrote=wrote,
    )


def _write_observations(vault_root: Path, payloads: list[dict[str, Any]]) -> bool:
    if Path(vault_root).resolve() == production_vault_root().resolve():
        raise ProductionObservationWriteBlockedError(
            "PERFORMANCE_OBSERVED write to production vault is not authorized"
        )
    if not payloads:
        return False
    vault = ForwardEvidenceVault(vault_root)
    vault.ensure_layout()
    for payload in payloads:
        vault.append_event(payload)
    return True


def independent_return(*, raw: float, adj_factor: float, entry_adj_open: float) -> float:
    return (raw * adj_factor) / entry_adj_open - 1.0


def vault_fingerprint(vault_root: Path) -> dict[str, Any]:
    root = Path(vault_root)
    files = sorted(path for path in root.rglob("*") if path.is_file())
    digest_parts: list[str] = []
    performance_files = 0
    from app.research.forward_evidence.hashes import sha256_bytes, sha256_text

    for path in files:
        rel = path.relative_to(root).as_posix()
        body = path.read_bytes()
        digest_parts.append(f"{rel}:{sha256_bytes(body)}")
        if path.suffix == ".json" and b"PERFORMANCE_OBSERVED" in body:
            performance_files += 1
    return {
        "file_count": len(files),
        "fingerprint": sha256_text("\n".join(digest_parts)),
        "performance_observed_files": performance_files,
    }

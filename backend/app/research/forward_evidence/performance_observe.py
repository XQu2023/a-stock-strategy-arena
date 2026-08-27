"""Read-only Historical Performance observer. Default write=False."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.completeness import snapshot_hash
from app.research.forward_evidence.constants import SOURCE_COMPLETE
from app.research.forward_evidence.data_provider import SourceSnapshot
from app.research.forward_evidence.dates import parse_ymd, yyyymmdd
from app.research.forward_evidence.live_fetch import snapshots_from_fetch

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
    out = {name: snaps[(name, session)] for name in ("trade_cal", "daily", "adj_factor") if (name, session) in snaps}
    if ("suspend_d", session) in snaps:
        out["suspend_d"] = snaps[("suspend_d", session)]
    return out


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


def observe_session(
    vault_root: Path,
    observation_session: date,
    *,
    snapshots: dict[str, SourceSnapshot] | None = None,
    write: bool = False,
    calendar: TradingCalendar | None = None,
    perf_root: Path | None = None,
    created_at: str | None = None,
    git_head: str = "",
    production_authorized: bool = False,
    identity_reader=None,
) -> ObserveResult:
    """Compute observations. write=True requires an isolated perf_root; never writes FE."""
    from app.research.forward_evidence.performance_session import run_performance_session

    result = run_performance_session(
        Path(vault_root),
        observation_session,
        perf_root=perf_root,
        snapshots=snapshots,
        write=write,
        calendar=calendar,
        created_at=created_at,
        git_head=git_head,
        production_authorized=production_authorized,
        identity_reader=identity_reader,
    )
    if result.status == "SESSION_FAIL":
        status = "NO_OBSERVATION_DAY"
        reason = result.reason
        observations: list[dict[str, Any]] = []
    elif result.observations:
        status = "OBSERVED"
        reason = ""
        observations = result.observations
    else:
        status = "NO_OBSERVATION"
        reason = ""
        observations = []
    return ObserveResult(
        observation_session=result.observation_session,
        status=status,
        reason=reason,
        observations=observations,
        skipped=result.skipped,
        vintage=result.vintage,
        wrote=result.wrote,
    )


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

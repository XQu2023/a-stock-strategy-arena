"""Historical Performance Evidence V0. Synthetic tmp_path vaults only."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from app.research.forward_evidence.completeness import snapshot_hash
from app.research.forward_evidence.constants import (
    SOURCE_COMPLETE,
    SPEC_OUTCOME_D20,
    SPEC_PERF_DAILY,
)
from app.research.forward_evidence.data_provider import SourceSnapshot
from app.research.forward_evidence.events import DuplicateNaturalKeyError, normalize_event
from app.research.forward_evidence.performance import peak_from_observations
from app.research.forward_evidence.performance_observe import observe_session
from app.research.forward_evidence.performance_vault import PerformanceEvidenceVault

SIGNAL_DAY = "2026-08-25"
ENTRY_DAY = "2026-08-26"
NEXT_DAY = "2026-08-27"
SYMBOL = "301588.SZ"
ENTRY_ADJ_OPEN = 100.0
RAW_CLOSE = 11.0
RAW_HIGH = 12.0
ADJ_FACTOR = 2.0


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_event(vault: Path, payload: dict[str, Any]) -> dict[str, Any]:
    event = normalize_event(payload)
    stamp = str(event.get("signal_date") or "2026-01-01")
    dest = vault / "events" / stamp[0:4] / stamp[5:7] / f"{event['content_sha256']}.json"
    _write_json(dest, event)
    return event


def _commit(vault: Path, session_date: str, events: list[dict[str, Any]]) -> None:
    hashes = [event["content_sha256"] for event in events]
    payload = {
        "session_id": f"FE-{session_date}",
        "session_date": session_date,
        "event_hashes": hashes,
        "source_snapshot_hashes": ["snap"],
        "spec_hashes": [],
        "code_hash": "test",
        "git_head": "test",
        "committed_at": f"{session_date}T15:00:01+08:00",
        "session_committed_event": hashes[-1] if hashes else "",
    }
    _write_json(vault / "sessions" / session_date / f"FE-{session_date}" / "COMMIT.json", payload)


def _report(vault: Path, session_date: str, *, completeness: str = "PASS", source_hashes: dict[str, str]) -> None:
    body = {
        "session_date": session_date,
        "run_status": "SESSION_COMMITTED",
        "completeness": completeness,
        "protected_integrity_before": "37/37",
        "protected_integrity_after": "37/37",
        "violations": [],
        "session_status": "ACCEPTED",
        "runner": {"integrity": "OK", "session_status": "ACCEPTED", "violations": []},
        "source_snapshot_hashes": dict(source_hashes),
    }
    _write_json(vault / "daily_reports" / f"{session_date}_manual_live.json", body)


def _base_event(event_type: str, session_date: str, **overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "event_type": event_type,
        "created_at": f"{session_date}T15:00:00+08:00",
        "session_id": f"FE-{session_date}",
        "signal_date": session_date,
        "symbol": "",
        "spec_id": "",
        "spec_hash": "",
        "source_snapshot_hash": "snap",
        "observation_time": f"{session_date}T15:00:00+08:00",
        "values": {},
        "previous_event_id": None,
        "code_hash": "test",
        "git_head": "test",
        "status": "STAGED",
    }
    body.update(overrides)
    return body


def _daily_row(day: str, *, close: float = RAW_CLOSE, high: float = RAW_HIGH, symbol: str = SYMBOL) -> dict[str, Any]:
    return {
        "ts_code": symbol,
        "trade_date": day.replace("-", ""),
        "open": 10.0,
        "high": high,
        "low": 9.0,
        "close": close,
        "vol": 1.0,
        "amount": 1.0,
    }


def _adj_row(day: str, *, factor: float = ADJ_FACTOR, symbol: str = SYMBOL) -> dict[str, Any]:
    return {"ts_code": symbol, "trade_date": day.replace("-", ""), "adj_factor": factor}


def _cal_rows() -> tuple[dict[str, Any], ...]:
    return (
        {"cal_date": "20260825", "is_open": 1},
        {"cal_date": "20260826", "is_open": 1},
        {"cal_date": "20260827", "is_open": 1},
    )


def _snaps(day: str, *, close: float = RAW_CLOSE, high: float = RAW_HIGH, factor: float = ADJ_FACTOR) -> dict[str, SourceSnapshot]:
    return {
        "trade_cal": SourceSnapshot("trade_cal", SOURCE_COMPLETE, _cal_rows()),
        "daily": SourceSnapshot("daily", SOURCE_COMPLETE, (_daily_row(day, close=close, high=high),)),
        "adj_factor": SourceSnapshot("adj_factor", SOURCE_COMPLETE, (_adj_row(day, factor=factor),)),
    }


def _hashes(snaps: dict[str, SourceSnapshot]) -> dict[str, str]:
    return {
        "trade_cal_hash": snapshot_hash(snaps["trade_cal"]),
        "daily_hash": snapshot_hash(snaps["daily"]),
        "adj_factor_hash": snapshot_hash(snaps["adj_factor"]),
    }


def _snapshot_event(session_date: str, source_hashes: dict[str, str]) -> dict[str, Any]:
    return _base_event(
        "SOURCE_SNAPSHOT_RECORDED",
        session_date,
        created_at=f"{session_date}T00:00:02+08:00",
        observation_time=f"{session_date}T00:00:02+08:00",
        spec_id="SOURCE-SNAPSHOT",
        spec_hash="snap",
        source_snapshot_hash="snap",
        values={"source_hashes": dict(source_hashes), "source_statuses": {"daily_status": "COMPLETE"}, "evaluation": "FIRST_SEEN"},
    )


def _signal_event(symbol: str = SYMBOL) -> dict[str, Any]:
    return _base_event(
        "SIGNAL_RECORDED",
        SIGNAL_DAY,
        symbol=symbol,
        spec_id="S9-PRACTICAL-V1",
        observation_time=f"{SIGNAL_DAY}T15:00:00+08:00",
        values={"signal_date": SIGNAL_DAY, "symbol": symbol},
    )


def _entry_event(*, adj_open: float = ENTRY_ADJ_OPEN, accepted_symbol: str = SYMBOL) -> dict[str, Any]:
    return _base_event(
        "ENTRY_RECORDED",
        ENTRY_DAY,
        signal_date=SIGNAL_DAY,
        symbol=accepted_symbol,
        spec_id="S9-ENTRY-D1-OPEN",
        observation_time=f"{ENTRY_DAY}T15:00:00+08:00",
        values={
            "signal_date": SIGNAL_DAY,
            "entry_session": ENTRY_DAY,
            "symbol": accepted_symbol,
            "raw_open": 10.0,
            "adj_open": adj_open,
            "entry_rule": "D+1_OPEN",
        },
    )


def _opened(session_date: str) -> dict[str, Any]:
    return _base_event("SESSION_OPENED", session_date, values={"session_date": session_date})


def _committed(session_date: str) -> dict[str, Any]:
    return _base_event(
        "SESSION_COMMITTED",
        session_date,
        created_at=f"{session_date}T15:00:01+08:00",
        observation_time=f"{session_date}T15:00:01+08:00",
        values={"event_hashes": []},
    )


def _seed_observation_day(
    vault: Path,
    *,
    snaps: dict[str, SourceSnapshot] | None = None,
    completeness: str = "PASS",
    include_entry: bool = True,
    commit_entry: bool = True,
    extra_observation_events: list[dict[str, Any]] | None = None,
    adj_open: float = ENTRY_ADJ_OPEN,
) -> dict[str, Any]:
    snaps = snaps or _snaps(ENTRY_DAY)
    hashes = _hashes(snaps)
    signal = _write_event(vault, _signal_event())
    opened_sig = _write_event(vault, _opened(SIGNAL_DAY))
    committed_sig = _write_event(vault, _committed(SIGNAL_DAY))
    _commit(vault, SIGNAL_DAY, [opened_sig, signal, committed_sig])

    snap_ev = _write_event(vault, _snapshot_event(ENTRY_DAY, hashes))
    opened_obs = _write_event(vault, _opened(ENTRY_DAY))
    entry = _write_event(vault, _entry_event(adj_open=adj_open)) if include_entry else None
    extra = [_write_event(vault, payload) for payload in (extra_observation_events or [])]
    committed_obs = _write_event(vault, _committed(ENTRY_DAY))
    members = [opened_obs, snap_ev]
    if entry is not None and commit_entry:
        members.append(entry)
    members.extend(extra)
    members.append(committed_obs)
    _commit(vault, ENTRY_DAY, members)
    _report(vault, ENTRY_DAY, completeness=completeness, source_hashes=hashes)
    return {"signal": signal, "entry": entry, "snaps": snaps, "snapshot": snap_ev}


CREATED = "2026-08-27T21:00:00+08:00"


def _obs(vault: Path, snaps: dict[str, SourceSnapshot], day: str = ENTRY_DAY, **kwargs: Any):
    kwargs.setdefault("created_at", CREATED)
    return observe_session(vault, date.fromisoformat(day), snapshots=snaps, **kwargs)


def test_01_valid_entry_session_observation(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    seeded = _seed_observation_day(vault)
    result = _obs(vault, seeded["snaps"])
    assert result.status == "OBSERVED"
    assert len(result.observations) == 1
    event = result.observations[0]
    assert event["event_type"] == "PERFORMANCE_OBSERVED"
    assert event["spec_id"] == SPEC_PERF_DAILY
    assert event["spec_id"] != SPEC_OUTCOME_D20
    assert event["observation_time"] == f"{ENTRY_DAY}T15:00:00+08:00"


def test_02_entry_session_trading_days_zero(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    seeded = _seed_observation_day(vault)
    values = _obs(vault, seeded["snaps"]).observations[0]["values"]
    assert values["trading_days_since_entry"] == 0
    assert values["observation_session"] == ENTRY_DAY
    assert values["entry_session"] == ENTRY_DAY


def test_03_next_trading_session_is_one(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    seeded = _seed_observation_day(vault)
    next_snaps = _snaps(NEXT_DAY)
    hashes = _hashes(next_snaps)
    snap_ev = _write_event(vault, _snapshot_event(NEXT_DAY, hashes))
    opened = _write_event(vault, _opened(NEXT_DAY))
    committed = _write_event(vault, _committed(NEXT_DAY))
    _commit(vault, NEXT_DAY, [opened, snap_ev, committed])
    _report(vault, NEXT_DAY, source_hashes=hashes)
    result = _obs(vault, next_snaps, NEXT_DAY)
    assert result.observations[0]["values"]["trading_days_since_entry"] == 1


def test_04_formula_adj_close(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    seeded = _seed_observation_day(vault)
    values = _obs(vault, seeded["snaps"]).observations[0]["values"]
    assert values["adj_close"] == RAW_CLOSE * ADJ_FACTOR


def test_05_formula_adj_high(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    seeded = _seed_observation_day(vault)
    values = _obs(vault, seeded["snaps"]).observations[0]["values"]
    assert values["adj_high"] == RAW_HIGH * ADJ_FACTOR


def test_06_close_return(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    seeded = _seed_observation_day(vault)
    values = _obs(vault, seeded["snaps"]).observations[0]["values"]
    assert values["return_from_entry_close"] == (RAW_CLOSE * ADJ_FACTOR) / ENTRY_ADJ_OPEN - 1.0


def test_07_high_return(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    seeded = _seed_observation_day(vault)
    values = _obs(vault, seeded["snaps"]).observations[0]["values"]
    assert values["return_from_entry_high"] == (RAW_HIGH * ADJ_FACTOR) / ENTRY_ADJ_OPEN - 1.0


def test_08_frozen_entry_adj_open_used(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    seeded = _seed_observation_day(vault, adj_open=ENTRY_ADJ_OPEN)
    values = _obs(vault, seeded["snaps"]).observations[0]["values"]
    assert values["entry_adj_open"] == ENTRY_ADJ_OPEN
    assert values["entry_event_id"] == seeded["entry"]["content_sha256"]
    wrong_baseline = 10.0 * ADJ_FACTOR
    assert values["return_from_entry_close"] != (RAW_CLOSE * ADJ_FACTOR) / wrong_baseline - 1.0
    assert values["return_from_entry_close"] == (RAW_CLOSE * ADJ_FACTOR) / ENTRY_ADJ_OPEN - 1.0


def test_09_does_not_recompute_entry_baseline(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    decoy_factor = 9.0
    snaps = _snaps(ENTRY_DAY, factor=ADJ_FACTOR)
    seeded = _seed_observation_day(vault, snaps=snaps, adj_open=ENTRY_ADJ_OPEN)
    values = _obs(vault, seeded["snaps"]).observations[0]["values"]
    recomputed = 10.0 * decoy_factor
    assert values["entry_adj_open"] != recomputed
    assert values["adj_factor"] == ADJ_FACTOR
    assert values["return_from_entry_close"] == (RAW_CLOSE * ADJ_FACTOR) / ENTRY_ADJ_OPEN - 1.0


def test_10_completeness_blocked_no_observation(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    seeded = _seed_observation_day(vault, completeness="BLOCKED")
    result = _obs(vault, seeded["snaps"])
    assert result.status == "NO_OBSERVATION_DAY"
    assert result.observations == []


def test_11_data_quality_failed_no_observation(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    dq = _base_event(
        "DATA_QUALITY_FAILED",
        ENTRY_DAY,
        values={"reason": "BLOCKED"},
        created_at=f"{ENTRY_DAY}T00:00:03+08:00",
        observation_time=f"{ENTRY_DAY}T00:00:03+08:00",
    )
    seeded = _seed_observation_day(vault, extra_observation_events=[dq])
    result = _obs(vault, seeded["snaps"])
    assert result.status == "NO_OBSERVATION_DAY"
    assert result.observations == []


def test_12_unaccepted_entry_no_observation(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    seeded = _seed_observation_day(vault, commit_entry=False)
    result = _obs(vault, seeded["snaps"])
    assert result.observations == []
    assert result.status in {"NO_OBSERVATION", "NO_OBSERVATION_DAY"}


def test_13_missing_bar_no_observation(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    snaps = {
        "trade_cal": SourceSnapshot("trade_cal", SOURCE_COMPLETE, _cal_rows()),
        "daily": SourceSnapshot("daily", SOURCE_COMPLETE, ()),
        "adj_factor": SourceSnapshot("adj_factor", SOURCE_COMPLETE, (_adj_row(ENTRY_DAY),)),
    }
    seeded = _seed_observation_day(vault, snaps=snaps)
    result = _obs(vault, seeded["snaps"])
    assert result.observations == []
    assert result.status == "NO_OBSERVATION_DAY"
    assert result.reason == "UNKNOWN_MISSING_BAR"


def test_14_missing_adj_factor_no_observation(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    snaps = {
        "trade_cal": SourceSnapshot("trade_cal", SOURCE_COMPLETE, _cal_rows()),
        "daily": SourceSnapshot("daily", SOURCE_COMPLETE, (_daily_row(ENTRY_DAY),)),
        "adj_factor": SourceSnapshot("adj_factor", SOURCE_COMPLETE, ()),
    }
    seeded = _seed_observation_day(vault, snaps=snaps)
    result = _obs(vault, seeded["snaps"])
    assert result.observations == []
    assert result.status == "NO_OBSERVATION_DAY"
    assert result.reason == "MISSING_ADJ_FACTOR"


def test_15_nonfinite_price_no_observation(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    snaps = _snaps(ENTRY_DAY, close=float("nan"))
    seeded = _seed_observation_day(vault, snaps=snaps)
    result = _obs(vault, seeded["snaps"])
    assert result.observations == []
    assert result.status == "NO_OBSERVATION_DAY"
    assert result.reason == "NONFINITE_PRICE"


def test_16_duplicate_identical_idempotent(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    perf = tmp_path / "performance_evidence"
    seeded = _seed_observation_day(vault)
    first = _obs(vault, seeded["snaps"], write=True, perf_root=perf)
    second = _obs(vault, seeded["snaps"], write=True, perf_root=perf)
    assert first.observations[0]["content_sha256"] == second.observations[0]["content_sha256"]
    perf_events = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (perf / "events").rglob("*.json")
        if json.loads(path.read_text(encoding="utf-8")).get("event_type") == "PERFORMANCE_OBSERVED"
    ]
    assert len(perf_events) == 1
    assert not list((vault / "events").rglob("*.json")) or all(
        json.loads(path.read_text(encoding="utf-8")).get("event_type") != "PERFORMANCE_OBSERVED"
        for path in (vault / "events").rglob("*.json")
    )


def test_17_duplicate_different_fail_closed(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    perf = tmp_path / "performance_evidence"
    seeded = _seed_observation_day(vault)
    first = _obs(vault, seeded["snaps"], write=True, perf_root=perf)
    payload = dict(first.observations[0])
    payload.pop("content_sha256", None)
    payload.pop("event_id", None)
    values = dict(payload["values"])
    values["raw_close"] = 99.0
    payload["values"] = values
    pe = PerformanceEvidenceVault(perf, fe_root=vault)
    with pytest.raises(DuplicateNaturalKeyError):
        pe.append_event(payload)
    original = json.loads(
        next(
            path
            for path in (perf / "events").rglob("*.json")
            if path.stem == first.observations[0]["content_sha256"]
        ).read_text(encoding="utf-8")
    )
    assert original["values"]["raw_close"] == RAW_CLOSE


def test_18_observation_does_not_modify_signal(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    seeded = _seed_observation_day(vault)
    path = next(p for p in (vault / "events").rglob("*.json") if p.stem == seeded["signal"]["content_sha256"])
    before = path.read_bytes()
    _obs(vault, seeded["snaps"], write=True, perf_root=tmp_path / "performance_evidence")
    assert path.read_bytes() == before


def test_19_observation_does_not_modify_entry(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    seeded = _seed_observation_day(vault)
    path = next(p for p in (vault / "events").rglob("*.json") if p.stem == seeded["entry"]["content_sha256"])
    before = path.read_bytes()
    _obs(vault, seeded["snaps"], write=True, perf_root=tmp_path / "performance_evidence")
    assert path.read_bytes() == before


def test_20_no_d20_fields(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    seeded = _seed_observation_day(vault)
    event = _obs(vault, seeded["snaps"]).observations[0]
    blob = json.dumps(event, ensure_ascii=False).lower()
    assert "d+20" not in blob
    assert "d20_return" not in blob
    assert "mfe20" not in event["values"]
    assert event["spec_id"] != SPEC_OUTCOME_D20


def test_21_no_current_or_today_return(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    seeded = _seed_observation_day(vault)
    values = _obs(vault, seeded["snaps"]).observations[0]["values"]
    assert "current_return" not in values
    assert "today_return" not in values
    blob = json.dumps(values, ensure_ascii=False)
    assert "今日收益" not in blob
    assert "D+0" not in blob
    assert "D+1" not in blob


def test_22_peak_rebuildable_from_observations() -> None:
    rows = [
        {"observation_session": "2026-08-26", "return_from_entry_high": 0.10},
        {"observation_session": "2026-08-27", "return_from_entry_high": 0.40},
        {"observation_session": "2026-08-28", "return_from_entry_high": 0.20},
    ]
    peak = peak_from_observations(rows)
    assert peak == {"peak_return_from_entry": 0.40, "peak_session": "2026-08-27"}


def test_23_peak_tie_uses_earliest_session() -> None:
    rows = [
        {"observation_session": "2026-08-28", "return_from_entry_high": 0.50},
        {"observation_session": "2026-08-26", "return_from_entry_high": 0.50},
        {"observation_session": "2026-08-27", "return_from_entry_high": 0.50},
    ]
    peak = peak_from_observations(rows)
    assert peak == {"peak_return_from_entry": 0.50, "peak_session": "2026-08-26"}


def test_24_sqlite_unavailable_still_works(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    seeded = _seed_observation_day(vault)
    assert not (vault / "index.sqlite").exists()
    result = _obs(vault, seeded["snaps"], write=False)
    assert result.status == "OBSERVED"
    assert not (vault / "index.sqlite").exists()


def test_25_preexisting_vault_events_unmodified(tmp_path: Path) -> None:
    vault = tmp_path / "forward_evidence"
    perf = tmp_path / "performance_evidence"
    seeded = _seed_observation_day(vault)
    before = {path: path.read_bytes() for path in sorted((vault / "events").rglob("*.json"))}
    _obs(vault, seeded["snaps"], write=True, perf_root=perf)
    for path, body in before.items():
        assert path.read_bytes() == body
    fe_perf = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (vault / "events").rglob("*.json")
        if json.loads(path.read_text(encoding="utf-8")).get("event_type") == "PERFORMANCE_OBSERVED"
    ]
    assert fe_perf == []
    perf_events = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (perf / "events").rglob("*.json")
        if json.loads(path.read_text(encoding="utf-8")).get("event_type") == "PERFORMANCE_OBSERVED"
    ]
    assert len(perf_events) == 1

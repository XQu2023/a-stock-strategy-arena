"""Performance Observation Session V1. Synthetic tmp_path only."""
from __future__ import annotations

import inspect
import json
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.research.forward_evidence.constants import SOURCE_COMPLETE
from app.research.forward_evidence.data_provider import SourceSnapshot
from app.research.forward_evidence.events import DuplicateNaturalKeyError, natural_key
from app.research.forward_evidence.performance import peak_from_observations
from app.research.forward_evidence.performance_accept import (
    accepted_peak,
    accepted_performance_events,
    is_performance_accepted,
)
from app.research.forward_evidence.performance_events import PerfSessionNamespaceError, require_perf_session_id
from app.research.forward_evidence.performance_observe import vault_fingerprint
from app.research.forward_evidence.performance_paths import production_performance_root
from app.research.forward_evidence.performance_session import run_performance_session
from app.research.forward_evidence.performance_vault import PerfCommitConflictError, PerformanceEvidenceVault
from test_historical_performance_v0 import (
    ADJ_FACTOR,
    CREATED,
    ENTRY_ADJ_OPEN,
    ENTRY_DAY,
    NEXT_DAY,
    RAW_CLOSE,
    RAW_HIGH,
    SIGNAL_DAY,
    SYMBOL,
    _adj_row,
    _base_event,
    _cal_rows,
    _commit,
    _committed,
    _daily_row,
    _hashes,
    _opened,
    _report,
    _seed_observation_day,
    _snaps,
    _snapshot_event,
    _write_event,
)

COMMITTED = "2026-08-27T21:05:00+08:00"


def _run(fe: Path, snaps, perf: Path | None = None, *, write: bool = False, day: str = ENTRY_DAY, **kwargs):
    kwargs.setdefault("created_at", CREATED)
    kwargs.setdefault("committed_at", COMMITTED)
    return run_performance_session(fe, date.fromisoformat(day), snapshots=snaps, perf_root=perf, write=write, **kwargs)


def test_01_perf_namespace_enforced(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    result = _run(fe, seeded["snaps"])
    assert result.session_id == "PERF-2026-08-26"
    assert result.observations[0]["session_id"] == "PERF-2026-08-26"


def test_02_fe_namespace_rejected() -> None:
    with pytest.raises(PerfSessionNamespaceError):
        require_perf_session_id("FE-2026-08-26", "2026-08-26")
    with pytest.raises(PerfSessionNamespaceError):
        require_perf_session_id("OTHER-2026-08-26", "2026-08-26")


def test_03_independent_directory(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "performance_evidence"
    seeded = _seed_observation_day(fe)
    _run(fe, seeded["snaps"], perf, write=True)
    assert (perf / "sessions" / ENTRY_DAY / "PERF-2026-08-26" / "COMMIT.json").is_file()
    assert not (fe / "sessions" / ENTRY_DAY / "PERF-2026-08-26").exists()


def test_04_fe_vault_untouched(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    before = vault_fingerprint(fe)
    _run(fe, seeded["snaps"], tmp_path / "perf", write=True)
    assert vault_fingerprint(fe) == before


def test_05_opened_06_observed_07_committed(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_observation_day(fe)
    result = _run(fe, seeded["snaps"], perf, write=True)
    types = {json.loads(path.read_text(encoding="utf-8"))["event_type"] for path in (perf / "events").rglob("*.json")}
    assert types >= {"PERF_SESSION_OPENED", "PERFORMANCE_OBSERVED", "PERF_SESSION_COMMITTED"}
    assert result.status == "COMMITTED"


def test_08_independent_perf_commit(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_observation_day(fe)
    result = _run(fe, seeded["snaps"], perf, write=True)
    commit = json.loads((perf / "sessions" / ENTRY_DAY / "PERF-2026-08-26" / "COMMIT.json").read_text(encoding="utf-8"))
    assert commit["schema"] == "performance_session_commit.v1"
    assert commit["perf_session_id"] == "PERF-2026-08-26"
    assert commit["performance_event_hashes"] == result.commit["performance_event_hashes"]
    fe_commit = json.loads((fe / "sessions" / ENTRY_DAY / "FE-2026-08-26" / "COMMIT.json").read_text(encoding="utf-8"))
    assert fe_commit["session_id"] == "FE-2026-08-26"


def test_09_commit_membership_defines_acceptance(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_observation_day(fe)
    result = _run(fe, seeded["snaps"], perf, write=True)
    assert is_performance_accepted(result.observations[0]["content_sha256"], perf_root=perf)


def test_10_staged_alone_not_accepted(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_observation_day(fe)
    result = _run(fe, seeded["snaps"], write=False)
    PerformanceEvidenceVault(perf, fe_root=fe).append_event(result.observations[0])
    assert is_performance_accepted(result.observations[0]["content_sha256"], perf_root=perf) is False


def test_11_observation_time_is_market(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    assert _run(fe, seeded["snaps"]).observations[0]["observation_time"] == "2026-08-26T15:00:00+08:00"


def test_12_created_at_is_evidence_time(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    event = _run(fe, seeded["snaps"]).observations[0]
    assert event["created_at"] == CREATED
    assert event["created_at"] != event["observation_time"]


def test_13_retroactive_created_at_after_market(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    event = _run(fe, seeded["snaps"]).observations[0]
    assert event["created_at"] > event["observation_time"]


def test_14_committed_at_independent(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    commit = _run(fe, seeded["snaps"]).commit
    assert commit["committed_at"] == COMMITTED
    assert commit["committed_at"] != "2026-08-26T15:00:00+08:00"


def test_15_evidence_recorded_after_session_true(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    assert _run(fe, seeded["snaps"]).commit["evidence_recorded_after_session"] is True


def test_16_signal_event_id_stored(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    assert _run(fe, seeded["snaps"]).observations[0]["values"]["signal_event_id"] == seeded["signal"]["content_sha256"]


def test_17_entry_event_id_stored(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    assert _run(fe, seeded["snaps"]).observations[0]["values"]["entry_event_id"] == seeded["entry"]["content_sha256"]


def test_18_binding_verified(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    event = _run(fe, seeded["snaps"]).observations[0]
    assert event["symbol"] == SYMBOL
    assert event["signal_date"] == SIGNAL_DAY


def _mismatched_entry_vault(tmp_path: Path, *, values: dict) -> tuple[Path, dict]:
    vault = tmp_path / "fe_mismatch"
    snaps = _snaps(ENTRY_DAY)
    hashes = _hashes(snaps)
    signal = _write_event(vault, _base_event("SIGNAL_RECORDED", SIGNAL_DAY, symbol=SYMBOL, spec_id="S9-PRACTICAL-V1", values={"signal_date": SIGNAL_DAY, "symbol": SYMBOL}))
    _commit(vault, SIGNAL_DAY, [_write_event(vault, _opened(SIGNAL_DAY)), signal, _write_event(vault, _committed(SIGNAL_DAY))])
    entry = _write_event(vault, _base_event("ENTRY_RECORDED", ENTRY_DAY, signal_date=SIGNAL_DAY, symbol=SYMBOL, spec_id="S9-ENTRY-D1-OPEN", values=values))
    snap = _write_event(vault, _snapshot_event(ENTRY_DAY, hashes))
    _commit(vault, ENTRY_DAY, [_write_event(vault, _opened(ENTRY_DAY)), snap, entry, _write_event(vault, _committed(ENTRY_DAY))])
    _report(vault, ENTRY_DAY, source_hashes=hashes)
    return vault, snaps


def test_19_wrong_symbol_binding_fails(tmp_path: Path) -> None:
    vault, snaps = _mismatched_entry_vault(
        tmp_path,
        values={"signal_date": SIGNAL_DAY, "entry_session": ENTRY_DAY, "symbol": "600000.SH", "raw_open": 10.0, "adj_open": ENTRY_ADJ_OPEN, "entry_rule": "D+1_OPEN"},
    )
    result = _run(vault, snaps)
    assert result.status == "SESSION_FAIL"
    assert result.reason == "SIGNAL_ENTRY_SYMBOL_MISMATCH"


def test_20_wrong_signal_date_binding_fails(tmp_path: Path) -> None:
    vault, snaps = _mismatched_entry_vault(
        tmp_path,
        values={"signal_date": "2026-08-24", "entry_session": ENTRY_DAY, "symbol": SYMBOL, "raw_open": 10.0, "adj_open": ENTRY_ADJ_OPEN, "entry_rule": "D+1_OPEN"},
    )
    result = _run(vault, snaps)
    assert result.status == "SESSION_FAIL"
    assert result.reason == "SIGNAL_ENTRY_DATE_MISMATCH"


def test_21_frozen_entry_adj_open_used(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    assert _run(fe, seeded["snaps"]).observations[0]["values"]["entry_adj_open"] == ENTRY_ADJ_OPEN


def test_22_return_formula_unchanged(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    values = _run(fe, seeded["snaps"]).observations[0]["values"]
    assert values["return_from_entry_close"] == (RAW_CLOSE * ADJ_FACTOR) / ENTRY_ADJ_OPEN - 1.0
    assert values["return_from_entry_high"] == (RAW_HIGH * ADJ_FACTOR) / ENTRY_ADJ_OPEN - 1.0


def test_23_entry_day_trading_days_zero(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    assert _run(fe, seeded["snaps"]).observations[0]["values"]["trading_days_since_entry"] == 0


def test_24_next_trade_day_is_one(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    next_snaps = _snaps(NEXT_DAY)
    hashes = _hashes(next_snaps)
    _commit(fe, NEXT_DAY, [_write_event(fe, _opened(NEXT_DAY)), _write_event(fe, _snapshot_event(NEXT_DAY, hashes)), _write_event(fe, _committed(NEXT_DAY))])
    _report(fe, NEXT_DAY, source_hashes=hashes)
    assert _run(fe, next_snaps, day=NEXT_DAY).observations[0]["values"]["trading_days_since_entry"] == 1


def _halt_snaps() -> dict[str, SourceSnapshot]:
    return {
        "trade_cal": SourceSnapshot("trade_cal", SOURCE_COMPLETE, _cal_rows()),
        "daily": SourceSnapshot("daily", SOURCE_COMPLETE, ()),
        "adj_factor": SourceSnapshot("adj_factor", SOURCE_COMPLETE, ()),
        "suspend_d": SourceSnapshot(
            "suspend_d",
            SOURCE_COMPLETE,
            ({"ts_code": SYMBOL, "trade_date": "20260826", "suspend_type": "S", "suspend_timing": ""},),
        ),
    }


def test_25_legal_suspension_symbol_skip(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    snaps = _halt_snaps()
    seeded = _seed_observation_day(fe, snaps=snaps)
    result = _run(fe, seeded["snaps"], tmp_path / "perf", write=True)
    assert result.status == "COMMITTED"
    assert result.observations == []
    assert result.skipped[0]["reason"] == "LEGITIMATE_FULL_SESSION_SUSPENSION"


def test_26_unknown_missing_session_fail(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    snaps = {
        "trade_cal": SourceSnapshot("trade_cal", SOURCE_COMPLETE, _cal_rows()),
        "daily": SourceSnapshot("daily", SOURCE_COMPLETE, ()),
        "adj_factor": SourceSnapshot("adj_factor", SOURCE_COMPLETE, (_adj_row(ENTRY_DAY),)),
    }
    seeded = _seed_observation_day(fe, snaps=snaps)
    result = _run(fe, seeded["snaps"])
    assert result.status == "SESSION_FAIL"
    assert result.reason == "UNKNOWN_MISSING_BAR"


def test_27_missing_adj_session_fail(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    snaps = {
        "trade_cal": SourceSnapshot("trade_cal", SOURCE_COMPLETE, _cal_rows()),
        "daily": SourceSnapshot("daily", SOURCE_COMPLETE, (_daily_row(ENTRY_DAY),)),
        "adj_factor": SourceSnapshot("adj_factor", SOURCE_COMPLETE, ()),
    }
    seeded = _seed_observation_day(fe, snaps=snaps)
    result = _run(fe, seeded["snaps"])
    assert result.status == "SESSION_FAIL"
    assert result.reason == "MISSING_ADJ_FACTOR"


def test_28_nonfinite_adj_session_fail(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe, snaps=_snaps(ENTRY_DAY, factor=float("nan")))
    result = _run(fe, seeded["snaps"])
    assert result.status == "SESSION_FAIL"
    assert result.reason == "NONFINITE_ADJ_FACTOR"


def test_29_nonfinite_price_session_fail(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe, snaps=_snaps(ENTRY_DAY, close=float("nan")))
    result = _run(fe, seeded["snaps"])
    assert result.status == "SESSION_FAIL"
    assert result.reason == "NONFINITE_PRICE"


def test_30_completeness_blocked_session_fail(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe, completeness="BLOCKED")
    assert _run(fe, seeded["snaps"]).status == "SESSION_FAIL"


def test_31_dq_session_fail(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    dq = _base_event("DATA_QUALITY_FAILED", ENTRY_DAY, values={"reason": "BLOCKED"}, created_at=f"{ENTRY_DAY}T00:00:03+08:00", observation_time=f"{ENTRY_DAY}T00:00:03+08:00")
    seeded = _seed_observation_day(fe, extra_observation_events=[dq])
    assert _run(fe, seeded["snaps"]).status == "SESSION_FAIL"


def test_32_protected_integrity_fail(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    path = fe / "daily_reports" / f"{ENTRY_DAY}_manual_live.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    body["protected_integrity_after"] = "0/37"
    path.write_text(json.dumps(body) + "\n", encoding="utf-8")
    assert _run(fe, seeded["snaps"]).status == "SESSION_FAIL"


def test_33_snapshot_vintage_mismatch(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    result = _run(fe, _snaps(ENTRY_DAY, close=99.0))
    assert result.status == "SESSION_FAIL"
    assert result.reason == "SNAPSHOT_VINTAGE_MISMATCH"


def test_34_duplicate_identical_idempotent(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_observation_day(fe)
    first = _run(fe, seeded["snaps"], perf, write=True)
    second = _run(fe, seeded["snaps"], perf, write=True, created_at="2026-08-28T10:00:00+08:00")
    assert first.observations[0]["content_sha256"] == second.observations[0]["content_sha256"]
    obs = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (perf / "events").rglob("*.json")
        if json.loads(path.read_text(encoding="utf-8")).get("event_type") == "PERFORMANCE_OBSERVED"
    ]
    assert len(obs) == 1


def test_35_duplicate_different_fail_closed(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_observation_day(fe)
    first = _run(fe, seeded["snaps"], perf, write=True)
    payload = dict(first.observations[0])
    payload.pop("content_sha256", None)
    payload.pop("event_id", None)
    values = dict(payload["values"])
    values["raw_close"] = 99.0
    payload["values"] = values
    with pytest.raises(DuplicateNaturalKeyError):
        PerformanceEvidenceVault(perf, fe_root=fe).append_event(payload)


def test_36_expected_observation_keys_complete(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    keys = _run(fe, seeded["snaps"]).expected_observation_keys
    assert keys == [
        {
            "signal_date": SIGNAL_DAY,
            "symbol": SYMBOL,
            "entry_event_id": seeded["entry"]["content_sha256"],
            "signal_event_id": seeded["signal"]["content_sha256"],
        }
    ]


def test_37_skipped_audit_complete(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe, snaps=_halt_snaps())
    skip = _run(fe, seeded["snaps"]).skipped[0]
    assert skip["symbol"] == SYMBOL
    assert skip["signal_date"] == SIGNAL_DAY
    assert skip["entry_event_id"] == seeded["entry"]["content_sha256"]
    assert skip["reason"] == "LEGITIMATE_FULL_SESSION_SUSPENSION"


def test_38_no_index_required(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_observation_day(fe)
    _run(fe, seeded["snaps"], perf, write=True)
    assert not (perf / "index.sqlite").exists()
    assert not (perf / "perf_index.sqlite").exists()
    assert not (fe / "index.sqlite").exists()


def test_39_accepted_reader_without_sqlite(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_observation_day(fe)
    result = _run(fe, seeded["snaps"], perf, write=True)
    assert not (perf / "index.sqlite").exists()
    rows = accepted_performance_events(perf, through_observation_session=ENTRY_DAY)
    assert [row["content_sha256"] for row in rows] == [result.observations[0]["content_sha256"]]


def test_40_peak_uses_accepted_only(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_observation_day(fe)
    written = _run(fe, seeded["snaps"], perf, write=True)
    staged = dict(written.observations[0])
    staged.pop("content_sha256", None)
    staged.pop("event_id", None)
    staged["session_id"] = "PERF-2026-08-27"
    staged["values"] = dict(staged["values"])
    staged["values"]["observation_session"] = "2026-08-27"
    staged["observation_time"] = "2026-08-27T15:00:00+08:00"
    staged["values"]["return_from_entry_high"] = 9.99
    PerformanceEvidenceVault(perf, fe_root=fe).append_event(staged)
    peak = accepted_peak(perf, symbol=SYMBOL)
    assert peak["peak_return_from_entry"] == written.observations[0]["values"]["return_from_entry_high"]


def test_41_peak_tie_earliest_session() -> None:
    peak = peak_from_observations(
        [
            {"observation_session": "2026-08-28", "return_from_entry_high": 0.5},
            {"observation_session": "2026-08-26", "return_from_entry_high": 0.5},
        ]
    )
    assert peak["peak_session"] == "2026-08-26"


def test_42_no_fe_commit_modified(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    path = fe / "sessions" / ENTRY_DAY / "FE-2026-08-26" / "COMMIT.json"
    before = path.read_bytes()
    _run(fe, seeded["snaps"], tmp_path / "perf", write=True)
    assert path.read_bytes() == before


def test_43_no_signal_modified(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    path = next(p for p in (fe / "events").rglob("*.json") if p.stem == seeded["signal"]["content_sha256"])
    before = path.read_bytes()
    _run(fe, seeded["snaps"], tmp_path / "perf", write=True)
    assert path.read_bytes() == before


def test_44_no_entry_modified(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    path = next(p for p in (fe / "events").rglob("*.json") if p.stem == seeded["entry"]["content_sha256"])
    before = path.read_bytes()
    _run(fe, seeded["snaps"], tmp_path / "perf", write=True)
    assert path.read_bytes() == before


def test_45_no_outcome_fields(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    blob = json.dumps(_run(fe, seeded["snaps"]).observations[0], ensure_ascii=False).lower()
    assert "d+20" not in blob
    assert "mfe20" not in blob


def test_46_created_at_not_in_natural_key(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    event = _run(fe, seeded["snaps"]).observations[0]
    key = natural_key(event)
    assert CREATED not in key
    assert event["observation_time"] in key


def test_47_rerun_does_not_create_second_logical_observation(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_observation_day(fe)
    first = _run(fe, seeded["snaps"], perf, write=True)
    second = _run(fe, seeded["snaps"], perf, write=True, created_at="2026-08-29T09:00:00+08:00")
    observed = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (perf / "events").rglob("*.json")
        if json.loads(path.read_text(encoding="utf-8")).get("event_type") == "PERFORMANCE_OBSERVED"
    ]
    assert len(observed) == 1
    assert second.observations[0]["content_sha256"] == first.observations[0]["content_sha256"]


def test_48_perf_commit_different_payload_conflict(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_observation_day(fe)
    result = _run(fe, seeded["snaps"], perf, write=True)
    other = dict(result.commit)
    other["skipped"] = [{"symbol": SYMBOL, "reason": "TAMPER"}]
    with pytest.raises(PerfCommitConflictError):
        PerformanceEvidenceVault(perf, fe_root=fe).write_commit(other)


def test_49_production_root_not_created_on_dry_run(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    root = production_performance_root()
    existed = root.exists()
    _run(fe, seeded["snaps"], write=False)
    if not existed:
        assert not root.exists()


def test_50_write_path_does_not_import_publisher_module() -> None:
    import app.research.forward_evidence.performance_vault as vault_mod

    source = inspect.getsource(vault_mod)
    assert "duji_publisher.publisher" not in source
    assert "from app.research.duji_publisher.publisher" not in source

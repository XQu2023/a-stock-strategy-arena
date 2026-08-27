"""Duji Publisher Performance Integration V1. Synthetic vaults plus read-only production dry-run."""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.research.duji_publisher.constants import (
    FORBIDDEN_V1_PUBLIC_KEYS,
    LATEST_SCHEMA_V1,
    PUBLIC_V1_RELATIVE,
    SNAPSHOT_SCHEMA,
    SNAPSHOT_SCHEMA_V1,
)
from app.research.duji_publisher.errors import ProductionPublicWriteBlockedError, RejectedError
from app.research.duji_publisher.paths import production_public_root, production_public_v1_root
from app.research.duji_publisher.publisher import publish
from app.research.duji_publisher.publisher_v1 import build_as_of_snapshot_v1, publish_v1
from app.research.forward_evidence.constants import SPEC_OUTCOME_D20, SPEC_PERF_DAILY
from app.research.forward_evidence.paths import production_vault_root
from app.research.forward_evidence.performance import observation_values, performance_payload
from app.research.forward_evidence.performance_accept import accepted_performance_events
from app.research.forward_evidence.performance_events import normalize_perf_event
from app.research.forward_evidence.performance_observe import vault_fingerprint
from app.research.forward_evidence.performance_paths import production_performance_root
from app.research.forward_evidence.performance_vault import PerformanceEvidenceVault
from test_duji_publisher_v0 import (
    DAY,
    NAME,
    NEXT,
    SYMBOL,
    _commit,
    _entry_event,
    _pass_session,
    _report,
    _snapshot_event,
    _walk_keys,
    _write_event,
)

DAY3 = "2026-08-27"
CREATED = "2026-08-28T05:20:53+08:00"
EXPECTED_FE_FINGERPRINT = "29236b8becb59658b5da6f36b76f3d514bb81ae7f51280b7dae4a31f50d168cf"
EXPECTED_PERF_FINGERPRINT = "24027d92569cb4629a3722680ac25d2e11ff0977ee859a3842baa22491e8f3f7"
EXPECTED_RETURNS = {
    "301588.SZ": {
        "name": "美新科技",
        "return_from_entry": 0.028328611898017053,
        "peak_return_from_entry": 0.04886685552407943,
        "peak_session": "2026-08-26",
    },
    "600363.SH": {
        "name": "联创光电",
        "return_from_entry": 0.01652421652421654,
        "peak_return_from_entry": 0.03874643874643868,
        "peak_session": "2026-08-26",
    },
    "688041.SH": {
        "name": "海光信息",
        "return_from_entry": -0.004482758620689586,
        "peak_return_from_entry": 0.006379310344827527,
        "peak_session": "2026-08-26",
    },
    "603092.SH": {
        "name": "德力佳",
        "return_from_entry": 0.004081632653061273,
        "peak_return_from_entry": 0.010084033613445564,
        "peak_session": "2026-08-26",
    },
}


def _seed_signal_and_entry(vault: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    written = _pass_session(vault, DAY, symbols=[(SYMBOL, NAME)])
    signal = next(event for event in written if event["event_type"] == "SIGNAL_RECORDED")
    snap = _write_event(vault, _snapshot_event(NEXT))
    entry = _write_event(vault, _entry_event(DAY, NEXT))
    _commit(vault, NEXT, [snap, entry])
    _report(vault, NEXT, practical=[])
    return signal, entry


def _fe_day(vault: Path, session_date: str, extra: list[dict[str, Any]] | None = None) -> None:
    snap = _write_event(vault, _snapshot_event(session_date))
    events = [snap, *(extra or [])]
    _commit(vault, session_date, events)
    _report(vault, session_date, practical=[])


def _make_perf_event(
    *,
    signal: dict[str, Any],
    entry: dict[str, Any],
    obs: str,
    raw_close: float,
    raw_high: float,
    created_at: str,
    adj_factor: float = 1.0,
    trading_days_since_entry: int = 0,
    signal_event_id: str | None = None,
    entry_event_id: str | None = None,
    spec_id: str | None = None,
    symbol: str | None = None,
) -> dict[str, Any]:
    values = observation_values(
        observation_session=date.fromisoformat(obs),
        entry_session=date.fromisoformat(str(entry["values"]["entry_session"])),
        signal_event_id=signal_event_id or signal["content_sha256"],
        entry_event_id=entry_event_id or entry["content_sha256"],
        entry_adj_open=float(entry["values"]["adj_open"]),
        raw_close=raw_close,
        raw_high=raw_high,
        adj_factor=adj_factor,
        trading_days_since_entry=trading_days_since_entry,
        source_snapshot_hash="snap",
    )
    payload = performance_payload(
        signal_date=str(signal["signal_date"]),
        symbol=symbol or str(signal["symbol"]),
        observation_session=date.fromisoformat(obs),
        values=values,
        source_snapshot_hash="snap",
        session_id=f"PERF-{obs}",
        created_at=created_at,
        git_head="should-not-leak",
    )
    if spec_id is not None:
        payload["spec_id"] = spec_id
    return normalize_perf_event(payload)


def _commit_perf(perf: Path, fe: Path, obs: str, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    vault = PerformanceEvidenceVault(perf, fe_root=fe)
    stored = [vault.append_event(event) for event in events]
    vault.write_commit(
        {
            "schema": "performance_session_commit.v1",
            "perf_session_id": f"PERF-{obs}",
            "observation_session": obs,
            "performance_event_hashes": [event["content_sha256"] for event in stored],
            "git_head": "should-not-leak-commit",
            "skipped": ["internal-skip-must-not-leak"],
            "committed_at": f"{obs}T21:05:00+08:00",
        }
    )
    return stored


def _snapshot_v1(fe: Path, perf: Path, as_of: str) -> dict[str, Any]:
    return build_as_of_snapshot_v1(vault_root=fe, perf_root=perf, as_of_session=as_of)


def test_schema_v0_unchanged() -> None:
    assert SNAPSHOT_SCHEMA == "duji_public_snapshot.v0"
    assert SNAPSHOT_SCHEMA_V1 == "duji_public_snapshot.v1"
    assert SNAPSHOT_SCHEMA != SNAPSHOT_SCHEMA_V1
    assert PUBLIC_V1_RELATIVE == "data/duji_public/v1"


def test_01_acceptance_maps_committed_performance(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    signal, entry = _seed_signal_and_entry(fe)
    event = _make_perf_event(
        signal=signal,
        entry=entry,
        obs=NEXT,
        raw_close=29.04,
        raw_high=29.62,
        created_at=CREATED,
        adj_factor=1.0169,
    )
    _commit_perf(perf, fe, NEXT, [event])
    snapshot = _snapshot_v1(fe, perf, NEXT)
    assert snapshot["schema"] == SNAPSHOT_SCHEMA_V1
    row = snapshot["signals"][0]
    perf_obj = row["performance"]
    assert set(perf_obj) == {
        "as_of_session",
        "recorded_at",
        "close",
        "return_from_entry",
        "peak_return_from_entry",
        "peak_session",
    }
    assert perf_obj["as_of_session"] == NEXT
    assert perf_obj["return_from_entry"] == event["values"]["return_from_entry_close"]
    assert perf_obj["close"] == event["values"]["raw_close"]
    assert perf_obj["return_from_entry"] == 0.028328611898017053


def test_02_uncommitted_performance_rejected(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    signal, entry = _seed_signal_and_entry(fe)
    event = _make_perf_event(
        signal=signal, entry=entry, obs=NEXT, raw_close=29.0, raw_high=30.0, created_at=CREATED
    )
    PerformanceEvidenceVault(perf, fe_root=fe).append_event(event)
    row = _snapshot_v1(fe, perf, NEXT)["signals"][0]
    assert "performance" not in row


def test_03_wrong_signal_binding_fail_closed(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    signal, entry = _seed_signal_and_entry(fe)
    event = _make_perf_event(
        signal=signal,
        entry=entry,
        obs=NEXT,
        raw_close=29.0,
        raw_high=30.0,
        created_at=CREATED,
        signal_event_id="0" * 64,
    )
    _commit_perf(perf, fe, NEXT, [event])
    with pytest.raises(RejectedError) as exc:
        _snapshot_v1(fe, perf, NEXT)
    assert exc.value.reason == "REJECT_SOURCE_CONFLICT"


def test_04_wrong_entry_binding_fail_closed(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    signal, entry = _seed_signal_and_entry(fe)
    event = _make_perf_event(
        signal=signal,
        entry=entry,
        obs=NEXT,
        raw_close=29.0,
        raw_high=30.0,
        created_at=CREATED,
        entry_event_id="1" * 64,
    )
    _commit_perf(perf, fe, NEXT, [event])
    with pytest.raises(RejectedError) as exc:
        _snapshot_v1(fe, perf, NEXT)
    assert exc.value.reason == "REJECT_SOURCE_CONFLICT"


def test_05_as_of_and_06_no_future_leakage(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    signal, entry = _seed_signal_and_entry(fe)
    event = _make_perf_event(
        signal=signal, entry=entry, obs=NEXT, raw_close=29.0, raw_high=30.0, created_at=CREATED
    )
    _commit_perf(perf, fe, NEXT, [event])
    day_snapshot = _snapshot_v1(fe, perf, DAY)
    assert len(day_snapshot["signals"]) == 1
    assert "performance" not in day_snapshot["signals"][0]
    assert day_snapshot["today_signal_ids"] == [signal["content_sha256"]]
    next_snapshot = _snapshot_v1(fe, perf, NEXT)
    assert "performance" in next_snapshot["signals"][0]
    assert next_snapshot["today_signal_ids"] == []


def test_07_single_peak_equals_day_high(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    signal, entry = _seed_signal_and_entry(fe)
    event = _make_perf_event(
        signal=signal, entry=entry, obs=NEXT, raw_close=29.0, raw_high=30.0, created_at=CREATED
    )
    _commit_perf(perf, fe, NEXT, [event])
    perf_obj = _snapshot_v1(fe, perf, NEXT)["signals"][0]["performance"]
    assert perf_obj["peak_return_from_entry"] == event["values"]["return_from_entry_high"]
    assert perf_obj["peak_session"] == NEXT


def test_08_rolling_peak_updates_on_new_high(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    signal, entry = _seed_signal_and_entry(fe)
    _fe_day(fe, DAY3)
    first = _make_perf_event(
        signal=signal, entry=entry, obs=NEXT, raw_close=29.0, raw_high=30.0, created_at=CREATED
    )
    second = _make_perf_event(
        signal=signal,
        entry=entry,
        obs=DAY3,
        raw_close=31.0,
        raw_high=32.0,
        created_at="2026-08-28T06:00:00+08:00",
        trading_days_since_entry=1,
    )
    _commit_perf(perf, fe, NEXT, [first])
    _commit_perf(perf, fe, DAY3, [second])
    after_first = _snapshot_v1(fe, perf, NEXT)["signals"][0]["performance"]
    after_second = _snapshot_v1(fe, perf, DAY3)["signals"][0]["performance"]
    assert after_first["peak_session"] == NEXT
    assert after_second["peak_return_from_entry"] == second["values"]["return_from_entry_high"]
    assert after_second["peak_session"] == DAY3
    assert after_second["return_from_entry"] == second["values"]["return_from_entry_close"]


def test_09_drawdown_keeps_old_peak(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    signal, entry = _seed_signal_and_entry(fe)
    _fe_day(fe, DAY3)
    first = _make_perf_event(
        signal=signal, entry=entry, obs=NEXT, raw_close=31.0, raw_high=32.0, created_at=CREATED
    )
    second = _make_perf_event(
        signal=signal,
        entry=entry,
        obs=DAY3,
        raw_close=29.0,
        raw_high=30.0,
        created_at="2026-08-28T06:00:00+08:00",
        trading_days_since_entry=1,
    )
    _commit_perf(perf, fe, NEXT, [first])
    _commit_perf(perf, fe, DAY3, [second])
    perf_obj = _snapshot_v1(fe, perf, DAY3)["signals"][0]["performance"]
    assert perf_obj["peak_return_from_entry"] == first["values"]["return_from_entry_high"]
    assert perf_obj["peak_session"] == NEXT
    assert perf_obj["return_from_entry"] == second["values"]["return_from_entry_close"]


def test_10_tie_peak_keeps_earliest_session(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    signal, entry = _seed_signal_and_entry(fe)
    _fe_day(fe, DAY3)
    first = _make_perf_event(
        signal=signal, entry=entry, obs=NEXT, raw_close=29.0, raw_high=30.0, created_at=CREATED
    )
    second = _make_perf_event(
        signal=signal,
        entry=entry,
        obs=DAY3,
        raw_close=28.5,
        raw_high=30.0,
        created_at="2026-08-28T06:00:00+08:00",
        trading_days_since_entry=1,
    )
    assert first["values"]["return_from_entry_high"] == second["values"]["return_from_entry_high"]
    _commit_perf(perf, fe, NEXT, [first])
    _commit_perf(perf, fe, DAY3, [second])
    perf_obj = _snapshot_v1(fe, perf, DAY3)["signals"][0]["performance"]
    assert perf_obj["peak_session"] == NEXT
    assert perf_obj["peak_return_from_entry"] == first["values"]["return_from_entry_high"]


def test_11_no_performance_omits_key(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    _seed_signal_and_entry(fe)
    row = _snapshot_v1(fe, perf, NEXT)["signals"][0]
    assert "performance" not in row
    blob = json.dumps(row)
    assert "return_from_entry" not in blob
    assert "null" not in blob


def test_12_recorded_at_is_created_at_not_observation_time(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    signal, entry = _seed_signal_and_entry(fe)
    event = _make_perf_event(
        signal=signal, entry=entry, obs=NEXT, raw_close=29.04, raw_high=29.62, created_at=CREATED, adj_factor=1.0169
    )
    _commit_perf(perf, fe, NEXT, [event])
    perf_obj = _snapshot_v1(fe, perf, NEXT)["signals"][0]["performance"]
    assert perf_obj["recorded_at"] == CREATED
    assert perf_obj["recorded_at"] == event["created_at"]
    assert perf_obj["recorded_at"] != event["observation_time"]
    assert event["observation_time"] == "2026-08-26T15:00:00+08:00"


def test_13_full_float_preserved(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    signal, entry = _seed_signal_and_entry(fe)
    event = _make_perf_event(
        signal=signal, entry=entry, obs=NEXT, raw_close=29.04, raw_high=29.62, created_at=CREATED, adj_factor=1.0169
    )
    _commit_perf(perf, fe, NEXT, [event])
    perf_obj = _snapshot_v1(fe, perf, NEXT)["signals"][0]["performance"]
    assert perf_obj["return_from_entry"] == 0.028328611898017053
    assert perf_obj["peak_return_from_entry"] == 0.04886685552407943
    assert perf_obj["return_from_entry"] != round(perf_obj["return_from_entry"], 4)


def test_14_entry_preserved(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    signal, entry = _seed_signal_and_entry(fe)
    event = _make_perf_event(
        signal=signal, entry=entry, obs=NEXT, raw_close=29.0, raw_high=30.0, created_at=CREATED
    )
    _commit_perf(perf, fe, NEXT, [event])
    row = _snapshot_v1(fe, perf, NEXT)["signals"][0]
    assert row["entry"]["status"] == "D1_RECORDED"
    assert row["entry"]["entry_session"] == NEXT
    assert row["entry"]["raw_open"] == 28.24
    assert row["entry"]["adj_open"] == 28.717255999999995
    assert row["entry"]["entry_event_id"] == entry["content_sha256"]
    assert row["evidence_status"] == "D1_RECORDED"


def test_15_today_signal_ids_unchanged(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    signal, entry = _seed_signal_and_entry(fe)
    event = _make_perf_event(
        signal=signal, entry=entry, obs=NEXT, raw_close=29.0, raw_high=30.0, created_at=CREATED
    )
    _commit_perf(perf, fe, NEXT, [event])
    v0_day = publish(vault_root=fe, output_root=tmp_path / "v0", as_of_session=DAY, write=False)["snapshots"][0]
    v1_day = _snapshot_v1(fe, perf, DAY)
    v0_next = publish(vault_root=fe, output_root=tmp_path / "v0", as_of_session=NEXT, write=False)["snapshots"][0]
    v1_next = _snapshot_v1(fe, perf, NEXT)
    assert v0_day["today_signal_ids"] == v1_day["today_signal_ids"] == [signal["content_sha256"]]
    assert v0_next["today_signal_ids"] == v1_next["today_signal_ids"] == []
    assert v0_day["schema"] == SNAPSHOT_SCHEMA
    assert "performance" not in v0_next["signals"][0]


def test_16_v0_snapshots_untouched_and_wrong_spec_rejected(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    output = tmp_path / "v0_out"
    signal, entry = _seed_signal_and_entry(fe)
    publish(vault_root=fe, output_root=output, as_of_session=NEXT, write=True)
    before = (output / "snapshots" / f"{NEXT}.json").read_bytes()
    event = _make_perf_event(
        signal=signal,
        entry=entry,
        obs=NEXT,
        raw_close=29.0,
        raw_high=30.0,
        created_at=CREATED,
        spec_id=SPEC_OUTCOME_D20,
    )
    assert event["spec_id"] == SPEC_OUTCOME_D20
    _commit_perf(perf, fe, NEXT, [event])
    with pytest.raises(RejectedError) as exc:
        _snapshot_v1(fe, perf, NEXT)
    assert exc.value.reason == "REJECT_SOURCE_CONFLICT"
    assert (output / "snapshots" / f"{NEXT}.json").read_bytes() == before


def test_17_forbidden_fields_absent(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    signal, entry = _seed_signal_and_entry(fe)
    event = _make_perf_event(
        signal=signal, entry=entry, obs=NEXT, raw_close=29.0, raw_high=30.0, created_at=CREATED
    )
    _commit_perf(perf, fe, NEXT, [event])
    snapshot = _snapshot_v1(fe, perf, NEXT)
    keys = _walk_keys(snapshot)
    leaked = keys & FORBIDDEN_V1_PUBLIC_KEYS
    assert not leaked
    blob = json.dumps(snapshot)
    assert "git_head" not in blob
    assert "should-not-leak" not in blob
    assert "adj_factor" not in blob
    assert "today_return" not in blob
    assert "current_return" not in blob
    assert "D0_return" not in blob
    assert "D1_return" not in blob
    assert "internal-skip-must-not-leak" not in blob
    assert "performance_event_hashes" not in blob
    assert SPEC_PERF_DAILY not in blob


def test_18_19_fe_and_perf_vaults_read_only(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    signal, entry = _seed_signal_and_entry(fe)
    event = _make_perf_event(
        signal=signal, entry=entry, obs=NEXT, raw_close=29.0, raw_high=30.0, created_at=CREATED
    )
    _commit_perf(perf, fe, NEXT, [event])
    before_fe = vault_fingerprint(fe)
    before_perf = vault_fingerprint(perf)
    _snapshot_v1(fe, perf, NEXT)
    publish_v1(
        vault_root=fe,
        perf_root=perf,
        output_root=tmp_path / "v1_out",
        as_of_session=NEXT,
        write=True,
    )
    assert vault_fingerprint(fe) == before_fe
    assert vault_fingerprint(perf) == before_perf


def test_20_snapshot_deterministic(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    signal, entry = _seed_signal_and_entry(fe)
    event = _make_perf_event(
        signal=signal, entry=entry, obs=NEXT, raw_close=29.0, raw_high=30.0, created_at=CREATED
    )
    _commit_perf(perf, fe, NEXT, [event])
    first = _snapshot_v1(fe, perf, NEXT)
    second = _snapshot_v1(fe, perf, NEXT)
    assert first == second
    assert first["snapshot_id"] == second["snapshot_id"]


def test_production_write_blocked(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    _seed_signal_and_entry(fe)
    with pytest.raises(ProductionPublicWriteBlockedError):
        publish_v1(vault_root=fe, perf_root=perf, as_of_session=NEXT, write=True)
    with pytest.raises(ProductionPublicWriteBlockedError):
        publish_v1(
            vault_root=fe,
            perf_root=perf,
            output_root=production_public_root(),
            as_of_session=NEXT,
            write=True,
        )
    with pytest.raises(ProductionPublicWriteBlockedError):
        publish_v1(
            vault_root=fe,
            perf_root=perf,
            output_root=production_public_v1_root(),
            as_of_session=NEXT,
            write=True,
        )


def test_v1_tmp_write_uses_isolated_namespace(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    signal, entry = _seed_signal_and_entry(fe)
    event = _make_perf_event(
        signal=signal, entry=entry, obs=NEXT, raw_close=29.0, raw_high=30.0, created_at=CREATED
    )
    _commit_perf(perf, fe, NEXT, [event])
    output = tmp_path / "duji_public_v1"
    result = publish_v1(
        vault_root=fe,
        perf_root=perf,
        output_root=output,
        as_of_session=NEXT,
        write=True,
    )
    written = json.loads((output / "snapshots" / f"{NEXT}.json").read_text(encoding="utf-8"))
    latest = json.loads((output / "latest.json").read_text(encoding="utf-8"))
    assert written["schema"] == SNAPSHOT_SCHEMA_V1
    assert latest["schema"] == LATEST_SCHEMA_V1
    assert result["writes"][0]["action"] == "written"


def test_real_2026_08_26_dry_run_and_08_25_no_future_leak() -> None:
    fe = production_vault_root()
    perf = production_performance_root()
    public = production_public_root()
    before_fe = vault_fingerprint(fe)
    before_perf = vault_fingerprint(perf)
    before_public = vault_fingerprint(public)
    assert before_fe["fingerprint"] == EXPECTED_FE_FINGERPRINT
    assert before_fe["file_count"] == 39
    assert before_perf["fingerprint"] == EXPECTED_PERF_FINGERPRINT
    assert before_perf["file_count"] == 7

    snap_26 = build_as_of_snapshot_v1(vault_root=fe, perf_root=perf, as_of_session=NEXT)
    snap_25 = build_as_of_snapshot_v1(vault_root=fe, perf_root=perf, as_of_session=DAY)

    assert snap_26["schema"] == SNAPSHOT_SCHEMA_V1
    assert len(snap_26["signals"]) == 4
    assert len(snap_26["today_signal_ids"]) == 0
    assert sum(1 for row in snap_26["signals"] if "performance" in row) == 4

    accepted = {
        event["symbol"]: event
        for event in accepted_performance_events(perf, through_observation_session=NEXT)
        if event.get("event_type") == "PERFORMANCE_OBSERVED"
    }
    for row in snap_26["signals"]:
        expected = EXPECTED_RETURNS[row["symbol"]]
        event = accepted[row["symbol"]]
        perf_obj = row["performance"]
        assert row["name"] == expected["name"]
        assert row["entry"]["status"] == "D1_RECORDED"
        assert row["signal_date"] == DAY
        assert perf_obj["as_of_session"] == NEXT
        assert perf_obj["return_from_entry"] == expected["return_from_entry"]
        assert perf_obj["peak_return_from_entry"] == expected["peak_return_from_entry"]
        assert perf_obj["peak_session"] == expected["peak_session"]
        assert perf_obj["return_from_entry"] == event["values"]["return_from_entry_close"]
        assert perf_obj["peak_return_from_entry"] == event["values"]["return_from_entry_high"]
        assert perf_obj["close"] == event["values"]["raw_close"]
        assert perf_obj["recorded_at"] == event["created_at"] == CREATED
        assert perf_obj["recorded_at"] != event["observation_time"]
        assert "today_return" not in row
        assert "current_return" not in row

    assert snap_25["schema"] == SNAPSHOT_SCHEMA_V1
    assert len(snap_25["signals"]) == 4
    assert len(snap_25["today_signal_ids"]) == 4
    assert sum(1 for row in snap_25["signals"] if "performance" in row) == 0
    for row in snap_25["signals"]:
        assert row["signal_date"] == DAY
        assert "performance" not in row

    leaked = _walk_keys(snap_26) & FORBIDDEN_V1_PUBLIC_KEYS
    assert not leaked
    blob = json.dumps(snap_26)
    assert "git_head" not in blob
    assert "7ca533ac" not in blob
    assert "data/performance_evidence" not in blob
    assert "data/forward_evidence" not in blob

    assert vault_fingerprint(fe) == before_fe
    assert vault_fingerprint(perf) == before_perf
    assert vault_fingerprint(public) == before_public
    assert not production_public_v1_root().exists()

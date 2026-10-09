"""DUJI_EXPLICIT_RECOVERY_SESSION_PINNING_V1. No live FE. No deploy."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

from app.market_time import CN_TZ
from app.research.duji_auto_daily_v1.markers import write_marker
from app.research.duji_local_daily_entry_v1.calendar_gate import classify_target_session
from app.research.duji_local_daily_entry_v1.constants import (
    EXPECTED_DOUBLE_PROSPECTIVE_PROTOCOL_SHA256,
    STATUS_MARKET_CLOSED,
)
from app.research.duji_local_daily_entry_v1.orchestrator import DailyHooks, run_local_daily
from app.research.forward_evidence.calendar_index import TradingCalendar

CLOSED_070 = date(2026, 10, 7)
OPEN_080 = date(2026, 10, 8)
WALL_090 = date(2026, 10, 9)


def _now(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, 16, 40, tzinfo=CN_TZ)


def _oct_calendar() -> TradingCalendar:
    rows = []
    day = date(2026, 10, 1)
    opens = {date(2026, 10, 8), date(2026, 10, 9)}
    while day <= date(2026, 10, 9):
        rows.append({"cal_date": day.strftime("%Y%m%d"), "is_open": 1 if day in opens else 0})
        day = date.fromordinal(day.toordinal() + 1)
    return TradingCalendar(rows)


def _failed_marker(repo: Path, shanghai_date: str) -> None:
    write_marker(
        repo,
        shanghai_date=shanghai_date,
        final_status="BLOCKED_RUNTIME_DEPENDENCY",
        exit_code=2,
        invoked=True,
    )


def _hooks(seen: dict[str, date]) -> DailyHooks:
    def mark(name: str):
        def run(*, session, **_k):
            seen[name] = session
            extra = {"status": "PASS"}
            if name == "FE":
                extra["strength_contract_status"] = "PASS"
                extra["report"] = {"strength_evidence_contract": {"final_status": "PASS"}}
            if name == "PROSPECTIVE":
                extra["protocol_sha256"] = EXPECTED_DOUBLE_PROSPECTIVE_PROTOCOL_SHA256
            if name == "PUBLISHER":
                extra["snapshot"] = {}
            if name == "COMMIT":
                extra["expected_release_sha"] = "abc123"
            return extra

        return run

    return DailyHooks(
        runtime_dependency_preflight=lambda **_k: {"final_status": "PASS"},
        strength_reference_preflight=lambda **_k: {"final_status": "PASS"},
        calendar_loader=lambda _repo: _oct_calendar(),
        market_probe=mark("MARKET_PROBE"),
        fe=mark("FE"),
        perf=mark("PERF"),
        a20=mark("A20_A40"),
        prospective=mark("PROSPECTIVE"),
        publisher=mark("PUBLISHER"),
        ingest=mark("INGEST"),
        strength_sidecar=mark("STRENGTH_SIDECAR"),
        double_trend=mark("DOUBLE_TREND_PUBLICATION"),
        commit_website=mark("COMMIT"),
        unified_gates=lambda **_k: {"status": "PASS"},
        data_only_release=lambda **_k: {"status": "PASS", "root_head": "abc123"},
        auth_preflight=lambda **_k: {"final_status": "AUTH_READY_FOR_UNATTENDED_DEPLOY"},
        website_resolver=lambda _explicit: Path("/tmp/duji-test-website"),
        git_head_resolver=lambda _repo: "b" * 40,
    )


def test_resume_pins_open_session_despite_later_wall_clock(tmp_path: Path) -> None:
    _failed_marker(tmp_path, "2026-10-08")
    seen: dict[str, date] = {}
    receipt = run_local_daily(
        repo=tmp_path,
        website_root=tmp_path / "site",
        dry_run=False,
        now=_now(WALL_090),
        hooks=_hooks(seen),
        log_dir=tmp_path / "logs",
        execute_production=False,
        resume_auto_failure="2026-10-08",
    )
    assert receipt["requested_recovery_date"] == "2026-10-08"
    assert receipt["target_session"] == "2026-10-08"
    assert receipt["target_session"] != "2026-10-09"
    calendar = next(row for row in receipt["stages"] if row["name"] == "CALENDAR")
    assert calendar["status"] == "OPEN"
    assert calendar["target_session"] == "2026-10-08"
    assert seen["MARKET_PROBE"] == OPEN_080
    assert seen["FE"] == OPEN_080
    assert seen["PUBLISHER"] == OPEN_080
    assert seen["INGEST"] == OPEN_080
    assert all(value == OPEN_080 for value in seen.values())


def test_normal_daily_still_uses_natural_date(tmp_path: Path) -> None:
    seen: dict[str, date] = {}
    receipt = run_local_daily(
        repo=tmp_path,
        website_root=tmp_path / "site",
        dry_run=False,
        now=_now(WALL_090),
        hooks=_hooks(seen),
        log_dir=tmp_path / "logs",
        execute_production=False,
    )
    assert receipt.get("requested_recovery_date") is None
    assert receipt["target_session"] == "2026-10-09"
    assert seen["MARKET_PROBE"] == WALL_090
    assert seen["FE"] == WALL_090
    assert seen["PUBLISHER"] == WALL_090


def test_resume_closed_does_not_force_open(tmp_path: Path) -> None:
    _failed_marker(tmp_path, "2026-10-07")
    seen: dict[str, date] = {}
    receipt = run_local_daily(
        repo=tmp_path,
        website_root=tmp_path / "site",
        dry_run=False,
        now=_now(WALL_090),
        hooks=_hooks(seen),
        log_dir=tmp_path / "logs",
        execute_production=False,
        resume_auto_failure="2026-10-07",
    )
    assert receipt["requested_recovery_date"] == "2026-10-07"
    assert receipt["target_session"] == "2026-10-07"
    assert receipt["final_status"] == STATUS_MARKET_CLOSED
    assert receipt["failed_gate"] == "CALENDAR"
    assert "MARKET_PROBE" not in seen
    assert "FE" not in seen


def test_requested_recovery_date_cannot_mutate_downstream(tmp_path: Path, monkeypatch) -> None:
    _failed_marker(tmp_path, "2026-10-08")

    def drifted(repo, **kwargs):
        payload = classify_target_session(repo, **kwargs)
        payload["target_session"] = "2026-10-09"
        return payload

    monkeypatch.setattr(
        "app.research.duji_local_daily_entry_v1.orchestrator.classify_target_session",
        drifted,
    )
    seen: dict[str, date] = {}
    receipt = run_local_daily(
        repo=tmp_path,
        website_root=tmp_path / "site",
        dry_run=False,
        now=_now(WALL_090),
        hooks=_hooks(seen),
        log_dir=tmp_path / "logs",
        execute_production=False,
        resume_auto_failure="2026-10-08",
    )
    assert receipt["final_status"] == "RECOVERY_SESSION_DRIFT"
    assert "FE" not in seen
    assert "MARKET_PROBE" not in seen


def test_resume_calls_fe_once(tmp_path: Path) -> None:
    _failed_marker(tmp_path, "2026-10-08")
    calls = {"fe": 0}

    hooks = _hooks({})
    original = hooks.fe

    def fe(*, session, **kwargs):
        calls["fe"] += 1
        return original(session=session, **kwargs)

    hooks.fe = fe
    run_local_daily(
        repo=tmp_path,
        website_root=tmp_path / "site",
        dry_run=False,
        now=_now(WALL_090),
        hooks=hooks,
        log_dir=tmp_path / "logs",
        execute_production=False,
        resume_auto_failure="2026-10-08",
    )
    assert calls["fe"] == 1

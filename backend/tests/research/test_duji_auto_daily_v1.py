"""DUJI auto daily V1. Scheduler only; does not run live FE or Production."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from app.research.duji_auto_daily_v1.clock import snapshot
from app.research.duji_auto_daily_v1.constants import (
    AUTO_RETRY,
    KIND_CLOSED,
    KIND_FAILED,
    KIND_SUCCESS,
    LAUNCHD_LABEL,
    STALE_LOCK_SECONDS,
)
from app.research.duji_auto_daily_v1.decide import decide
from app.research.duji_auto_daily_v1.execution_lock import (
    acquire_execution_lock,
    inspect_lock,
    lock_path,
    recover_stale_lock,
    release_execution_lock,
)
from app.research.duji_auto_daily_v1.markers import load_marker, write_marker
from app.research.duji_auto_daily_v1.orchestrator import run_auto_daily
from app.research.duji_auto_daily_v1.plist import render_plist
from app.research.duji_auto_daily_v1.status import format_status
from app.research.duji_local_daily_entry_v1.orchestrator import DailyHooks, run_local_daily
from app.research.forward_evidence.calendar_index import TradingCalendar
from app.market_time import CN_TZ

SH = ZoneInfo("Asia/Shanghai")
UTC = ZoneInfo("UTC")
LDN = ZoneInfo("Europe/London")
TOKEN = "duji-secret-token-value-TEST-ONLY"


def _sh(year: int, month: int, day: int, hour: int, minute: int) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=SH)


def _calendar() -> TradingCalendar:
    return TradingCalendar([{"cal_date": "20260929", "is_open": 1}, {"cal_date": "20260930", "is_open": 1}])


def test_t1_before_shanghai_1630_no_invoke(tmp_path: Path) -> None:
    called = {"n": 0}
    receipt = run_auto_daily(
        repo=tmp_path,
        now=_sh(2026, 9, 29, 16, 29),
        simulate=True,
        invoke=lambda: called.__setitem__("n", called["n"] + 1) or {"exit_code": 0, "final_status": "PRODUCTION_PASS"},
        log_dir=tmp_path / "logs",
    )
    assert receipt["invoked"] is False
    assert receipt["decision"] == "BEFORE_TARGET_WINDOW"
    assert called["n"] == 0


def test_t2_after_1630_invoke_once(tmp_path: Path) -> None:
    called = {"n": 0}

    def invoke():
        called["n"] += 1
        return {"exit_code": 0, "final_status": "PRODUCTION_PASS", "deployment_id": "dpl_sim"}

    receipt = run_auto_daily(repo=tmp_path, now=_sh(2026, 9, 29, 16, 30), simulate=True, invoke=invoke, log_dir=tmp_path / "logs")
    assert receipt["invoked"] is True
    assert called["n"] == 1
    assert load_marker(tmp_path, "2026-09-29")["kind"] == KIND_SUCCESS


def test_t3_same_date_second_trigger_no_invoke(tmp_path: Path) -> None:
    called = {"n": 0}

    def invoke():
        called["n"] += 1
        return {"exit_code": 0, "final_status": "PRODUCTION_PASS"}

    run_auto_daily(repo=tmp_path, now=_sh(2026, 9, 29, 16, 30), simulate=True, invoke=invoke, log_dir=tmp_path / "logs")
    second = run_auto_daily(repo=tmp_path, now=_sh(2026, 9, 29, 17, 0), simulate=True, invoke=invoke, log_dir=tmp_path / "logs")
    assert called["n"] == 1
    assert second["invoked"] is False
    assert second["decision"] == "ALREADY_ATTEMPTED"


def test_t4_running_lock_no_invoke(tmp_path: Path) -> None:
    handle = acquire_execution_lock(tmp_path, holder="manual")
    assert handle.owned
    called = {"n": 0}
    receipt = run_auto_daily(
        repo=tmp_path,
        now=_sh(2026, 9, 29, 16, 45),
        simulate=True,
        invoke=lambda: called.__setitem__("n", 1) or {"exit_code": 0, "final_status": "PRODUCTION_PASS"},
        log_dir=tmp_path / "logs",
    )
    assert receipt["invoked"] is False
    assert receipt["decision"] == "RUNNING_LOCK"
    assert called["n"] == 0
    release_execution_lock(handle)


def test_t5_stale_lock_recovery(tmp_path: Path) -> None:
    path = lock_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir()
    (path / "meta.json").write_text(
        json.dumps({"pid": 999999, "started_at": "2000-01-01T00:00:00+00:00", "holder": "dead"}),
        encoding="utf-8",
    )
    now = datetime(2026, 9, 29, 10, 0, tzinfo=UTC)
    assert inspect_lock(tmp_path, now=now)["stale"] is True
    assert recover_stale_lock(tmp_path, now=now) is True
    assert inspect_lock(tmp_path, now=now)["exists"] is False
    called = {"n": 0}
    receipt = run_auto_daily(
        repo=tmp_path,
        now=_sh(2026, 9, 29, 16, 31),
        simulate=True,
        invoke=lambda: called.__setitem__("n", called["n"] + 1) or {"exit_code": 0, "final_status": "PRODUCTION_PASS"},
        log_dir=tmp_path / "logs",
    )
    assert receipt["invoked"] is True
    assert called["n"] == 1
    assert STALE_LOCK_SECONDS >= 3600


def test_t6_market_closed_completed_no_deploy(tmp_path: Path) -> None:
    receipt = run_auto_daily(
        repo=tmp_path,
        now=_sh(2026, 9, 29, 16, 30),
        simulate=True,
        invoke=lambda: {"exit_code": 0, "final_status": "MARKET_CLOSED", "deployment_id": None},
        log_dir=tmp_path / "logs",
    )
    marker = load_marker(tmp_path, "2026-09-29")
    assert receipt["invoked"] is True
    assert marker["kind"] == KIND_CLOSED
    assert marker["deployment_id"] is None
    second = decide(tmp_path, now=_sh(2026, 9, 29, 18, 0))
    assert second.invoke is False


def test_t7_blocked_failure_marker_no_retry(tmp_path: Path) -> None:
    run_auto_daily(
        repo=tmp_path,
        now=_sh(2026, 9, 29, 16, 30),
        simulate=True,
        invoke=lambda: {"exit_code": 2, "final_status": "BLOCKED_INCOMPLETE_MARKET_DATA"},
        log_dir=tmp_path / "logs",
    )
    assert load_marker(tmp_path, "2026-09-29")["kind"] == KIND_FAILED
    called = {"n": 0}
    second = run_auto_daily(
        repo=tmp_path,
        now=_sh(2026, 9, 29, 17, 30),
        simulate=True,
        invoke=lambda: called.__setitem__("n", 1) or {"exit_code": 0, "final_status": "PRODUCTION_PASS"},
        log_dir=tmp_path / "logs",
    )
    assert called["n"] == 0
    assert second["decision"] == "ALREADY_ATTEMPTED"
    assert AUTO_RETRY is False


def test_t8_deploy_failure_no_retry(tmp_path: Path) -> None:
    run_auto_daily(
        repo=tmp_path,
        now=_sh(2026, 9, 29, 16, 30),
        simulate=True,
        invoke=lambda: {"exit_code": 2, "final_status": "PRODUCTION_DEPLOY_FAILED"},
        log_dir=tmp_path / "logs",
    )
    assert load_marker(tmp_path, "2026-09-29")["kind"] == KIND_FAILED
    called = {"n": 0}
    run_auto_daily(
        repo=tmp_path,
        now=_sh(2026, 9, 29, 19, 0),
        simulate=True,
        invoke=lambda: called.__setitem__("n", 1) or {"exit_code": 0, "final_status": "PRODUCTION_PASS"},
        log_dir=tmp_path / "logs",
    )
    assert called["n"] == 0


def test_t9_next_trigger_same_date_after_failure_no_invoke(tmp_path: Path) -> None:
    write_marker(
        tmp_path,
        shanghai_date="2026-09-29",
        final_status="POST_DEPLOY_SHA_GATE",
        exit_code=2,
        invoked=True,
    )
    decision = decide(tmp_path, now=_sh(2026, 9, 29, 20, 0))
    assert decision.invoke is False
    assert decision.reason == "ALREADY_ATTEMPTED"


def test_t10_dst_bst_mapping() -> None:
    now = datetime(2026, 6, 15, 8, 30, tzinfo=UTC)
    clocks = snapshot(now)
    assert clocks.shanghai_hhmm == "16:30"
    assert clocks.london_hhmm == "09:30"
    assert clocks.london_tzname == "BST"
    assert clocks.window_reached is True


def test_t11_dst_gmt_mapping() -> None:
    now = datetime(2026, 1, 15, 8, 30, tzinfo=UTC)
    clocks = snapshot(now)
    assert clocks.shanghai_hhmm == "16:30"
    assert clocks.london_hhmm == "08:30"
    assert clocks.london_tzname == "GMT"
    assert clocks.window_reached is True


def test_t12_wake_after_1630_same_shanghai_date_one_invoke(tmp_path: Path) -> None:
    called = {"n": 0}

    def invoke():
        called["n"] += 1
        return {"exit_code": 0, "final_status": "PRODUCTION_PASS"}

    receipt = run_auto_daily(repo=tmp_path, now=_sh(2026, 9, 29, 22, 10), simulate=True, invoke=invoke, log_dir=tmp_path / "logs")
    assert receipt["invoked"] is True
    assert receipt["shanghai_date"] == "2026-09-29"
    assert called["n"] == 1


def test_t13_wake_next_shanghai_date_no_backfill(tmp_path: Path) -> None:
    write_marker(
        tmp_path,
        shanghai_date="2026-09-29",
        final_status="PRODUCTION_PASS",
        exit_code=0,
        invoked=True,
    )
    before = decide(tmp_path, now=_sh(2026, 9, 30, 10, 0))
    assert before.invoke is False
    assert before.shanghai_date == "2026-09-30"
    assert before.reason == "BEFORE_TARGET_WINDOW"
    called = {"n": 0}
    later = run_auto_daily(
        repo=tmp_path,
        now=_sh(2026, 9, 30, 16, 30),
        simulate=True,
        invoke=lambda: called.__setitem__("n", 1) or {"exit_code": 0, "final_status": "PRODUCTION_PASS"},
        log_dir=tmp_path / "logs",
    )
    assert later["shanghai_date"] == "2026-09-30"
    assert "2026-09-29" not in str(later.get("decision") or "")
    assert load_marker(tmp_path, "2026-09-29")["final_status"] == "PRODUCTION_PASS"


def test_t14_secret_leakage(tmp_path: Path) -> None:
    receipt = run_auto_daily(
        repo=tmp_path,
        now=_sh(2026, 9, 29, 16, 30),
        simulate=True,
        invoke=lambda: {"exit_code": 0, "final_status": "PRODUCTION_PASS", "VERCEL_TOKEN": TOKEN, "token": TOKEN},
        log_dir=tmp_path / "logs",
    )
    blob = json.dumps(receipt) + Path(receipt["log_path"]).read_text(encoding="utf-8")
    assert TOKEN not in blob
    assert "VERCEL_TOKEN" not in blob
    xml = render_plist(
        wrapper=tmp_path / "duji_auto_daily.sh",
        website_repo=tmp_path / "site",
        stdout_path=tmp_path / "out.log",
        stderr_path=tmp_path / "err.log",
        working_directory=tmp_path,
        local_bin=tmp_path / "bin",
    )
    assert TOKEN not in xml
    assert "VERCEL_TOKEN" not in xml


def test_t15_plist_valid(tmp_path: Path) -> None:
    dest = tmp_path / "co.uk.dujee.daily.plist"
    dest.write_text(
        render_plist(
            wrapper=Path("/tmp/duji_auto_daily.sh"),
            website_repo=Path("/tmp/site"),
            stdout_path=Path("/tmp/out.log"),
            stderr_path=Path("/tmp/err.log"),
            working_directory=Path("/tmp"),
            local_bin=Path("/tmp/bin"),
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(["plutil", "-lint", str(dest)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0
    assert "OK" in (proc.stdout or "")


def test_t16_launchd_loaded() -> None:
    proc = subprocess.run(
        ["launchctl", "print", f"gui/{os.getuid()}/{LAUNCHD_LABEL}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (proc.stdout or "") + (proc.stderr or "")
    assert LAUNCHD_LABEL in (proc.stdout or "")


def test_t17_status_command_read_only(tmp_path: Path, monkeypatch) -> None:
    write_marker(
        tmp_path,
        shanghai_date="2026-09-29",
        final_status="PRODUCTION_PASS",
        exit_code=0,
        deployment_id="dpl_status",
        invoked=True,
    )
    monkeypatch.setattr("app.research.duji_auto_daily_v1.status.launchd_loaded", lambda uid=None: True)
    text = format_status(tmp_path)
    assert "DUJI AUTO DAILY" in text
    assert "LOADED" in text
    assert "16:30 Asia/Shanghai" in text
    assert "2026-09-29" in text
    assert "PRODUCTION_PASS" in text
    assert "dpl_status" in text
    assert "Auto Retry         NO" in text
    assert TOKEN not in text


def test_invoke_keeps_tushare_drops_vercel(monkeypatch) -> None:
    captured: dict = {}

    def fake_run(cmd, **kwargs):
        captured["env"] = kwargs.get("env") or {}

        class Proc:
            returncode = 0
            stdout = "FINAL_STATUS DRY_RUN_OK\n"
            stderr = ""

        return Proc()

    monkeypatch.setattr("app.research.duji_auto_daily_v1.invoke.subprocess.run", fake_run)
    monkeypatch.setenv("TUSHARE_TOKEN", "tushare-test-value")
    monkeypatch.setenv("VERCEL_TOKEN", "vercel-secret")
    from app.research.duji_auto_daily_v1.invoke import invoke_duji_daily

    invoke_duji_daily(launcher="/bin/true")
    assert captured["env"]["TUSHARE_TOKEN"] == "tushare-test-value"
    assert "VERCEL_TOKEN" not in captured["env"]


def test_manual_auto_share_execution_lock(tmp_path: Path) -> None:
    handle = acquire_execution_lock(tmp_path, holder="auto")
    receipt = run_local_daily(
        repo=tmp_path,
        website_root=tmp_path / "site",
        dry_run=False,
        now=datetime(2026, 9, 29, 16, 0, tzinfo=CN_TZ),
        hooks=DailyHooks(calendar_loader=lambda _repo: _calendar()),
        log_dir=tmp_path / "logs",
        execute_production=False,
    )
    assert receipt["final_status"] == "EXECUTION_LOCK_HELD"
    assert receipt["production_attempted"] is False
    release_execution_lock(handle)

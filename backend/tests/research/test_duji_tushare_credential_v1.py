"""Tushare runtime credential adapter. No live daily. No Production."""

from __future__ import annotations

import io
import json
import os
import subprocess
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from app.market_time import CN_TZ
from app.research.duji_auto_daily_v1.constants import AUTO_RETRY, KIND_FAILED
from app.research.duji_auto_daily_v1.decide import decide
from app.research.duji_auto_daily_v1.invoke import invoke_duji_daily
from app.research.duji_auto_daily_v1.markers import load_marker, write_marker
from app.research.duji_auto_daily_v1.recovery import authorize_resume_auto_failure, load_recovery, write_recovery_marker
from app.research.duji_local_daily_entry_v1.orchestrator import DailyHooks, run_local_daily
from app.research.duji_tushare_credential_v1 import (
    ENV_NAME,
    KEYCHAIN_SERVICE,
    STATUS_BLOCKED,
    apply_tushare_credential,
    preflight_tushare_credential,
)
from app.research.duji_unattended_production_auth_v1.auth_preflight import run_auth_preflight
from app.research.forward_evidence.calendar_index import TradingCalendar

SECRET = "tushare-keychain-test-secret-NOT-FOR-GIT"
SH = ZoneInfo("Asia/Shanghai")


def _calendar() -> TradingCalendar:
    return TradingCalendar([{"cal_date": "20260930", "is_open": 1}])


def _open_hooks(*, market_called: dict, site: Path) -> DailyHooks:
    def market(**_k):
        market_called["n"] = market_called.get("n", 0) + 1
        return {"status": "PASS", "wrote_official_market_files": False, "daily": 1, "unknown_missing": 0}

    return DailyHooks(
        runtime_dependency_preflight=lambda **_k: {"final_status": "PASS"},
        strength_reference_preflight=lambda **_k: {"final_status": "PASS"},
        calendar_loader=lambda _repo: _calendar(),
        website_resolver=lambda _w: site,
        market_probe=market,
        fe=lambda **_k: {"status": "PASS", "fe_action": "SKIP"},
        perf=lambda **_k: {"status": "PASS"},
        a20=lambda **_k: {"status": "PASS"},
        prospective=lambda **_k: {"status": "PASS"},
        publisher=lambda **_k: {"status": "PASS", "snapshot": {}},
        ingest=lambda **_k: {"status": "PASS"},
        strength_sidecar=lambda **_k: {"status": "PASS"},
        double_trend=lambda **_k: {"status": "PASS"},
        commit_website=lambda **_k: {"status": "PASS"},
        unified_gates=lambda **_k: {"status": "PASS"},
        data_only_release=lambda **_k: {"status": "PASS", "release_sha": "a" * 40},
        auth_preflight=lambda **_k: {"status": "PASS"},
        production=lambda **_k: {
            "status": "PASS",
            "final_status": "PRODUCTION_PASS",
            "deploy_status": "PASS",
            "sha_status": "PASS",
            "smoke_status": "PASS",
            "production_attempted": False,
            "production_changed": False,
            "deploy_count": 0,
        },
    )


def test_t1_launchd_like_env_keychain_injects(monkeypatch) -> None:
    monkeypatch.delenv(ENV_NAME, raising=False)
    child = {"PATH": "/usr/bin", "HOME": os.environ.get("HOME", ""), "USER": os.environ.get("USER", "")}
    meta = apply_tushare_credential(env=child, keychain_reader=lambda: SECRET)
    assert meta["found"] is True
    assert meta["source"] == "KEYCHAIN"
    assert child[ENV_NAME] == SECRET
    assert "token" not in meta


def test_t2_no_env_no_keychain_blocks_before_market(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(ENV_NAME, raising=False)
    called: dict = {}
    receipt = run_local_daily(
        repo=tmp_path,
        dry_run=False,
        now=datetime(2026, 9, 30, 16, 40, tzinfo=CN_TZ),
        hooks=_open_hooks(market_called=called, site=tmp_path / "site"),
        log_dir=tmp_path / "logs",
        execute_production=False,
        tushare_keychain_reader=lambda: None,
    )
    assert receipt["final_status"] == STATUS_BLOCKED
    assert receipt["failed_gate"] == "TUSHARE_CREDENTIAL"
    assert called.get("n", 0) == 0
    assert SECRET not in json.dumps(receipt)


def test_t3_env_credential_skips_keychain(monkeypatch) -> None:
    monkeypatch.setenv(ENV_NAME, SECRET)
    looked = {"n": 0}

    def reader():
        looked["n"] += 1
        raise AssertionError("keychain must not be consulted when env is set")

    meta = apply_tushare_credential(keychain_reader=reader)
    assert meta["found"] is True
    assert meta["source"] == "ENV"
    assert looked["n"] == 0


def test_t4_t5_t6_t7_secret_absent_outputs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(ENV_NAME, SECRET)
    called: dict = {}
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    with redirect_stdout(buf_out), redirect_stderr(buf_err):
        receipt = run_local_daily(
            repo=tmp_path,
            dry_run=False,
            now=datetime(2026, 9, 30, 16, 40, tzinfo=CN_TZ),
            hooks=_open_hooks(market_called=called, site=tmp_path / "site"),
            log_dir=tmp_path / "logs",
            execute_production=False,
        )
    blob = buf_out.getvalue() + buf_err.getvalue() + json.dumps(receipt)
    for path in (tmp_path / "logs").rglob("*.log"):
        blob += path.read_text(encoding="utf-8")
    write_marker(
        tmp_path,
        shanghai_date="2026-09-30",
        final_status="TokenMissingError",
        exit_code=2,
        invoked=True,
    )
    marker = load_marker(tmp_path, "2026-09-30") or {}
    blob += json.dumps(marker)
    assert SECRET not in blob
    assert receipt["tushare_preflight_found"] == "YES"


def test_t8_secret_absent_git_diff() -> None:
    proc = subprocess.run(
        ["git", "diff", "--", "backend/app/research", "scripts", "backend/tests/research"],
        capture_output=True,
        text=True,
        check=False,
        cwd="/Users/user/Desktop/a-stock-strategy-arena",
    )
    text = (proc.stdout or "") + (proc.stderr or "")
    assert SECRET not in text
    assert "TUSHARE_TOKEN=" not in text or "os.environ" in text


def test_t9_manual_and_auto_share_adapter(monkeypatch) -> None:
    monkeypatch.delenv(ENV_NAME, raising=False)
    captured: dict = {}

    def fake_run(cmd, **kwargs):
        captured["env"] = kwargs.get("env") or {}

        class Proc:
            returncode = 0
            stdout = "FINAL_STATUS DRY_RUN_OK\n"
            stderr = ""

        return Proc()

    monkeypatch.setattr("app.research.duji_auto_daily_v1.invoke.subprocess.run", fake_run)
    invoke_duji_daily(launcher="/bin/true", env={})
    # adapter module identity
    import app.research.duji_local_daily_entry_v1.orchestrator as orch
    import app.research.duji_auto_daily_v1.invoke as inv

    assert "duji_tushare_credential_v1" in orch.__file__ or "preflight_tushare_credential" in orch.__dict__.get(
        "run_local_daily"
    ).__code__.co_names
    assert "apply_tushare_credential" in inv.invoke_duji_daily.__code__.co_names


def test_t10_vercel_keychain_unaffected(monkeypatch) -> None:
    monkeypatch.delenv("VERCEL_TOKEN", raising=False)
    monkeypatch.setenv(ENV_NAME, SECRET)
    apply_tushare_credential()
    result = run_auth_preflight(
        env={},
        keychain_reader=lambda: "vercel-test-token",
        api_get=lambda url: (
            (200, {"user": {"username": "xqu2023"}})
            if "/v2/user" in url
            else (200, {"id": "prj_LekiBAx7hg9d49ziIjtBIKzYa9dN", "name": "duji"})
        ),
        require_durable=True,
    )
    assert result["auth_storage_model"] == "MACOS_KEYCHAIN"
    assert result["auth_identity"] == "xqu2023"
    assert AUTO_RETRY is False
    assert KEYCHAIN_SERVICE == "duji-tushare-token"


def test_resume_preserves_failed_marker(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(ENV_NAME, SECRET)
    original = write_marker(
        tmp_path,
        shanghai_date="2026-09-30",
        final_status="TokenMissingError",
        exit_code=2,
        invoked=True,
    )
    assert original["kind"] == KIND_FAILED
    decision = decide(tmp_path, now=datetime(2026, 9, 30, 18, 0, tzinfo=SH))
    assert decision.invoke is False
    assert decision.reason == "ALREADY_ATTEMPTED"
    called: dict = {}
    receipt = run_local_daily(
        repo=tmp_path,
        dry_run=False,
        now=datetime(2026, 9, 30, 16, 40, tzinfo=CN_TZ),
        hooks=_open_hooks(market_called=called, site=tmp_path / "site"),
        log_dir=tmp_path / "logs",
        execute_production=False,
        resume_auto_failure="2026-09-30",
    )
    kept = load_marker(tmp_path, "2026-09-30")
    assert kept is not None
    assert kept["kind"] == KIND_FAILED
    assert kept["final_status"] == "TokenMissingError"
    recovery = load_recovery(tmp_path, "2026-09-30")
    assert recovery is not None
    assert recovery["original_preserved"] is True
    assert recovery["auto_retry"] is False
    assert receipt["original_auto_marker_preserved"] is True
    assert authorize_resume_auto_failure(tmp_path, "2026-09-30")["kind"] == KIND_FAILED
    write_recovery_marker(
        tmp_path,
        shanghai_date="2026-09-30",
        original=kept,
        final_status="PRODUCTION_PASS",
        exit_code=0,
    )
    assert load_marker(tmp_path, "2026-09-30")["kind"] == KIND_FAILED
    assert AUTO_RETRY is False

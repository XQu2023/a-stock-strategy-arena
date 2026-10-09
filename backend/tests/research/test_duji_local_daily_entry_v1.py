"""DUJI local daily entry V1. Does not run live FE, vendor fetch, or Production deploy."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
from datetime import date, datetime
from pathlib import Path

from app.market_time import CN_TZ
from app.research.double_stock_continuous_discovery_v1.constants import PHASE5_PARENT_PROTOCOL_SHA256
from app.research.double_stock_continuous_discovery_v1.recent_month_screen import EXPECTED_PROTOCOL_SHA256
from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.duji_local_daily_entry_v1.constants import (
    EXPECTED_DOUBLE_PROSPECTIVE_PROTOCOL_SHA256,
    STAGE_ORDER,
    STATUS_DRY_RUN,
    STATUS_INCOMPLETE,
    STATUS_MARKET_CLOSED,
    STATUS_PRODUCTION_PASS,
)
from app.research.duji_local_daily_entry_v1.orchestrator import DailyHooks, run_local_daily
from app.research.duji_local_daily_entry_v1.prospective_adapter import assert_protocol_sha_preserved
from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.paths import repo_root

CLOSED = date(2026, 9, 27)
OPEN = date(2026, 9, 28)
TOKEN = "duji-secret-token-value-TEST-ONLY"
HISTORICAL_RELS = (
    "data/research/double_stock_continuous_discovery_v1/prospective_v1/forward_ledger.jsonl",
    "data/research/double_stock_continuous_discovery_v1/prospective_v1/protocol.json",
    "data/research/double_stock_continuous_discovery_v1/prospective_v1/protocol.sha256",
    "data/research/double_stock_continuous_discovery_v1/prospective_v1/state.json",
    "data/research/duji_a20_a40_forward_live_v1/forward_ledger.jsonl",
)


def _hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in HISTORICAL_RELS:
        path = root / rel
        if path.is_file():
            out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


BEFORE_HASHES = _hashes(repo_root())


def _calendar() -> TradingCalendar:
    rows = []
    day = date(2026, 9, 1)
    opens = {
        date(2026, 9, 1),
        date(2026, 9, 2),
        date(2026, 9, 3),
        date(2026, 9, 4),
        date(2026, 9, 7),
        date(2026, 9, 8),
        date(2026, 9, 9),
        date(2026, 9, 10),
        date(2026, 9, 11),
        date(2026, 9, 14),
        date(2026, 9, 15),
        date(2026, 9, 16),
        date(2026, 9, 17),
        date(2026, 9, 18),
        date(2026, 9, 21),
        date(2026, 9, 22),
        date(2026, 9, 23),
        date(2026, 9, 24),
        date(2026, 9, 28),
    }
    while day <= date(2026, 9, 30):
        rows.append({"cal_date": day.strftime("%Y%m%d"), "is_open": 1 if day in opens else 0})
        day = date.fromordinal(day.toordinal() + 1)
    return TradingCalendar(rows)


def _now(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, 16, 0, tzinfo=CN_TZ)


def _recorder() -> tuple[list[str], DailyHooks]:
    order: list[str] = []

    def mark(name: str, **extra):
        def run(**_kwargs):
            order.append(name)
            payload = {"status": "PASS", **extra}
            return payload

        return run

    hooks = DailyHooks(
        runtime_dependency_preflight=lambda **_k: {"final_status": "PASS"},
        strength_reference_preflight=lambda **_k: {"final_status": "PASS"},
        calendar_loader=lambda _repo: _calendar(),
        market_probe=mark("MARKET_PROBE"),
        fe=mark("FE", s9_count=1, practical_count=1, d1_status="PASS", report={}),
        perf=mark("PERF"),
        a20=mark("A20_A40"),
        prospective=mark("PROSPECTIVE", protocol_sha256=EXPECTED_DOUBLE_PROSPECTIVE_PROTOCOL_SHA256),
        publisher=mark("PUBLISHER", snapshot={}),
        ingest=mark("INGEST"),
        strength_sidecar=mark("STRENGTH_SIDECAR"),
        double_trend=mark("DOUBLE_TREND_PUBLICATION"),
        commit_website=mark("COMMIT_WEBSITE_DATA", expected_release_sha="abc123"),
        unified_gates=mark("UNIFIED_B1_ANTI_ROLLBACK"),
        data_only_release=mark("DATA_ONLY_RELEASE", root_head="abc123"),
        auth_preflight=mark("AUTH_PREFLIGHT", final_status="AUTH_READY_FOR_UNATTENDED_DEPLOY"),
        website_resolver=lambda _explicit: Path("/tmp/duji-test-website"),
        git_head_resolver=lambda _repo: "b" * 40,
    )
    return order, hooks


def _run(tmp_path: Path, *, now: date, dry_run: bool, hooks: DailyHooks, execute_production: bool | None = None):
    if hooks.runtime_dependency_preflight is None:
        hooks.runtime_dependency_preflight = lambda **_k: {"final_status": "PASS"}
    if hooks.strength_reference_preflight is None:
        hooks.strength_reference_preflight = lambda **_k: {"final_status": "PASS"}
    return run_local_daily(
        repo=tmp_path,
        website_root=tmp_path / "site",
        dry_run=dry_run,
        now=_now(now),
        hooks=hooks,
        log_dir=tmp_path / "logs",
        execute_production=execute_production,
    )


def test_t1_closed_does_not_call_market_provider(tmp_path: Path) -> None:
    called: list[str] = []

    def probe(**_k):
        called.append("probe")
        raise AssertionError("market provider must not run on CLOSED")

    def fe(**_k):
        called.append("fe")
        raise AssertionError("FE must not run on CLOSED")

    hooks = DailyHooks(
        calendar_loader=lambda _repo: _calendar(),
        market_probe=probe,
        fe=fe,
        market_vendor=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("vendor")),
    )
    receipt = _run(tmp_path, now=CLOSED, dry_run=False, hooks=hooks)
    assert receipt["final_status"] == STATUS_MARKET_CLOSED
    assert receipt["target_session"] == CLOSED.isoformat()
    assert called == []
    assert receipt["stages"][0]["name"] == "RUNTIME_DEPENDENCY_PREFLIGHT"
    assert receipt["stages"][1]["name"] == "CALENDAR"
    assert all(row["name"] != "MARKET_PROBE" for row in receipt["stages"])


def test_t2_open_incomplete_does_not_call_fe(tmp_path: Path) -> None:
    fe_called = {"n": 0}

    def probe(**_k):
        raise PipelineStop(STATUS_INCOMPLETE, "incomplete")

    def fe(**_k):
        fe_called["n"] += 1
        return {"status": "PASS"}

    hooks = DailyHooks(calendar_loader=lambda _repo: _calendar(), market_probe=probe, fe=fe)
    receipt = _run(tmp_path, now=OPEN, dry_run=False, hooks=hooks)
    assert receipt["final_status"] == STATUS_INCOMPLETE
    assert receipt["failed_gate"] == "MARKET_PROBE"
    assert fe_called["n"] == 0


def test_t3_dry_run_stage_order(tmp_path: Path) -> None:
    order, hooks = _recorder()
    receipt = _run(tmp_path, now=OPEN, dry_run=True, hooks=hooks, execute_production=False)
    assert receipt["final_status"] == STATUS_DRY_RUN
    names = [row["name"] for row in receipt["stages"]]
    assert names == list(STAGE_ORDER)
    assert order == [
        "MARKET_PROBE",
        "FE",
        "PERF",
        "A20_A40",
        "PROSPECTIVE",
        "PUBLISHER",
        "INGEST",
        "STRENGTH_SIDECAR",
        "DOUBLE_TREND_PUBLICATION",
        "COMMIT_WEBSITE_DATA",
        "UNIFIED_B1_ANTI_ROLLBACK",
        "DATA_ONLY_RELEASE",
        "AUTH_PREFLIGHT",
    ]


def test_t4_auth_fail_deploy_count_zero(tmp_path: Path) -> None:
    deploy = {"n": 0}

    def auth(**_k):
        return {"status": "AUTH_BLOCKED", "final_status": "AUTH_BLOCKED"}

    def production(**_k):
        deploy["n"] += 1
        return {"final_status": STATUS_PRODUCTION_PASS, "deploy_count": 1, "deploy_status": "PASS", "sha_status": "PASS", "smoke_status": "PASS"}

    _order, hooks = _recorder()
    hooks.auth_preflight = auth
    hooks.production = production
    receipt = _run(tmp_path, now=OPEN, dry_run=False, hooks=hooks, execute_production=True)
    assert receipt["final_status"] == "AUTH_BLOCKED"
    assert receipt["deploy_count"] == 0
    assert deploy["n"] == 0


def test_t5_deploy_failure_one_attempt_no_retry(tmp_path: Path) -> None:
    deploy = {"n": 0}

    def production(**_k):
        deploy["n"] += 1
        return {
            "final_status": "PRODUCTION_DEPLOY_FAILED",
            "production_attempted": True,
            "deploy_count": 1,
            "retry_count": 0,
            "deploy_status": "FAIL",
            "sha_status": "PASS",
            "smoke_status": "FAIL",
        }

    _order, hooks = _recorder()
    hooks.production = production
    receipt = _run(tmp_path, now=OPEN, dry_run=False, hooks=hooks, execute_production=True)
    assert deploy["n"] == 1
    assert receipt["deploy_count"] == 1
    assert receipt["retry_count"] == 0
    assert receipt["final_status"] == "PRODUCTION_DEPLOY_FAILED"


def test_t6_sha_mismatch_not_pass(tmp_path: Path) -> None:
    _order, hooks = _recorder()
    hooks.production = lambda **_k: {
        "final_status": "POST_DEPLOY_SHA_GATE",
        "production_attempted": True,
        "deploy_count": 1,
        "retry_count": 0,
        "deploy_status": "PASS",
        "sha_status": "FAIL",
        "smoke_status": "FAIL",
        "deployment_id": "dpl_x",
    }
    receipt = _run(tmp_path, now=OPEN, dry_run=False, hooks=hooks, execute_production=True)
    assert receipt["final_status"] != STATUS_PRODUCTION_PASS
    assert receipt["final_status"] == "POST_DEPLOY_SHA_GATE"


def test_t7_live_smoke_failure_not_pass(tmp_path: Path) -> None:
    _order, hooks = _recorder()
    hooks.production = lambda **_k: {
        "final_status": "LIVE_SMOKE_GATE",
        "production_attempted": True,
        "deploy_count": 1,
        "retry_count": 0,
        "deploy_status": "PASS",
        "sha_status": "PASS",
        "smoke_status": "FAIL",
        "deployment_id": "dpl_x",
    }
    receipt = _run(tmp_path, now=OPEN, dry_run=False, hooks=hooks, execute_production=True)
    assert receipt["final_status"] != STATUS_PRODUCTION_PASS
    assert receipt["final_status"] == "LIVE_SMOKE_GATE"


def test_t8_success_only_after_live_smoke(tmp_path: Path) -> None:
    _order, hooks = _recorder()
    hooks.production = lambda **_k: {
        "final_status": STATUS_PRODUCTION_PASS,
        "production_attempted": True,
        "production_changed": True,
        "deploy_count": 1,
        "retry_count": 0,
        "deploy_status": "PASS",
        "sha_status": "PASS",
        "smoke_status": "PASS",
        "deployment_id": "dpl_ok",
    }
    receipt = _run(tmp_path, now=OPEN, dry_run=False, hooks=hooks, execute_production=True)
    names = [row["name"] for row in receipt["stages"]]
    assert names[-1] == "LIVE_SMOKE"
    assert names[-2] == "POST_DEPLOY_SHA"
    assert receipt["final_status"] == STATUS_PRODUCTION_PASS
    assert receipt["deployment_id"] == "dpl_ok"
    assert "PRODUCTION_PASS" in receipt["summary"]


def test_t9_secret_not_in_logs_or_summary(tmp_path: Path) -> None:
    _order, hooks = _recorder()
    hooks.auth_env = {"VERCEL_TOKEN": TOKEN}
    hooks.auth_preflight = lambda **_k: {
        "status": "PASS",
        "final_status": "AUTH_READY_FOR_UNATTENDED_DEPLOY",
        "VERCEL_TOKEN": TOKEN,
        "token": TOKEN,
    }
    hooks.production = lambda **_k: {
        "final_status": STATUS_PRODUCTION_PASS,
        "production_attempted": True,
        "production_changed": True,
        "deploy_count": 1,
        "retry_count": 0,
        "deploy_status": "PASS",
        "sha_status": "PASS",
        "smoke_status": "PASS",
        "deployment_id": "dpl_ok",
        "VERCEL_TOKEN": TOKEN,
    }
    receipt = _run(tmp_path, now=OPEN, dry_run=False, hooks=hooks, execute_production=True)
    blob = json.dumps(receipt) + receipt.get("summary", "")
    log = Path(receipt["log_path"]).read_text(encoding="utf-8")
    assert TOKEN not in blob
    assert TOKEN not in log
    assert "VERCEL_TOKEN" not in blob
    assert "VERCEL_TOKEN" not in log


def test_t10_launcher_works_outside_repo_cwd(tmp_path: Path) -> None:
    repo = repo_root()
    script = repo / "scripts" / "duji_daily.sh"
    assert script.is_file()
    mode = script.stat().st_mode
    if not (mode & stat.S_IXUSR):
        script.chmod(mode | stat.S_IXUSR)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo / "backend")
    proc = subprocess.run(
        ["bash", str(script), "--dry-run", "--log-dir", str(tmp_path / "logs")],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    text = (proc.stdout or "") + (proc.stderr or "")
    assert proc.returncode in {0, 2}
    assert "DUJI DAILY" in text
    assert "FINAL_STATUS" in text
    assert TOKEN not in text


def test_t11_historical_20260928_byte_preserved() -> None:
    after = _hashes(repo_root())
    assert after == BEFORE_HASHES


def test_t13_perf_receives_resolved_git_head(tmp_path: Path, monkeypatch) -> None:
    seen: dict[str, str] = {}

    def fake_perf_stage(repo, sessions, *, calendar, dry_run, git_head, **_kwargs):
        seen["git_head"] = git_head
        return {
            "status": "PERF_READY",
            "sessions": [{"status": "PERF_READY", "session": OPEN.isoformat()}],
            "latest": OPEN.isoformat(),
            "hash": "x",
        }

    monkeypatch.setattr(
        "app.research.duji_daily_pipeline.perf_stage.run_perf_stage",
        fake_perf_stage,
    )
    sha = "c" * 40
    _order, hooks = _recorder()
    hooks.perf = None
    hooks.git_head_resolver = lambda _repo: sha
    receipt = _run(tmp_path, now=OPEN, dry_run=False, hooks=hooks, execute_production=False)
    assert seen["git_head"] == sha
    assert len(seen["git_head"]) == 40
    assert all(ch in "0123456789abcdef" for ch in seen["git_head"])
    assert receipt["research_git_head"] == sha
    assert receipt["final_status"] == STATUS_DRY_RUN


def test_t14_unresolved_git_head_stops_before_later_stages(tmp_path: Path) -> None:
    later: list[str] = []
    _order, hooks = _recorder()
    hooks.git_head_resolver = lambda _repo: (_ for _ in ()).throw(
        PipelineStop("GIT_HEAD_UNRESOLVED", "no authoritative git_head")
    )
    hooks.a20 = lambda **_k: later.append("A20") or {"status": "PASS"}
    hooks.prospective = lambda **_k: later.append("PROSPECTIVE") or {"status": "PASS"}
    hooks.publisher = lambda **_k: later.append("PUBLISHER") or {"status": "PASS", "snapshot": {}}
    hooks.production = lambda **_k: later.append("DEPLOY") or {
        "final_status": STATUS_PRODUCTION_PASS,
        "deploy_count": 1,
        "deploy_status": "PASS",
        "sha_status": "PASS",
        "smoke_status": "PASS",
    }
    receipt = _run(tmp_path, now=OPEN, dry_run=False, hooks=hooks, execute_production=True)
    assert receipt["final_status"] == "GIT_HEAD_UNRESOLVED"
    assert later == []
    names = [row["name"] for row in receipt["stages"]]
    assert "A20_A40" not in names
    assert "PROSPECTIVE" not in names
    assert "PUBLISHER" not in names
    assert "PRODUCTION_DEPLOY" not in names


def test_t15_accepted_fe_is_skip_verified(tmp_path: Path, monkeypatch) -> None:
    ran = {"n": 0}

    def fake_run_session(*_a, **_k):
        ran["n"] += 1
        return 0

    monkeypatch.setattr(
        "app.research.forward_evidence.manual_live_session.existing_committed_session",
        lambda *_a, **_k: True,
    )
    monkeypatch.setattr(
        "app.research.duji_daily_pipeline.fe_stage.run_fe_stage",
        lambda *_a, **_k: {
            "status": "FE_READY",
            "sessions": [{"action": "verified", "status": "FE_READY"}],
        },
    )
    monkeypatch.setattr(
        "app.research.duji_publisher.reader.load_daily_report",
        lambda *_a, **_k: {"new_frozen_s9_signals": 18, "new_practical_v1_signals": 16, "new_d1_entries": 1},
    )
    monkeypatch.setattr(
        "app.research.forward_evidence.manual_live_session.run_session",
        fake_run_session,
    )
    _order, hooks = _recorder()
    hooks.fe = None
    receipt = _run(tmp_path, now=OPEN, dry_run=False, hooks=hooks, execute_production=False)
    assert ran["n"] == 0
    assert receipt["fe_action"] == "SKIP_VERIFIED"


def test_t16_website_repo_env_is_authoritative(tmp_path: Path, monkeypatch) -> None:
    site = tmp_path / "official-website"
    site.mkdir()
    monkeypatch.setenv("DUJI_WEBSITE_REPO", str(site))
    _order, hooks = _recorder()
    hooks.website_resolver = None
    receipt = run_local_daily(
        repo=tmp_path,
        website_root=None,
        dry_run=False,
        now=_now(OPEN),
        hooks=hooks,
        log_dir=tmp_path / "logs",
        execute_production=False,
    )
    assert receipt["production_root"] == str(site.resolve())
    assert receipt["final_status"] == STATUS_DRY_RUN


def test_t17_a20_receives_probe_market_facts(tmp_path: Path) -> None:
    seen: dict[str, object] = {}

    def probe(**_k):
        return {
            "status": "PASS",
            "daily": 5559,
            "daily_basic": 5550,
            "unknown_missing": 0,
            "completeness": "PASS",
            "wrote_official_market_files": False,
        }

    def a20(**kwargs):
        seen.update(kwargs)
        return {"status": "PASS", "A20_NEW_COUNT": 0, "A40_CONFIRMED_COUNT": 0}

    _order, hooks = _recorder()
    hooks.market_probe = probe
    hooks.a20 = a20
    receipt = _run(tmp_path, now=OPEN, dry_run=False, hooks=hooks, execute_production=False)
    market = seen.get("market") or {}
    assert market["daily"] == 5559
    assert market["daily_basic"] == 5550
    assert market["unknown_missing"] == 0
    assert receipt["final_status"] == STATUS_DRY_RUN


def test_t18_a20_blocked_stops_before_later_stages(tmp_path: Path) -> None:
    later: list[str] = []
    _order, hooks = _recorder()
    hooks.a20 = lambda **_k: {"status": "BLOCKED"}
    hooks.prospective = lambda **_k: later.append("PROSPECTIVE") or {"status": "PASS"}
    hooks.publisher = lambda **_k: later.append("PUBLISHER") or {"status": "PASS", "snapshot": {}}
    hooks.production = lambda **_k: later.append("DEPLOY") or {
        "final_status": STATUS_PRODUCTION_PASS,
        "deploy_count": 1,
        "deploy_status": "PASS",
        "sha_status": "PASS",
        "smoke_status": "PASS",
    }
    receipt = _run(tmp_path, now=OPEN, dry_run=False, hooks=hooks, execute_production=True)
    assert receipt["final_status"] == "A20_A40_BLOCKED"
    assert later == []
    names = [row["name"] for row in receipt["stages"]]
    assert "PROSPECTIVE" not in names
    assert "PUBLISHER" not in names
    assert "PRODUCTION_DEPLOY" not in names


def test_t19_default_publisher_uses_official_repo_signature(tmp_path: Path, monkeypatch) -> None:
    seen: dict[str, object] = {}

    def fake_publisher(repo, *, as_of_session, dry_run, **_kwargs):
        seen["repo"] = repo
        seen["as_of_session"] = as_of_session
        seen["dry_run"] = dry_run
        return {
            "status": "PASS",
            "output_root": str(tmp_path / "pub"),
            "result": {"snapshots": [{"as_of_session": OPEN.isoformat(), "signals": []}]},
        }

    monkeypatch.setattr(
        "app.research.duji_local_daily_entry_v1.publication_adapter.run_publisher_stage",
        fake_publisher,
    )
    _order, hooks = _recorder()
    hooks.publisher = None
    receipt = _run(tmp_path, now=OPEN, dry_run=False, hooks=hooks, execute_production=False)
    assert seen["repo"] == tmp_path
    assert seen["as_of_session"] == OPEN.isoformat()
    assert seen["dry_run"] is False
    assert receipt["final_status"] == STATUS_DRY_RUN


def test_t20_default_ingest_receives_path_artifact_root(tmp_path: Path, monkeypatch) -> None:
    seen: dict[str, object] = {}
    artifact_root = tmp_path / "isolated" / OPEN.isoformat()

    def fake_ingest(**kwargs):
        seen.update(kwargs)
        return {"status": "WEBSITE_INGESTED", "snapshot": {}}

    monkeypatch.setattr(
        "app.research.duji_local_daily_entry_v1.publication_adapter.ingest_candidate",
        fake_ingest,
    )
    _order, hooks = _recorder()
    hooks.publisher = lambda **_k: {
        "status": "PUBLISHER_READY",
        "output_root": str(artifact_root),
        "snapshot": {"as_of_session": OPEN.isoformat()},
    }
    hooks.ingest = None
    receipt = _run(tmp_path, now=OPEN, dry_run=False, hooks=hooks, execute_production=False)
    assert isinstance(seen["artifact_root"], Path)
    assert seen["artifact_root"] == artifact_root
    assert receipt["final_status"] == STATUS_DRY_RUN


def test_t21_double_trend_publishes_preview_when_engine_worktree_missing(
    tmp_path: Path, monkeypatch
) -> None:
    seen: dict[str, object] = {}

    def fake_resolve(_repo):
        raise PipelineStop("A20_A40_ENGINE_UNAVAILABLE", "expected one pinned engine worktree, found 0")

    def fake_publish(*, website_root, source, session_date):
        seen["website_root"] = website_root
        seen["source"] = source
        seen["session_date"] = session_date
        payload = json.loads(Path(source).read_text(encoding="utf-8"))
        seen["preview"] = payload
        return {"status": "PUBLISHED_ATOMICALLY", "published_session": session_date}

    monkeypatch.setattr(
        "app.research.duji_daily_pipeline.double_trend_stage.resolve_engine_root",
        fake_resolve,
    )
    monkeypatch.setattr(
        "app.research.duji_local_daily_entry_v1.publication_adapter.publish_candidate",
        fake_publish,
    )
    _order, hooks = _recorder()
    hooks.a20 = lambda **_k: {
        "status": "VALID_ZERO_AFTER_COMPLETE_SCAN",
        "A20_NEW": [],
        "A40_CONFIRMED": [],
    }
    hooks.double_trend = None
    receipt = _run(tmp_path, now=OPEN, dry_run=False, hooks=hooks, execute_production=False)
    assert seen["session_date"] == OPEN.isoformat()
    assert Path(seen["source"]).name == "daily_publication_preview.json"
    assert seen["preview"]["latest"]["as_of_session"] == OPEN.isoformat()
    assert seen["preview"]["latest"]["a20_new"] == []
    assert seen["preview"]["latest"]["a40_new"] == []
    assert receipt["final_status"] == STATUS_DRY_RUN


def test_t12_protocol_sha_preserved() -> None:
    assert EXPECTED_DOUBLE_PROSPECTIVE_PROTOCOL_SHA256 == (
        "3fcd612ebc151aba33a2775ef5d76a871c3c37a8057c8a673dc9ddb716938b88"
    )
    assert PHASE5_PARENT_PROTOCOL_SHA256 == EXPECTED_DOUBLE_PROSPECTIVE_PROTOCOL_SHA256
    assert EXPECTED_PROTOCOL_SHA256 == EXPECTED_DOUBLE_PROSPECTIVE_PROTOCOL_SHA256
    assert assert_protocol_sha_preserved() == EXPECTED_DOUBLE_PROSPECTIVE_PROTOCOL_SHA256
    after = _hashes(repo_root())
    assert after == BEFORE_HASHES

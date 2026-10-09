"""DUJI Daily Pipeline V1. Does not run S9, live FE, or Production deploy."""
from __future__ import annotations

import inspect
import json
import os
import subprocess
from datetime import date, datetime
from pathlib import Path

import pytest

from app.market_time import CN_TZ
from app.research.duji_daily_pipeline.calendar_resolve import (
    calendar_known_max,
    is_calendar_authoritative,
    resolve_target_session,
)
from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.duji_daily_pipeline.lock import acquire_lock, lock_path
from app.research.duji_daily_pipeline.pipeline_v1 import PIPELINE_VERSION, PipelineHooks, run_pipeline_v1
from app.research.duji_daily_pipeline.publisher_stage import assert_source_is_clean
from app.research.duji_daily_pipeline.semantic_gate import classify_same_date_diff, validate_candidate
from app.research.duji_daily_pipeline.website_stage import (
    VERCEL_ORG_ID,
    VERCEL_PROJECT_ID,
    VERCEL_PROJECT_NAME,
    _same_date_enrichment,
    deploy_preview,
    ingest_candidate,
    write_run_status_unless_semantic_noop,
)
from app.research.duji_publisher.constants import PRACTICAL_SPEC_ID
from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.constants import (
    APPROVED_PRACTICAL_SPEC_HASH,
    APPROVED_S9_ENGINE_HASH,
    APPROVED_S9_SPEC_HASH,
)
from app.research.forward_evidence.performance import SPEC_PERF_DAILY_HASH
from app.research.forward_evidence.constants import SPEC_PERF_DAILY
from app.research.duji_daily_pipeline.perf_stage import EXPECTED_PERF_SPEC_HASH

TARGET = date(2026, 9, 11)
SID_A = "a" * 64
SID_B = "b" * 64
SID_C = "c" * 64


def _calendar(*, end: date = date(2026, 12, 31)) -> TradingCalendar:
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
    }
    rows = []
    day = date(2026, 8, 31)
    cutoff = date(2026, 9, 14)
    while day <= end:
        if day > cutoff:
            opened = day.weekday() < 5
        else:
            opened = day in opens
        rows.append({"cal_date": day.strftime("%Y%m%d"), "is_open": 1 if opened else 0})
        day = date.fromordinal(day.toordinal() + 1)
    return TradingCalendar(rows)


def _write_vercel_identity(
    root: Path,
    *,
    project_id: str = VERCEL_PROJECT_ID,
    org_id: str = VERCEL_ORG_ID,
    project_name: str = VERCEL_PROJECT_NAME,
    raw: str | None = None,
) -> Path:
    dest = root / ".vercel" / "project.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if raw is not None:
        dest.write_text(raw, encoding="utf-8")
        return dest
    dest.write_text(
        json.dumps({"projectId": project_id, "orgId": org_id, "projectName": project_name}),
        encoding="utf-8",
    )
    return dest


def _git_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=path, check=True)
    subprocess.run(["git", "commit", "--allow-empty", "-m", "init"], cwd=path, check=True, capture_output=True)
    return path


def _write_fe(repo: Path, session: date, *, signals: int = 0) -> None:
    day = session.isoformat()
    commit = repo / "data/forward_evidence/sessions" / day / f"FE-{day}" / "COMMIT.json"
    commit.parent.mkdir(parents=True, exist_ok=True)
    commit.write_text(
        json.dumps(
            {
                "session_id": f"FE-{day}",
                "session_date": day,
                "session_committed_event": "c" * 64,
                "committed_at": f"{day}T16:00:00+08:00",
                "event_hashes": [],
            }
        ),
        encoding="utf-8",
    )
    report = repo / "data/forward_evidence/daily_reports" / f"{day}_manual_live.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        json.dumps(
            {
                "run_status": "SESSION_COMMITTED",
                "completeness": "PASS",
                "unknown_missing": 0,
                "conflicts": 0,
                "protected_integrity_before": "37/37",
                "protected_integrity_after": "37/37",
                "signal_count": signals,
                "runner": {"session_status": "ACCEPTED", "integrity": "OK", "signal_count": signals},
            }
        ),
        encoding="utf-8",
    )


def _write_perf(repo: Path, session: date, *, n: int = 0) -> None:
    day = session.isoformat()
    commit = repo / "data/performance_evidence/sessions" / day / f"PERF-{day}" / "COMMIT.json"
    commit.parent.mkdir(parents=True, exist_ok=True)
    commit.write_text(
        json.dumps(
            {
                "schema": "performance_session_commit.v1",
                "perf_session_id": f"PERF-{day}",
                "observation_session": day,
                "session_committed_event": "p" * 64,
                "spec_id": SPEC_PERF_DAILY,
                "spec_hash": SPEC_PERF_DAILY_HASH,
                "performance_event_hashes": ["e"] * n,
                "skipped": [],
            }
        ),
        encoding="utf-8",
    )


def _signal(sid: str, symbol: str, signal_date: str, *, perf: bool = True, name: str = "N") -> dict:
    row = {
        "signal_id": sid,
        "symbol": symbol,
        "signal_date": signal_date,
        "name": name,
        "entry": {"entry_session": signal_date, "adj_open": 1.0},
        "selection": {
            "spec_id": PRACTICAL_SPEC_ID,
            "s9_spec_hash": APPROVED_S9_SPEC_HASH,
            "engine_hash": APPROVED_S9_ENGINE_HASH,
            "practical_spec_hash": APPROVED_PRACTICAL_SPEC_HASH,
        },
    }
    if perf:
        row["evidence_status"] = "PERFORMANCE_OBSERVED"
        row["performance"] = {
            "observation_path": {
                "current": {"status": "observed", "session": "2026-09-11"},
                "d2": {"status": "observed"},
                "d3": {"status": "observed"},
                "d5": {"status": "pending" if signal_date >= "2026-09-07" else "observed"},
            }
        }
    return row


def _snapshot(as_of: str, signals: list[dict]) -> dict:
    today = [row["signal_id"] for row in signals if row["signal_date"] == as_of]
    body = {
        "schema": "duji_public_snapshot.v1",
        "as_of_session": as_of,
        "published_at": "2026-09-11T16:00:00+08:00",
        "gate": "PASS",
        "today_signal_ids": today,
        "signals": signals,
    }
    body["snapshot_id"] = "s" * 64
    return body


def _copy_ingest(**kwargs):
    artifact = Path(kwargs["artifact_root"])
    website = Path(kwargs["website_root"])
    session = kwargs["session_date"]
    dest = website / "data/duji_public/v1"
    dest.mkdir(parents=True, exist_ok=True)
    snap = (artifact / "snapshots" / f"{session}.json").read_text(encoding="utf-8")
    (dest / "snapshots").mkdir(exist_ok=True)
    (dest / "snapshots" / f"{session}.json").write_text(snap, encoding="utf-8")
    latest = (artifact / "latest.json").read_text(encoding="utf-8")
    (dest / "latest.json").write_text(latest, encoding="utf-8")
    (dest / "run_status.json").write_text(
        json.dumps({"as_of_session": session, "evidence_status": "ACCEPTED", "session_status": "COMPLETE_NO_SIGNAL"}),
        encoding="utf-8",
    )
    return {"ok": True, "immutability": "missing"}


def _publisher(snapshot: dict):
    def runner(repo: Path, **kwargs):
        output = Path(kwargs["output_root"])
        dest = output / "snapshots" / f"{snapshot['as_of_session']}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(snapshot), encoding="utf-8")
        (output / "latest.json").write_text(
            json.dumps(
                {
                    "schema": "duji_public_latest.v1",
                    "as_of_session": snapshot["as_of_session"],
                    "snapshot_id": snapshot["snapshot_id"],
                    "snapshot": f"snapshots/{snapshot['as_of_session']}.json",
                }
            ),
            encoding="utf-8",
        )
        return {
            "status": "PUBLISHER_READY",
            "output_root": str(output),
            "loaded_from": str(output / "clean_publisher_v1.py"),
            "clean_root": "/tmp/clean_publisher_src",
            "result": {"ok": True, "snapshots": [snapshot]},
            "artifact_hash": "art",
        }

    return runner


def _ready(repo: Path, *days: date) -> None:
    for day in days:
        _write_fe(repo, day)
        _write_perf(repo, day)


@pytest.fixture
def env(tmp_path, monkeypatch):
    repo = _git_repo(tmp_path / "research")
    site = tmp_path / "website"
    site.mkdir()
    (site / "data/duji_public/v1/snapshots").mkdir(parents=True)
    snap = _snapshot("2026-09-11", [_signal(SID_A, "605305.SH", "2026-09-01", name="中际联合")])
    (site / "data/duji_public/v1/snapshots/2026-09-11.json").write_text(json.dumps(snap), encoding="utf-8")
    (site / "data/duji_public/v1/latest.json").write_text(
        json.dumps({"as_of_session": "2026-09-11", "snapshot": "snapshots/2026-09-11.json", "snapshot_id": "s" * 64, "schema": "duji_public_latest.v1"}),
        encoding="utf-8",
    )
    (site / "data/duji_public/v1/run_status.json").write_text(
        json.dumps({"as_of_session": "2026-09-11", "evidence_status": "ACCEPTED", "session_status": "COMPLETE_NO_SIGNAL"}),
        encoding="utf-8",
    )
    _write_vercel_identity(site)
    monkeypatch.setattr(
        "app.research.duji_daily_pipeline.calendar_resolve.load_official_trade_calendar",
        lambda repo=None: _calendar(),
    )
    monkeypatch.setattr(
        "app.research.duji_daily_pipeline.calendar_resolve.completed_bound",
        lambda now=None: TARGET,
    )
    monkeypatch.setattr(
        "app.research.duji_daily_pipeline.calendar_resolve.default_calendar_extend",
        lambda: (_ for _ in ()).throw(AssertionError("tests must not call real calendar_extend")),
    )
    identity = lambda root: {"website_git_head": "web" * 8, "lineage": "47680e4"}
    monkeypatch.setattr("app.research.duji_daily_pipeline.pipeline_v1.assert_website_identity", identity)
    monkeypatch.setattr("app.research.duji_daily_pipeline.website_stage.assert_website_identity", identity)
    monkeypatch.setattr("app.research.duji_daily_pipeline.pipeline_v1.assert_no_unrelated_dirty", lambda root, session_date: [])
    monkeypatch.setattr("app.research.duji_daily_pipeline.pipeline_v1.resolve_website_root", lambda explicit=None: site)
    return repo, site, snap


def _hooks(snapshot: dict, **extra) -> PipelineHooks:
    calls = extra.setdefault("calls", {})
    calls.setdefault("fe", 0)
    calls.setdefault("perf", 0)
    calls.setdefault("preview", 0)
    calls.setdefault("prod", 0)

    def fe(repo, session):
        calls["fe"] += 1
        _write_fe(repo, session)
        return 0

    def perf(*args, **kwargs):
        calls["perf"] += 1
        session = args[1]
        repo = extra.get("repo")
        if repo is not None:
            _write_perf(repo, session)
        from app.research.forward_evidence.performance_session import PerfSessionResult

        return PerfSessionResult(observation_session=session.isoformat(), session_id=f"PERF-{session.isoformat()}", status="COMMITTED")

    def preview(_site):
        calls["preview"] += 1
        return {"url": "https://preview.example", "id": "dpl_test", "production": False}

    return PipelineHooks(
        fe_runner=extra.get("fe_runner", fe),
        perf_runner=extra.get("perf_runner", perf),
        publisher_runner=extra.get("publisher_runner", _publisher(snapshot)),
        ingest=extra.get("ingest", _copy_ingest),
        tests=extra.get("tests", lambda _site: {"ok": True}),
        preview_deploy=extra.get("preview_deploy", preview),
        preview_smoke=extra.get("preview_smoke", lambda *a, **k: {"latest.json": "PASS"}),
        website_commit=extra.get("website_commit", lambda *a, **k: None),
        anti_rollback=extra.get("anti_rollback", lambda _site: {"ok": True, "code": "PASS"}),
        token_available=extra.get("token_available", True),
        double_trend_runner=extra.get(
            "double_trend_runner",
            lambda **kwargs: {
                "execution_status": "VALID_ZERO_EVENTS",
                "resolved_session": kwargs["session_date"],
                "data_complete": True,
                "a20_event_count": 0,
                "a40_event_count": 0,
                "publication_status": "DRY_RUN_NOT_PUBLISHED"
                if kwargs["dry_run"]
                else "PUBLISHED_ATOMICALLY",
                "artifact_hash": "d" * 64,
            },
        ),
    )


def test_non_trading_day(env) -> None:
    repo, _site, _snap = env
    with pytest.raises(PipelineStop) as err:
        run_pipeline_v1(repo=repo, session="2026-09-06", dry_run=True, hooks=PipelineHooks(publisher_runner=_publisher(_snapshot("2026-09-11", []))))
    assert err.value.reason == "NON_TRADING_DATE"


def test_already_current_day(env) -> None:
    repo, site, snap = env
    _ready(repo, TARGET)
    hooks = _hooks(snap, repo=repo)
    receipt = run_pipeline_v1(repo=repo, website_root=site, dry_run=True, hooks=hooks)
    assert receipt["final_status"] == "ALREADY_CURRENT"
    assert receipt["production_status"] == "NOT_RUN"
    assert hooks.preview_deploy is not None
    assert receipt["preview"]["status"] == "NOT_RUN"


def test_one_missing_fe_session(env) -> None:
    repo, site, snap = env
    _write_fe(repo, date(2026, 9, 10))
    _write_perf(repo, date(2026, 9, 10))
    _write_perf(repo, TARGET)
    calls = {}
    hooks = _hooks(snap, repo=repo, calls=calls)
    receipt = run_pipeline_v1(repo=repo, website_root=site, hooks=hooks)
    assert calls["fe"] == 1
    assert receipt["fe"]["status"] == "FE_READY"
    assert receipt["production_status"] == "NOT_RUN"


def test_multiple_session_catchup(env) -> None:
    repo, site, snap = env
    (site / "data/duji_public/v1/latest.json").write_text(
        json.dumps({"as_of_session": "2026-09-08", "snapshot": "snapshots/2026-09-08.json", "schema": "duji_public_latest.v1"}),
        encoding="utf-8",
    )
    _ready(repo, date(2026, 9, 8))
    seen: list[str] = []

    def fe(repo_path, session):
        seen.append(session.isoformat())
        _write_fe(repo_path, session)
        return 0

    hooks = _hooks(snap, repo=repo, fe_runner=fe)
    run_pipeline_v1(repo=repo, website_root=site, hooks=hooks)
    assert seen == ["2026-09-09", "2026-09-10", "2026-09-11"]


def test_fe_failure_stops_perf(env) -> None:
    repo, site, snap = env
    calls = {"perf": 0}

    def fe(_repo, _session):
        raise RuntimeError("fe boom")

    def perf(*_a, **_k):
        calls["perf"] += 1
        raise AssertionError("PERF must not run")

    hooks = _hooks(snap, repo=repo, fe_runner=fe, perf_runner=perf)
    with pytest.raises(PipelineStop) as err:
        run_pipeline_v1(repo=repo, website_root=site, hooks=hooks)
    assert err.value.reason == "FE_EXECUTION_FAILED"
    assert calls["perf"] == 0


def test_a20_a40_failure_does_not_block_s9(env) -> None:
    repo, site, snap = env
    _ready(repo, TARGET)
    calls = {"perf": 0, "publisher": 0}

    def double_trend(**_kwargs):
        raise PipelineStop("A20_A40_ENGINE_FAILED", "simulated")

    def perf(*_args, **_kwargs):
        calls["perf"] += 1
        from app.research.forward_evidence.performance_session import PerfSessionResult

        return PerfSessionResult(
            observation_session=TARGET.isoformat(),
            session_id=f"PERF-{TARGET.isoformat()}",
            status="COMMITTED",
        )

    def publisher(*args, **kwargs):
        calls["publisher"] += 1
        return _publisher(snap)(*args, **kwargs)

    hooks = _hooks(
        snap,
        repo=repo,
        double_trend_runner=double_trend,
        perf_runner=perf,
        publisher_runner=publisher,
    )
    receipt = run_pipeline_v1(
        repo=repo,
        website_root=site,
        dry_run=True,
        hooks=hooks,
    )
    assert calls == {"perf": 0, "publisher": 1}
    assert receipt["double_trend"]["execution_status"] == "FAIL"
    assert receipt["double_trend"]["error_code"] == "A20_A40_ENGINE_FAILED"
    assert receipt["publisher"]["status"] == "PUBLISHER_READY"


def test_perf_failure_stops_publisher(env) -> None:
    repo, site, snap = env
    _write_fe(repo, TARGET)
    published = {"n": 0}

    def perf(*_a, **_k):
        from app.research.forward_evidence.performance_session import PerfSessionResult

        return PerfSessionResult(observation_session="2026-09-11", session_id="PERF-2026-09-11", status="SESSION_FAIL", reason="X")

    def publisher(*_a, **_k):
        published["n"] += 1
        raise AssertionError("publisher must not run")

    hooks = _hooks(snap, repo=repo, perf_runner=perf, publisher_runner=publisher)
    with pytest.raises(PipelineStop) as err:
        run_pipeline_v1(repo=repo, website_root=site, hooks=hooks)
    assert err.value.reason == "PERF_EXECUTION_FAILED"
    assert published["n"] == 0


def test_dirty_experimental_publisher_not_loaded(tmp_path) -> None:
    dirty = tmp_path / "dirty"
    (dirty / "backend/app/research/duji_publisher").mkdir(parents=True)
    (dirty / "backend/app/research/duji_publisher/publisher_v1.py").write_text("from app.research.duji_publisher.market_facts import load_market_facts\n", encoding="utf-8")
    (dirty / "backend/app/research/duji_publisher/market_facts.py").write_text("x=1\n", encoding="utf-8")
    with pytest.raises(PipelineStop) as err:
        assert_source_is_clean(dirty)
    assert err.value.reason == "DIRTY_PUBLISHER"
    src = inspect.getsource(run_pipeline_v1)
    assert "market_facts" not in src


def test_publisher_gate_failure(env) -> None:
    repo, site, snap = env
    _ready(repo, TARGET)
    bad = dict(snap)
    bad["gate"] = "FAIL"

    def publisher(*_a, **_k):
        raise PipelineStop("PUBLISHER_GATE_FAIL", "gate=FAIL")

    hooks = _hooks(snap, repo=repo, publisher_runner=publisher)
    with pytest.raises(PipelineStop) as err:
        run_pipeline_v1(repo=repo, website_root=site, hooks=hooks)
    assert err.value.reason == "PUBLISHER_GATE_FAIL"


def test_zero_signal_valid_day() -> None:
    snap = _snapshot("2026-09-11", [_signal(SID_A, "605305.SH", "2026-09-01")])
    snap["today_signal_ids"] = []
    metrics = validate_candidate(snap, as_of_session="2026-09-11", fe_completeness_pass=True)
    assert metrics["today_signal_count"] == 0
    assert metrics["history_count"] == 1
    with pytest.raises(PipelineStop):
        validate_candidate(snap, as_of_session="2026-09-11", fe_completeness_pass=False)


def test_same_symbol_multiple_independent_signals() -> None:
    snap = _snapshot(
        "2026-09-11",
        [
            _signal(SID_A, "688093.SH", "2026-08-27", name="世华科技"),
            _signal(SID_B, "688093.SH", "2026-08-28", name="世华科技"),
        ],
    )
    metrics = validate_candidate(snap, as_of_session="2026-09-11")
    assert metrics["signal_count"] == 2
    assert classify_same_date_diff(snap, snap) == "PERF_ENRICHMENT_ONLY"


def test_same_date_perf_enrichment_valid() -> None:
    old = _snapshot("2026-09-11", [_signal(SID_A, "605305.SH", "2026-09-01", perf=False)])
    new = _snapshot("2026-09-11", [_signal(SID_A, "605305.SH", "2026-09-01", perf=True)])
    assert classify_same_date_diff(old, new) == "PERF_ENRICHMENT_ONLY"


def test_same_date_semantic_conflict_rejected() -> None:
    old = _snapshot("2026-09-11", [_signal(SID_A, "605305.SH", "2026-09-01")])
    new = _snapshot("2026-09-11", [_signal(SID_B, "000001.SZ", "2026-09-01")])
    with pytest.raises(PipelineStop) as err:
        classify_same_date_diff(old, new)
    assert err.value.reason == "SAME_DATE_SNAPSHOT_SEMANTIC_CONFLICT"


def test_older_candidate_blocked(tmp_path) -> None:
    site = tmp_path / "site"
    (site / "data/duji_public/v1/snapshots").mkdir(parents=True)
    (site / "data/duji_public/v1/latest.json").write_text(json.dumps({"as_of_session": "2026-09-11"}), encoding="utf-8")
    art = tmp_path / "art"
    (art / "snapshots").mkdir(parents=True)
    snap = _snapshot("2026-09-08", [_signal(SID_A, "605305.SH", "2026-09-01")])
    (art / "snapshots/2026-09-08.json").write_text(json.dumps(snap), encoding="utf-8")
    with pytest.raises(PipelineStop) as err:
        ingest_candidate(
            artifact_root=art,
            website_root=site,
            session_date="2026-09-08",
            research_root=tmp_path,
            calendar=_calendar(),
            latest_perf_session="2026-09-08",
            dry_run=True,
        )
    assert err.value.reason == "OLDER_CANDIDATE_BLOCKED"


def test_preview_failure_stops_pipeline(env) -> None:
    repo, site, snap = env
    _ready(repo, TARGET)
    (site / "data/duji_public/v1/latest.json").write_text(
        json.dumps({"as_of_session": "2026-09-08", "snapshot": "snapshots/2026-09-08.json", "schema": "duji_public_latest.v1"}),
        encoding="utf-8",
    )

    def boom(_site):
        raise RuntimeError("vercel down")

    hooks = _hooks(snap, repo=repo, preview_deploy=boom)
    with pytest.raises(PipelineStop) as err:
        run_pipeline_v1(repo=repo, website_root=site, hooks=hooks)
    assert err.value.reason == "PREVIEW_FAILED"
    assert err.value.stop_code == "STOP_PREVIEW_FAILED"


def test_concurrent_invocation_blocked(env) -> None:
    repo, _site, _snap = env
    acquire_lock(repo, run_id="one")
    assert lock_path(repo).is_file()
    with pytest.raises(PipelineStop) as err:
        acquire_lock(repo, run_id="two")
    assert err.value.reason in {"PIPELINE_LOCKED", "STALE_LOCK"}


def test_token_unavailable_when_fe_network_needed(env) -> None:
    repo, site, snap = env
    hooks = _hooks(snap, repo=repo, token_available=False)
    with pytest.raises(PipelineStop) as err:
        run_pipeline_v1(repo=repo, website_root=site, hooks=hooks)
    assert err.value.reason == "TOKEN_UNAVAILABLE"


def test_token_irrelevant_when_no_network_stage_needed(env) -> None:
    repo, site, snap = env
    _ready(repo, TARGET)
    hooks = _hooks(snap, repo=repo, token_available=False)
    receipt = run_pipeline_v1(repo=repo, website_root=site, dry_run=True, hooks=hooks)
    assert receipt["final_status"] == "ALREADY_CURRENT"
    assert receipt["fe"]["status"] == "FE_READY"


def test_no_production_deployment_from_v1_normal_command(env) -> None:
    repo, site, snap = env
    _ready(repo, TARGET)
    (site / "data/duji_public/v1/latest.json").write_text(
        json.dumps({"as_of_session": "2026-09-08", "schema": "duji_public_latest.v1"}),
        encoding="utf-8",
    )
    called = {"prod": 0}

    def prod(_site):
        called["prod"] += 1

    hooks = _hooks(snap, repo=repo)
    with pytest.raises(PipelineStop) as err:
        run_pipeline_v1(repo=repo, website_root=site, hooks=PipelineHooks(production_deploy=prod, publisher_runner=_publisher(snap)))
    assert err.value.reason == "PRODUCTION_DEPLOY_FORBIDDEN"
    receipt = run_pipeline_v1(repo=repo, website_root=site, hooks=hooks)
    assert receipt["production_status"] == "NOT_RUN"
    assert receipt["final_status"] == "AWAITING_PRODUCTION_APPROVAL"
    assert called["prod"] == 0
    src = Path(inspect.getfile(run_pipeline_v1)).read_text(encoding="utf-8")
    assert "duji_production_deploy.sh" not in src
    assert "--prod" not in src
    assert SPEC_PERF_DAILY_HASH == EXPECTED_PERF_SPEC_HASH
    assert PIPELINE_VERSION == "DUJI-DAILY-PIPELINE-V1"


NATURAL_NOW = datetime(2026, 9, 14, 16, 0, tzinfo=CN_TZ)


def _patch_calendar(monkeypatch, loader):
    monkeypatch.setattr(
        "app.research.duji_daily_pipeline.calendar_resolve.load_official_trade_calendar",
        loader,
    )


def test_natural_stale_calendar_extends_then_resolves(tmp_path, monkeypatch) -> None:
    stale = _calendar(end=date(2026, 9, 11))
    fresh = _calendar(end=date(2026, 12, 31))
    state = {"cal": stale, "extends": 0}
    _patch_calendar(monkeypatch, lambda repo=None: state["cal"])

    def extend():
        state["extends"] += 1
        state["cal"] = fresh
        return {"RUN_STATUS": "CALENDAR_RESOLVED"}

    resolved = resolve_target_session(tmp_path, now=NATURAL_NOW, extender=extend)
    assert state["extends"] == 1
    assert resolved["target_session"] == "2026-09-14"
    assert resolved["natural_date"] == "2026-09-14"
    assert date.fromisoformat(resolved["calendar_known_max"]) >= date(2026, 9, 14)
    assert is_calendar_authoritative(resolved["calendar"], natural=date(2026, 9, 14), bound=date(2026, 9, 14))


def test_natural_stale_calendar_extender_failure(tmp_path, monkeypatch) -> None:
    _patch_calendar(monkeypatch, lambda repo=None: _calendar(end=date(2026, 9, 11)))
    called = {"n": 0}

    def extend():
        called["n"] += 1
        raise RuntimeError("tushare unavailable")

    with pytest.raises(PipelineStop) as err:
        resolve_target_session(tmp_path, now=NATURAL_NOW, extender=extend)
    assert err.value.reason == "CALENDAR_NOT_AUTHORITATIVE"
    assert err.value.stop_code == "STOP_CALENDAR_NOT_AUTHORITATIVE"
    assert called["n"] == 1


def test_natural_stale_calendar_still_insufficient_after_extend(tmp_path, monkeypatch) -> None:
    _patch_calendar(monkeypatch, lambda repo=None: _calendar(end=date(2026, 9, 11)))
    called = {"n": 0}

    def extend():
        called["n"] += 1
        return {"RUN_STATUS": "CALENDAR_RESOLVED", "NEW_CALENDAR_END": "2026-09-11"}

    with pytest.raises(PipelineStop) as err:
        resolve_target_session(tmp_path, now=NATURAL_NOW, extender=extend)
    assert err.value.stop_code == "STOP_CALENDAR_NOT_AUTHORITATIVE"
    assert called["n"] == 1


def test_authoritative_calendar_does_not_call_extender(tmp_path, monkeypatch) -> None:
    _patch_calendar(monkeypatch, lambda repo=None: _calendar(end=date(2026, 12, 31)))
    called = {"n": 0}

    def extend():
        called["n"] += 1
        raise AssertionError("extender must not run")

    resolved = resolve_target_session(tmp_path, now=NATURAL_NOW, extender=extend)
    assert called["n"] == 0
    assert resolved["target_session"] == "2026-09-14"


def test_explicit_session_skips_calendar_extend(tmp_path, monkeypatch) -> None:
    _patch_calendar(monkeypatch, lambda repo=None: _calendar(end=date(2026, 9, 11)))
    called = {"n": 0}

    def extend():
        called["n"] += 1
        raise AssertionError("explicit session must not extend")

    resolved = resolve_target_session(
        tmp_path,
        explicit="2026-09-11",
        now=NATURAL_NOW,
        extender=extend,
    )
    assert called["n"] == 0
    assert resolved["target_session"] == "2026-09-11"


def test_natural_stale_calendar_never_returns_unauthoritative_ahead_state(tmp_path, monkeypatch) -> None:
    stale = _calendar(end=date(2026, 9, 11))
    _patch_calendar(monkeypatch, lambda repo=None: stale)

    def extend():
        return {"RUN_STATUS": "CALENDAR_RESOLVED"}

    with pytest.raises(PipelineStop) as err:
        resolve_target_session(tmp_path, now=NATURAL_NOW, extender=extend)
    assert err.value.stop_code == "STOP_CALENDAR_NOT_AUTHORITATIVE"
    assert calendar_known_max(stale) == date(2026, 9, 11)
    assert stale.trading_days[-1] == date(2026, 9, 11)
    assert not is_calendar_authoritative(stale, natural=date(2026, 9, 14), bound=date(2026, 9, 14))


def test_correct_vercel_identity_allows_preview(tmp_path) -> None:
    site = tmp_path / "site"
    _write_vercel_identity(site)
    called = {"n": 0}

    def deploy(root):
        called["n"] += 1
        return {"url": "https://preview.example", "id": "dpl_ok", "production": False}

    result = deploy_preview(site, deployer=deploy)
    assert called["n"] == 1
    assert result["status"] == "PREVIEW_DEPLOYED"
    assert result["url"] == "https://preview.example"


def _identity_stop(site: Path, deployer) -> PipelineStop:
    with pytest.raises(PipelineStop) as err:
        deploy_preview(site, deployer=deployer)
    return err.value


def test_missing_vercel_project_json_stops_before_deploy(tmp_path) -> None:
    site = tmp_path / "site"
    site.mkdir()
    called = {"n": 0}

    def deploy(_root):
        called["n"] += 1
        raise AssertionError("npx vercel must not run")

    err = _identity_stop(site, deploy)
    assert err.reason == "VERCEL_PROJECT_IDENTITY_INVALID"
    assert err.stop_code == "STOP_VERCEL_PROJECT_IDENTITY_INVALID"
    assert called["n"] == 0


def test_malformed_vercel_project_json_stops_before_deploy(tmp_path) -> None:
    site = tmp_path / "site"
    _write_vercel_identity(site, raw="{not-json")
    called = {"n": 0}

    def deploy(_root):
        called["n"] += 1
        raise AssertionError("npx vercel must not run")

    err = _identity_stop(site, deploy)
    assert err.stop_code == "STOP_VERCEL_PROJECT_IDENTITY_INVALID"
    assert called["n"] == 0


def test_wrong_vercel_project_id_stops_before_deploy(tmp_path) -> None:
    site = tmp_path / "site"
    _write_vercel_identity(site, project_id="prj_wrong")
    called = {"n": 0}

    def deploy(_root):
        called["n"] += 1
        raise AssertionError("npx vercel must not run")

    err = _identity_stop(site, deploy)
    assert err.stop_code == "STOP_VERCEL_PROJECT_IDENTITY_INVALID"
    assert called["n"] == 0


def test_wrong_vercel_org_id_stops_before_deploy(tmp_path) -> None:
    site = tmp_path / "site"
    _write_vercel_identity(site, org_id="team_wrong")
    called = {"n": 0}

    def deploy(_root):
        called["n"] += 1
        raise AssertionError("npx vercel must not run")

    err = _identity_stop(site, deploy)
    assert err.stop_code == "STOP_VERCEL_PROJECT_IDENTITY_INVALID"
    assert called["n"] == 0


def test_wrong_vercel_project_name_stops_before_deploy(tmp_path) -> None:
    site = tmp_path / "site"
    _write_vercel_identity(site, project_name="duji-production-current")
    called = {"n": 0}

    def deploy(_root):
        called["n"] += 1
        raise AssertionError("npx vercel must not run")

    err = _identity_stop(site, deploy)
    assert err.stop_code == "STOP_VERCEL_PROJECT_IDENTITY_INVALID"
    assert called["n"] == 0


def test_website_stage_never_auto_links_vercel() -> None:
    src = Path(inspect.getfile(deploy_preview)).read_text(encoding="utf-8")
    assert "npx vercel link" not in src
    assert "vercel link --" not in src
    assert "assert_vercel_project_identity" in src
    assert src.index("assert_vercel_project_identity") < src.index("vercel_deploy")


def test_same_date_enrichment_pins_run_status_to_published_session() -> None:
    src = Path(inspect.getfile(_same_date_enrichment)).read_text(encoding="utf-8")
    assert "session_finalize_now(session_date)" in src
    assert "export_run_status(" in src


def test_already_current_generated_at_only_does_not_mutate_or_commit(env) -> None:
    repo, site, snap = env
    _ready(repo, TARGET)
    run_path = site / "data/duji_public/v1/run_status.json"
    existing = {
        "schema": "duji_public_run_status.v1",
        "generated_at": "2026-09-14T17:07:39+08:00",
        "as_of_session": "2026-09-11",
        "latest_accepted_session": "2026-09-11",
        "session_status": "COMPLETE_NO_SIGNAL",
        "evidence_status": "ACCEPTED",
        "calendar_date": "2026-09-14",
        "today_signal_ids": [],
        "signal_count": 0,
    }
    run_path.write_text(json.dumps(existing, sort_keys=True), encoding="utf-8")
    _git_repo(site)
    subprocess.run(["git", "-C", str(site), "add", "-A"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(site), "commit", "-m", "seed ledger"], check=True, capture_output=True)
    seed = subprocess.check_output(["git", "-C", str(site), "rev-parse", "HEAD"], text=True).strip()
    before = run_path.read_bytes()

    def ingest(**kwargs):
        candidate = dict(existing)
        candidate["generated_at"] = "2026-09-14T18:14:34+08:00"
        assert write_run_status_unless_semantic_noop(run_path, candidate) is False
        return {"ok": True, "immutability": "identical"}

    hooks = _hooks(snap, repo=repo, ingest=ingest)
    hooks.website_commit = None
    receipt = run_pipeline_v1(repo=repo, website_root=site, hooks=hooks)
    assert receipt["final_status"] == "ALREADY_CURRENT"
    assert receipt["production_status"] == "NOT_RUN"
    assert receipt["preview"]["status"] == "NOT_RUN"
    assert receipt["website"].get("commit_sha") is None
    assert run_path.read_bytes() == before
    assert json.loads(run_path.read_text(encoding="utf-8"))["generated_at"] == "2026-09-14T17:07:39+08:00"
    head = subprocess.check_output(["git", "-C", str(site), "rev-parse", "HEAD"], text=True).strip()
    assert head == seed
    porcelain = subprocess.check_output(["git", "-C", str(site), "status", "--porcelain"], text=True)
    assert porcelain.strip() == ""


def test_run_status_real_field_change_is_not_noop(tmp_path) -> None:
    path = tmp_path / "run_status.json"
    existing = {
        "schema": "duji_public_run_status.v1",
        "generated_at": "2026-09-14T17:07:39+08:00",
        "as_of_session": "2026-09-14",
        "session_status": "COMPLETE_NO_SIGNAL",
        "signal_count": 0,
    }
    path.write_text(json.dumps(existing), encoding="utf-8")
    candidate = dict(existing)
    candidate["generated_at"] = "2026-09-14T18:14:34+08:00"
    candidate["session_status"] = "COMPLETE_WITH_SIGNALS"
    candidate["signal_count"] = 1
    assert write_run_status_unless_semantic_noop(path, candidate) is True
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["generated_at"] == "2026-09-14T18:14:34+08:00"
    assert written["session_status"] == "COMPLETE_WITH_SIGNALS"
    assert written["signal_count"] == 1


def test_snapshot_or_latest_real_change_still_commits(env) -> None:
    repo, site, snap = env
    _ready(repo, TARGET)
    (site / "data/duji_public/v1/latest.json").write_text(
        json.dumps({"as_of_session": "2026-09-08", "snapshot": "snapshots/2026-09-08.json", "schema": "duji_public_latest.v1"}),
        encoding="utf-8",
    )
    commits: list[str] = []

    def committer(_root, session_date, dry_run):
        commits.append(session_date)
        return "data-commit"

    hooks = _hooks(snap, repo=repo, website_commit=committer)
    receipt = run_pipeline_v1(repo=repo, website_root=site, hooks=hooks)
    assert commits == ["2026-09-11"]
    assert receipt["website"]["commit_sha"] == "data-commit"
    assert receipt["final_status"] == "AWAITING_PRODUCTION_APPROVAL"
    assert receipt["production_status"] == "NOT_RUN"

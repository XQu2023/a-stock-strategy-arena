"""Runtime dependency preflight. No live daily. No deploy. No FE mutation."""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime
from pathlib import Path

from app.market_time import CN_TZ
from app.research.duji_local_daily_entry_v1.orchestrator import DailyHooks, run_local_daily
from app.research.duji_runtime_dependency_v1 import (
    DEFAULT_RESEARCH_SOURCE,
    DEPENDENCIES,
    ELIGIBLE_EVENTS_REL,
    EXPECTED_ELIGIBLE_EVENTS_SHA256,
    EXPECTED_SETUP_MANIFEST_SHA256,
    KIND_PRODUCTION_RESEARCH_REFERENCE,
    KIND_UNTRACKED_FROZEN_PROTECTED,
    OOS_TESTS_REL,
    SETUP_MANIFEST_REL,
    STATUS_BLOCKED,
    STATUS_BLOCKED_STRENGTH_REFERENCE,
    STATUS_PASS,
    STRENGTH_REFERENCE_ID,
    fingerprint_paths,
    inventory,
    production_desktop_path_dependencies,
    run_runtime_dependency_preflight,
    run_strength_reference_preflight,
    sha256_file,
    walk_orchestration_boundaries,
)
from app.research.duji_runtime_roots_v1 import apply_runtime_roots
from app.research.forward_evidence.calendar_index import TradingCalendar

SRC = DEFAULT_RESEARCH_SOURCE
LIVE_REPO = Path("/Users/user/duji-runtime")
LIVE_WEB = Path("/Users/user/duji-website")
LIVE_CENSUS = Path("/Users/user/duji-census")
SECRET = "duji-dep-preflight-secret-NOT-FOR-GIT"


def _calendar() -> TradingCalendar:
    return TradingCalendar([{"cal_date": "20260930", "is_open": 1}])


def _copy_if(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        dest.mkdir(parents=True, exist_ok=True)
        return
    if src.is_file():
        shutil.copy2(src, dest)
        return
    dest.write_bytes(b"")


def _seed(tmp: Path, *, omit: set[str] | None = None) -> dict[str, Path]:
    omit = omit or set()
    roots = {
        "research": tmp / "research",
        "website": tmp / "website",
        "census": tmp / "census",
    }
    for path in roots.values():
        path.mkdir(parents=True, exist_ok=True)
    (roots["research"] / ".git").mkdir(parents=True, exist_ok=True)
    (roots["research"] / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (roots["website"] / ".git").mkdir(parents=True, exist_ok=True)
    (roots["website"] / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    source_roots = {
        "research": SRC,
        "website": Path("/Users/user/Desktop/duji-release-20260923-final-ui-freeze-v1"),
        "census": Path("/Users/user/Desktop/a-share-double-census-v1"),
    }
    for spec in DEPENDENCIES:
        if spec["id"] in omit:
            continue
        src = source_roots[spec["tree"]] / spec["rel"]
        dest = roots[spec["tree"]] / spec["rel"]
        _copy_if(src, dest)
    return roots


def test_missing_setup_manifest_blocks_before_market(tmp_path: Path) -> None:
    roots = _seed(tmp_path, omit={"setup_manifest"})
    called = {"n": 0}

    def market(**_k):
        called["n"] += 1
        raise AssertionError("market must not run")

    receipt = run_local_daily(
        repo=roots["research"],
        website_root=roots["website"],
        dry_run=False,
        now=datetime(2026, 9, 30, 16, 40, tzinfo=CN_TZ),
        hooks=DailyHooks(
            calendar_loader=lambda _repo: _calendar(),
            market_probe=market,
            market_vendor=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("vendor")),
        ),
        log_dir=tmp_path / "logs",
        execute_production=False,
    )
    assert receipt["final_status"] == STATUS_BLOCKED
    assert receipt["failed_gate"] == "RUNTIME_DEPENDENCY_PREFLIGHT"
    assert called["n"] == 0
    dep = run_runtime_dependency_preflight(
        repo=roots["research"],
        website=roots["website"],
        census=roots["census"],
    )
    assert "setup_manifest" in dep["missing"]


def test_missing_immutable_artifact_blocked(tmp_path: Path) -> None:
    roots = _seed(tmp_path, omit={"prospective_protocol"})
    dep = run_runtime_dependency_preflight(
        repo=roots["research"],
        website=roots["website"],
        census=roots["census"],
    )
    assert dep["final_status"] == STATUS_BLOCKED
    assert "prospective_protocol" in dep["missing"]


def test_manifest_referenced_file_missing_blocked(tmp_path: Path) -> None:
    roots = _seed(tmp_path, omit={"exit_spec_signal"})
    dep = run_runtime_dependency_preflight(
        repo=roots["research"],
        website=roots["website"],
        census=roots["census"],
    )
    assert dep["final_status"] == STATUS_BLOCKED
    assert "S9-FORWARD-EXIT-V1-SIGNAL" in dep["dangling_references"]


def test_missing_untracked_protected_artifact_blocks_before_daily(tmp_path: Path) -> None:
    roots = _seed(tmp_path, omit={"oos_tests"})
    called = {"n": 0}

    def market(**_k):
        called["n"] += 1
        raise AssertionError("market must not run")

    receipt = run_local_daily(
        repo=roots["research"],
        website_root=roots["website"],
        dry_run=False,
        now=datetime(2026, 9, 30, 16, 40, tzinfo=CN_TZ),
        hooks=DailyHooks(
            calendar_loader=lambda _repo: _calendar(),
            market_probe=market,
            market_vendor=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("vendor")),
        ),
        log_dir=tmp_path / "logs",
        execute_production=False,
    )
    assert receipt["final_status"] == STATUS_BLOCKED
    assert receipt["failed_gate"] == "RUNTIME_DEPENDENCY_PREFLIGHT"
    assert called["n"] == 0
    dep = run_runtime_dependency_preflight(
        repo=roots["research"],
        website=roots["website"],
        census=roots["census"],
    )
    assert "oos_tests" in dep["missing"] or "oos_tests" in (dep.get("protected_missing") or [])
    snap = inventory(repo=roots["research"], website=roots["website"], census=roots["census"])
    row = next(item for item in snap["dependencies"] if item["id"] == "oos_tests")
    assert row["production_class"] == KIND_UNTRACKED_FROZEN_PROTECTED
    assert row["type"] == KIND_UNTRACKED_FROZEN_PROTECTED
    assert not (roots["research"] / OOS_TESTS_REL).exists()


def test_missing_strength_reference_blocks_before_market(tmp_path: Path) -> None:
    roots = _seed(tmp_path, omit={STRENGTH_REFERENCE_ID})
    called = {"n": 0}

    def market(**_k):
        called["n"] += 1
        raise AssertionError("market must not run")

    receipt = run_local_daily(
        repo=roots["research"],
        website_root=roots["website"],
        dry_run=False,
        now=datetime(2026, 9, 30, 16, 40, tzinfo=CN_TZ),
        hooks=DailyHooks(
            runtime_dependency_preflight=lambda **_k: {"final_status": "PASS"},
            calendar_loader=lambda _repo: _calendar(),
            market_probe=market,
            market_vendor=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("vendor")),
            keychain_reader=lambda: "duji-strength-ref-test-token",
        ),
        log_dir=tmp_path / "logs",
        execute_production=False,
    )
    assert receipt["final_status"] == STATUS_BLOCKED_STRENGTH_REFERENCE
    assert receipt["failed_gate"] == "STRENGTH_REFERENCE_PREFLIGHT"
    assert called["n"] == 0
    strength = run_strength_reference_preflight(repo=roots["research"])
    assert strength["final_status"] == STATUS_BLOCKED_STRENGTH_REFERENCE
    assert strength["exists"] is False
    snap = inventory(repo=roots["research"], website=roots["website"], census=roots["census"])
    row = next(item for item in snap["dependencies"] if item["id"] == STRENGTH_REFERENCE_ID)
    assert row["production_class"] == KIND_PRODUCTION_RESEARCH_REFERENCE
    assert row["type"] == KIND_PRODUCTION_RESEARCH_REFERENCE
    assert not (roots["research"] / ELIGIBLE_EVENTS_REL).exists()


def test_missing_strength_evidence_contract_blocks_before_market(tmp_path: Path) -> None:
    roots = _seed(tmp_path, omit={"strength_contract_py"})
    called = {"n": 0}

    def market(**_k):
        called["n"] += 1
        raise AssertionError("market must not run")

    receipt = run_local_daily(
        repo=roots["research"],
        website_root=roots["website"],
        dry_run=False,
        now=datetime(2026, 9, 30, 16, 40, tzinfo=CN_TZ),
        hooks=DailyHooks(
            calendar_loader=lambda _repo: _calendar(),
            market_probe=market,
            market_vendor=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("vendor")),
        ),
        log_dir=tmp_path / "logs",
        execute_production=False,
    )
    assert receipt["final_status"] == STATUS_BLOCKED
    assert receipt["failed_gate"] == "RUNTIME_DEPENDENCY_PREFLIGHT"
    assert called["n"] == 0
    dep = run_runtime_dependency_preflight(
        repo=roots["research"],
        website=roots["website"],
        census=roots["census"],
    )
    assert "strength_contract_py" in dep["missing"]


def test_runtime_complete_pass() -> None:
    dep = run_runtime_dependency_preflight(
        repo=LIVE_REPO,
        website=LIVE_WEB,
        census=LIVE_CENSUS,
    )
    assert dep["final_status"] == STATUS_PASS
    assert dep["setup_manifest_exists"] is True
    assert dep["setup_manifest_sha256"] == EXPECTED_SETUP_MANIFEST_SHA256
    assert dep["forward_exit_references_complete"] is True
    assert dep["vendor_accessed"] is False
    assert dep["mutated"] is False
    assert dep.get("protected_object_count") == 37
    assert dep.get("protected_match_count") == 37
    assert dep.get("protected_missing") == []
    snap = inventory(repo=LIVE_REPO, website=LIVE_WEB, census=LIVE_CENSUS)
    row = next(item for item in snap["dependencies"] if item["id"] == "oos_tests")
    assert row["production_class"] == KIND_UNTRACKED_FROZEN_PROTECTED
    assert row["runtime_exists"] is True
    strength = run_strength_reference_preflight(repo=LIVE_REPO)
    assert strength["final_status"] == STATUS_PASS
    assert strength["runtime_sha256"] == EXPECTED_ELIGIBLE_EVENTS_SHA256
    assert strength["production_class"] == KIND_PRODUCTION_RESEARCH_REFERENCE
    ref = next(item for item in snap["dependencies"] if item["id"] == STRENGTH_REFERENCE_ID)
    assert ref["production_class"] == KIND_PRODUCTION_RESEARCH_REFERENCE
    assert ref["runtime_exists"] is True
    assert ref["runtime_sha256"] == EXPECTED_ELIGIBLE_EVENTS_SHA256


def test_no_desktop_dependency() -> None:
    os.environ["DUJI_RESEARCH_RUNTIME"] = str(LIVE_REPO)
    os.environ["DUJI_WEBSITE_REPO"] = str(LIVE_WEB)
    os.environ["CENSUS_ROOT"] = str(LIVE_CENSUS)
    roots = apply_runtime_roots()
    assert production_desktop_path_dependencies(
        repo=LIVE_REPO,
        website=LIVE_WEB,
        census=LIVE_CENSUS,
    ) == []
    for value in roots.values():
        assert "Desktop" not in value


def test_no_secret_leakage(monkeypatch) -> None:
    monkeypatch.setenv("TUSHARE_TOKEN", SECRET)
    dep = run_runtime_dependency_preflight(
        repo=LIVE_REPO,
        website=LIVE_WEB,
        census=LIVE_CENSUS,
    )
    blob = json.dumps(dep)
    assert SECRET not in blob
    walk = walk_orchestration_boundaries(repo=LIVE_REPO, website=LIVE_WEB, census=LIVE_CENSUS)
    assert SECRET not in json.dumps(walk)


def test_preflight_does_not_mutate() -> None:
    watched = [
        LIVE_REPO / SETUP_MANIFEST_REL,
        LIVE_REPO / "data/forward_evidence/raw/trade_cal.parquet",
        LIVE_REPO / "tmp/audit/duji_auto_daily/markers/2026-09-30.json",
        LIVE_REPO / "tmp/audit/duji_auto_daily/markers/2026-09-30.recovery.json",
        LIVE_REPO / "data/research/duji_a20_a40_forward_live_v1/forward_ledger.jsonl",
        LIVE_WEB / "data/duji_public/v1/latest.json",
    ]
    before = fingerprint_paths(watched)
    dep = run_runtime_dependency_preflight(
        repo=LIVE_REPO,
        website=LIVE_WEB,
        census=LIVE_CENSUS,
    )
    after = fingerprint_paths(watched)
    assert dep["mutated"] is False
    assert before == after
    assert sha256_file(LIVE_REPO / SETUP_MANIFEST_REL) == EXPECTED_SETUP_MANIFEST_SHA256

"""Performance Session V1.1.1 production code identity. Synthetic tmp git / injectable reader."""
from __future__ import annotations

import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.research.forward_evidence.performance import PERF_CONTRACT, REQUIRED_VALUE_KEYS, SPEC_PERF_DAILY_HASH
from app.research.forward_evidence.performance_auth import (
    PERFORMANCE_PRODUCTION_AUTH_VERSION,
    ProductionPerformanceWriteBlockedError,
    production_public_ledger_root,
)
from app.research.forward_evidence.performance_git_identity import (
    FixedGitIdentity,
    GitIdentity,
    PRODUCTION_IDENTITY_FILES,
    assert_session_git_heads_consistent,
    read_repository_git_identity,
    verify_caller_matches_repository_identity,
    verify_production_code_identity,
)
from app.research.forward_evidence.performance_observe import vault_fingerprint
from app.research.forward_evidence.performance_paths import production_performance_root
from app.research.forward_evidence.performance_session import run_performance_session
from test_historical_performance_v0 import ENTRY_DAY, _seed_observation_day
from test_performance_session_v1 import _run

FROZEN_SPEC_HASH = "fe147b6d3bc580c886c9fbabb1e52fb057b49f7412fab32c3b7e8ba422a0be5b"
HEAD = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
CLEAN = FixedGitIdentity(head=HEAD)


def _authorized(fe, snaps, perf, **kwargs):
    kwargs.setdefault("write", True)
    kwargs.setdefault("production_authorized", True)
    kwargs.setdefault("git_head", HEAD)
    kwargs.setdefault("identity_reader", CLEAN)
    return _run(fe, snaps, perf, **kwargs)


def _init_tmp_git(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True, text=True)
    (repo / "impl.py").write_text("ok\n", encoding="utf-8")
    subprocess.run(["git", "add", "impl.py"], cwd=repo, check=True, capture_output=True, text=True)
    subprocess.run(
        ["git", "-c", "user.email=identity@test", "-c", "user.name=identity", "commit", "-m", "init"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return repo


def test_01_production_caller_git_head_missing_blocked(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    with pytest.raises(ProductionPerformanceWriteBlockedError):
        _run(fe, seeded["snaps"], tmp_path / "perf", write=True, production_authorized=True, identity_reader=CLEAN)


def test_02_caller_git_head_not_actual_head_blocked(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    with pytest.raises(ProductionPerformanceWriteBlockedError):
        _authorized(fe, seeded["snaps"], tmp_path / "perf", git_head="cccccccccccccccccccccccccccccccccccccccc")


def test_03_caller_git_head_equals_actual_head_identity_pass() -> None:
    verified = verify_production_code_identity(caller_git_head=HEAD, identity_reader=CLEAN)
    assert verified == HEAD


def test_04_relevant_tracked_implementation_dirty_blocked() -> None:
    dirty = FixedGitIdentity(head=HEAD, dirty_relative_paths=("backend/app/research/forward_evidence/performance.py",))
    with pytest.raises(ProductionPerformanceWriteBlockedError):
        verify_production_code_identity(caller_git_head=HEAD, identity_reader=dirty)


def test_05_unrelated_untracked_does_not_block(tmp_path: Path) -> None:
    repo = _init_tmp_git(tmp_path)
    (repo / "leftover_research.py").write_text("unrelated\n", encoding="utf-8")
    identity = read_repository_git_identity(repo, files=("impl.py",))
    assert identity.dirty_relative_paths == ()
    assert verify_caller_matches_repository_identity(identity.head, identity) == identity.head


def test_06_production_authorized_false_blocked(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    with pytest.raises(ProductionPerformanceWriteBlockedError):
        _run(
            fe,
            seeded["snaps"],
            production_performance_root(),
            write=True,
            production_authorized=False,
            git_head=HEAD,
            identity_reader=CLEAN,
        )


def test_07_dry_run_ignores_production_identity_gate(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    dirty = FixedGitIdentity(head=HEAD, dirty_relative_paths=("performance.py",))
    result = _run(
        fe,
        seeded["snaps"],
        write=False,
        production_authorized=True,
        identity_reader=dirty,
    )
    assert result.status == "DRY_RUN"
    assert result.wrote is False
    assert result.commit["git_head"] == ""


def test_08_production_performance_event_git_head_nonzero(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    result = _authorized(fe, seeded["snaps"], tmp_path / "perf")
    assert result.observations[0]["git_head"]
    assert result.observations[0]["git_head"] != ""


def test_09_performance_event_git_head_equals_verified_head(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    result = _authorized(fe, seeded["snaps"], tmp_path / "perf")
    assert result.observations[0]["git_head"] == HEAD


def test_10_perf_commit_git_head_equals_verified_head(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    result = _authorized(fe, seeded["snaps"], tmp_path / "perf")
    assert result.commit["git_head"] == HEAD
    opened = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (tmp_path / "perf" / "events").rglob("*.json")
        if json.loads(path.read_text(encoding="utf-8")).get("event_type") == "PERF_SESSION_OPENED"
    ]
    committed = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (tmp_path / "perf" / "events").rglob("*.json")
        if json.loads(path.read_text(encoding="utf-8")).get("event_type") == "PERF_SESSION_COMMITTED"
    ]
    assert opened[0]["git_head"] == HEAD
    assert committed[0]["git_head"] == HEAD


def test_11_event_git_head_mismatch_commit_blocked() -> None:
    with pytest.raises(ProductionPerformanceWriteBlockedError):
        assert_session_git_heads_consistent(
            verified_git_head=HEAD,
            events=[{"git_head": HEAD}, {"git_head": "dddddddddddddddddddddddddddddddddddddddd"}],
            commit={"git_head": HEAD},
        )


def test_12_formulas_unchanged() -> None:
    assert SPEC_PERF_DAILY_HASH == FROZEN_SPEC_HASH
    assert PERF_CONTRACT["return_from_entry_close"] == "adj_close / frozen_entry_adj_open - 1"
    assert PERF_CONTRACT["return_from_entry_high"] == "adj_high / frozen_entry_adj_open - 1"


def test_13_event_business_values_unchanged(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    unauthorized = _run(fe, seeded["snaps"], tmp_path / "plain", write=True)
    authorized = _authorized(fe, seeded["snaps"], tmp_path / "auth")
    left = unauthorized.observations[0]["values"]
    right = authorized.observations[0]["values"]
    for key in REQUIRED_VALUE_KEYS:
        assert left[key] == right[key]


def test_14_fe_vault_untouched(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    before = vault_fingerprint(fe)
    _authorized(fe, seeded["snaps"], tmp_path / "perf")
    assert vault_fingerprint(fe) == before


def test_15_tmp_test_vault_without_authorization_still_works(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    result = _run(fe, seeded["snaps"], tmp_path / "perf", write=True)
    assert result.wrote is True
    assert result.observations[0]["git_head"] == ""
    assert result.commit["schema"] == "performance_session_commit.v1"


def test_16_no_automatic_caller_git_head_filling() -> None:
    source = inspect.getsource(verify_production_code_identity)
    assert "caller_git_head = identity" not in source
    assert "git_head = identity.head" not in source
    session_src = inspect.getsource(run_performance_session)
    assert "envelope_git_head = git_head" in session_src
    assert "evidence_now" in session_src


def test_17_no_env_authorization() -> None:
    import app.research.forward_evidence.performance_auth as auth_mod
    import app.research.forward_evidence.performance_git_identity as ident_mod

    for source in (inspect.getsource(auth_mod), inspect.getsource(ident_mod)):
        assert "getenv" not in source
        assert "os.environ" not in source
    assert PERFORMANCE_PRODUCTION_AUTH_VERSION == "V1.1.1"


def test_18_no_force_bypass() -> None:
    import app.research.forward_evidence.performance_session as session_mod

    source = inspect.getsource(session_mod)
    assert "force=True" not in source
    sig = inspect.signature(run_performance_session)
    assert "force" not in sig.parameters
    assert sig.parameters["production_authorized"].default is False


def test_19_wrong_path_still_blocked(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    with pytest.raises(ProductionPerformanceWriteBlockedError):
        _authorized(fe, seeded["snaps"], fe)
    with pytest.raises(ProductionPerformanceWriteBlockedError):
        _authorized(fe, seeded["snaps"], production_public_ledger_root())


def test_20_idempotency_preserved(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_observation_day(fe)
    first = _authorized(fe, seeded["snaps"], perf)
    commit_path = perf / "sessions" / ENTRY_DAY / "PERF-2026-08-26" / "COMMIT.json"
    before = commit_path.read_bytes()
    fp = vault_fingerprint(perf)
    second = _authorized(fe, seeded["snaps"], perf)
    assert first.observations[0]["content_sha256"] == second.observations[0]["content_sha256"]
    observed = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (perf / "events").rglob("*.json")
        if json.loads(path.read_text(encoding="utf-8")).get("event_type") == "PERFORMANCE_OBSERVED"
    ]
    assert len(observed) == 1
    assert commit_path.read_bytes() == before
    assert vault_fingerprint(perf) == fp


def test_tmp_git_dirty_impl_detected(tmp_path: Path) -> None:
    repo = _init_tmp_git(tmp_path)
    (repo / "impl.py").write_text("changed\n", encoding="utf-8")
    identity = read_repository_git_identity(repo, files=("impl.py",))
    assert identity.dirty_relative_paths
    with pytest.raises(ProductionPerformanceWriteBlockedError):
        verify_caller_matches_repository_identity(identity.head, identity)


def test_identity_files_cover_production_impl() -> None:
    assert "backend/app/research/forward_evidence/performance_session.py" in PRODUCTION_IDENTITY_FILES
    assert "backend/app/research/forward_evidence/performance_git_identity.py" in PRODUCTION_IDENTITY_FILES


def test_mismatch_commit_git_head_blocked() -> None:
    with pytest.raises(ProductionPerformanceWriteBlockedError):
        assert_session_git_heads_consistent(
            verified_git_head=HEAD,
            events=[{"git_head": HEAD}],
            commit={"git_head": "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"},
        )


def test_git_identity_type() -> None:
    identity = CLEAN()
    assert isinstance(identity, GitIdentity)
    assert identity.head == HEAD

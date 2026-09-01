"""Performance Session V1.1 production write authorization. Synthetic tmp_path only."""
from __future__ import annotations

import inspect
import json
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.research.forward_evidence.performance import (
    PERF_CONTRACT,
    REQUIRED_VALUE_KEYS,
    SPEC_PERF_DAILY_HASH,
)
from app.research.forward_evidence.performance_auth import (
    AUTHORIZED_PERFORMANCE_V1_GIT_HEAD,
    PERFORMANCE_PRODUCTION_AUTH_VERSION,
    ProductionPerformanceWriteBlockedError,
    production_public_ledger_root,
)
from app.research.forward_evidence.performance_git_identity import FixedGitIdentity
from app.research.forward_evidence.performance_events import COMMIT_SCHEMA, PERF_EVENT_TYPES
from app.research.forward_evidence.performance_observe import vault_fingerprint
from app.research.forward_evidence.performance_paths import production_performance_root
from app.research.forward_evidence.performance_session import run_performance_session
from app.research.forward_evidence.performance_vault import PerformanceEvidenceVault
from test_historical_performance_v0 import ENTRY_DAY, _seed_observation_day
from test_performance_session_v1 import _run

FROZEN_SPEC_HASH = "fe147b6d3bc580c886c9fbabb1e52fb057b49f7412fab32c3b7e8ba422a0be5b"
AUTH_HEAD = AUTHORIZED_PERFORMANCE_V1_GIT_HEAD
VERIFIED_HEAD = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
CLEAN_IDENTITY = FixedGitIdentity(head=VERIFIED_HEAD)


def test_01_write_true_without_authorization_blocked(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    prod = production_performance_root()
    before = vault_fingerprint(prod) if prod.exists() else None
    with pytest.raises(ProductionPerformanceWriteBlockedError):
        _run(fe, seeded["snaps"], write=True)
    if before is None:
        assert not prod.exists()
    else:
        assert vault_fingerprint(prod) == before


def test_02_authorization_false_blocked(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    prod = production_performance_root()
    before = vault_fingerprint(prod) if prod.exists() else None
    with pytest.raises(ProductionPerformanceWriteBlockedError):
        _run(
            fe,
            seeded["snaps"],
            production_performance_root(),
            write=True,
            production_authorized=False,
            git_head=AUTH_HEAD,
        )
    if before is None:
        assert not prod.exists()
    else:
        assert vault_fingerprint(prod) == before


def test_03_missing_git_head_blocked(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    with pytest.raises(ProductionPerformanceWriteBlockedError):
        _run(fe, seeded["snaps"], tmp_path / "perf", write=True, production_authorized=True)
    assert not (tmp_path / "perf").exists()


def test_04_wrong_git_head_blocked(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    with pytest.raises(ProductionPerformanceWriteBlockedError):
        _run(
            fe,
            seeded["snaps"],
            tmp_path / "perf",
            write=True,
            production_authorized=True,
            git_head="deadbeef" * 8,
            identity_reader=CLEAN_IDENTITY,
        )
    assert not (tmp_path / "perf").exists()


def test_05_correct_git_head_authorization_tmp_allowed(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_observation_day(fe)
    result = _run(
        fe,
        seeded["snaps"],
        perf,
        write=True,
        production_authorized=True,
        git_head=VERIFIED_HEAD,
        identity_reader=CLEAN_IDENTITY,
    )
    assert result.wrote is True
    assert result.status == "COMMITTED"
    assert (perf / "sessions" / ENTRY_DAY / "PERF-2026-08-26" / "COMMIT.json").is_file()
    assert result.commit["git_head"] == VERIFIED_HEAD
    assert perf.resolve() != production_performance_root().resolve()


def test_06_authorized_but_fe_root_as_perf_root_blocked(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    with pytest.raises(ProductionPerformanceWriteBlockedError):
        _run(
            fe,
            seeded["snaps"],
            fe,
            write=True,
            production_authorized=True,
            git_head=AUTH_HEAD,
        )


def test_07_authorized_but_duji_public_root_blocked(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    with pytest.raises(ProductionPerformanceWriteBlockedError):
        _run(
            fe,
            seeded["snaps"],
            production_public_ledger_root(),
            write=True,
            production_authorized=True,
            git_head=AUTH_HEAD,
        )


def test_08_dry_run_unaffected(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    result = _run(fe, seeded["snaps"], write=False)
    assert result.wrote is False
    assert result.status == "DRY_RUN"
    assert result.session_id == "PERF-2026-08-26"
    assert result.observations


def test_09_formulas_unchanged() -> None:
    assert SPEC_PERF_DAILY_HASH == FROZEN_SPEC_HASH
    assert PERF_CONTRACT["adj_close"] == "raw_close * observation_day_adj_factor"
    assert PERF_CONTRACT["return_from_entry_close"] == "adj_close / frozen_entry_adj_open - 1"


def test_10_event_schema_unchanged() -> None:
    assert "PERFORMANCE_OBSERVED" in PERF_EVENT_TYPES
    assert REQUIRED_VALUE_KEYS[:3] == ("observation_session", "entry_session", "signal_event_id")
    assert "peak_return_from_entry" not in REQUIRED_VALUE_KEYS


def test_11_commit_schema_unchanged(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    result = _run(fe, seeded["snaps"], tmp_path / "perf", write=True)
    assert result.commit["schema"] == "performance_session_commit.v1"
    assert COMMIT_SCHEMA == "performance_session_commit.v1"


def test_12_fe_vault_untouched(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    before = vault_fingerprint(fe)
    _run(
        fe,
        seeded["snaps"],
        tmp_path / "perf",
        write=True,
        production_authorized=True,
        git_head=VERIFIED_HEAD,
        identity_reader=CLEAN_IDENTITY,
    )
    assert vault_fingerprint(fe) == before


def test_13_default_api_remains_non_writing() -> None:
    sig = inspect.signature(run_performance_session)
    assert sig.parameters["write"].default is False
    assert sig.parameters["production_authorized"].default is False


def test_14_production_authorization_must_be_explicit() -> None:
    import app.research.forward_evidence.performance_auth as auth_mod
    import app.research.forward_evidence.performance_session as session_mod

    for source in (inspect.getsource(auth_mod), inspect.getsource(session_mod)):
        assert "getenv" not in source
        assert "os.environ" not in source
        assert "force=True" not in source
        assert "subprocess" not in source
    assert auth_mod.PERFORMANCE_PRODUCTION_AUTH_VERSION == "V1.1.1"
    assert auth_mod.AUTHORIZED_PERFORMANCE_V1_GIT_HEAD == "68f296088876d408dddbe14b8dbe390ec3c47cc8"


def test_15_rerun_identical_remains_idempotent(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    perf = tmp_path / "perf"
    seeded = _seed_observation_day(fe)
    kwargs = {"write": True, "production_authorized": True, "git_head": VERIFIED_HEAD, "identity_reader": CLEAN_IDENTITY}
    first = _run(fe, seeded["snaps"], perf, **kwargs)
    fp = vault_fingerprint(perf)
    commit_path = perf / "sessions" / ENTRY_DAY / "PERF-2026-08-26" / "COMMIT.json"
    commit_bytes = commit_path.read_bytes()
    second = _run(fe, seeded["snaps"], perf, **kwargs)
    assert first.observations[0]["content_sha256"] == second.observations[0]["content_sha256"]
    observed = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (perf / "events").rglob("*.json")
        if json.loads(path.read_text(encoding="utf-8")).get("event_type") == "PERFORMANCE_OBSERVED"
    ]
    assert len(observed) == 1
    assert commit_path.read_bytes() == commit_bytes
    assert vault_fingerprint(perf) == fp


def test_truthy_authorization_rejected(tmp_path: Path) -> None:
    fe = tmp_path / "fe"
    seeded = _seed_observation_day(fe)
    with pytest.raises(ProductionPerformanceWriteBlockedError):
        _run(
            fe,
            seeded["snaps"],
            production_performance_root(),
            write=True,
            production_authorized=1,  # type: ignore[arg-type]
            git_head=AUTH_HEAD,
        )


def test_direct_production_vault_blocked(tmp_path: Path) -> None:
    with pytest.raises(ProductionPerformanceWriteBlockedError):
        PerformanceEvidenceVault(production_performance_root(), fe_root=tmp_path / "fe")

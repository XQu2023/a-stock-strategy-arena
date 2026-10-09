"""Strength evidence contract V1. No live daily. No 09-30 FE rewrite."""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.research.duji_runtime_dependency_v1 import (
    ELIGIBLE_EVENTS_REL,
    EXPECTED_ELIGIBLE_EVENTS_SHA256,
    STATUS_BLOCKED_STRENGTH_REFERENCE,
    run_strength_reference_preflight,
    sha256_file,
)
from app.research.duji_strength_evidence_contract_v1.constants import INCIDENT_STATUS
from app.research.duji_strength_evidence_contract_v1.contract import (
    apply_strength_contract,
    assert_session_contract,
    load_incident,
)
from app.research.duji_strength_evidence_contract_v1.errors import StrengthEvidenceError
from app.research.duji_strength_evidence_contract_v1.identity import require_reference_identity
from app.research.duji_strength_evidence_contract_v1.paths import (
    components_path,
    contract_required,
    evidence_dir,
    manifest_path,
)
from app.research.duji_strength_evidence_contract_v1.persist import write_session_evidence
from app.research.duji_strength_evidence_contract_v1.replay import replay_from_table, verify_replay
from app.research.s9_signal_strength_absolute_scale_v1.constants import PARENT_UNIVERSE_N
from app.research.s9_signal_strength_absolute_scale_v1.daily_strength import StrengthReferenceMissing, compute_score_bundle


FUTURE = date(2026, 10, 8)
FROZEN = date(2026, 9, 30)
OFFICIAL_0930 = Path("/Users/user/duji-runtime/data/forward_evidence/daily_reports/2026-09-30_manual_live.json")
SECRET = "duji-strength-contract-secret-NOT-FOR-GIT"


def _sha(path: Path) -> str:
    return sha256_file(path)


def _write_events(path: Path, n: int = PARENT_UNIVERSE_N) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for idx in range(n):
            handle.write(json.dumps({"signal_date": "2017-04-07", "ts_code": "TEST.SZ", "i": idx}) + "\n")
    return _sha(path)


def _extended(n_days: int = 80) -> SimpleNamespace:
    start = date(2017, 4, 7)
    dates = tuple(start + timedelta(days=i) for i in range(n_days - 1)) + (FUTURE,)
    n = len(dates)
    close = np.linspace(10.0, 12.0, n).reshape(n, 1)
    volume = np.full((n, 1), 1_000_000.0)
    return SimpleNamespace(
        dates=dates,
        symbols=("TEST.SZ",),
        open=close,
        high=close * 1.01,
        low=close * 0.99,
        close=close,
        volume=volume,
        amount=volume * close,
        adj=np.ones((n, 1)),
        circ_mv=np.full((n, 1), 5_000.0),
        eligible=np.ones((n, 1), dtype=bool),
        universe_sha="test-universe",
    )


def test_incident_frozen_no_backfill() -> None:
    body = load_incident()
    assert body["status"] == INCIDENT_STATUS
    assert body["backfill_allowed"] is False
    assert body["session"] == "2026-09-30"
    assert contract_required(FROZEN) is False
    assert contract_required(FUTURE) is True


def test_missing_reference_blocks(tmp_path: Path) -> None:
    with pytest.raises(StrengthEvidenceError) as exc:
        require_reference_identity(repo=tmp_path)
    assert exc.value.reason == "BLOCKED_STRENGTH_REFERENCE"
    dep = run_strength_reference_preflight(repo=tmp_path)
    assert dep["final_status"] == STATUS_BLOCKED_STRENGTH_REFERENCE


def test_wrong_reference_hash_blocks(tmp_path: Path) -> None:
    dest = tmp_path / ELIGIBLE_EVENTS_REL
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("{}\n", encoding="utf-8")
    assert _sha(dest) != EXPECTED_ELIGIBLE_EVENTS_SHA256
    with pytest.raises(StrengthEvidenceError):
        require_reference_identity(repo=tmp_path)
    dep = run_strength_reference_preflight(repo=tmp_path)
    assert dep["final_status"] == STATUS_BLOCKED_STRENGTH_REFERENCE


def test_missing_manifest_and_components_block(tmp_path: Path) -> None:
    with pytest.raises(StrengthEvidenceError) as exc:
        assert_session_contract(tmp_path, FUTURE)
    assert exc.value.reason == "STRENGTH_MANIFEST_MISSING"
    dest = evidence_dir(FUTURE, repo=tmp_path)
    dest.mkdir(parents=True)
    manifest_path(FUTURE, repo=tmp_path).write_text("{}", encoding="utf-8")
    with pytest.raises(StrengthEvidenceError) as exc:
        assert_session_contract(tmp_path, FUTURE)
    assert exc.value.reason == "STRENGTH_COMPONENTS_MISSING"


def test_replay_mismatch_blocks() -> None:
    table = [
        {"signal_date": "2017-04-07", "ts_code": "TEST.SZ", "ret1": 0.1, "ret10": 0.1, "vol_ratio": 1.0, "rank_20": 0.5, "impulse_dd": 0.2},
        {"signal_date": FUTURE.isoformat(), "ts_code": "TEST.SZ", "ret1": 0.2, "ret10": 0.1, "vol_ratio": 1.0, "rank_20": 0.5, "impulse_dd": 0.2},
    ]
    replayed = replay_from_table(table, session=FUTURE)
    bad = [dict(replayed[0], strength_score=0.0)]
    with pytest.raises(StrengthEvidenceError) as exc:
        verify_replay(bad, replayed)
    assert exc.value.reason == "STRENGTH_REPLAY_MISMATCH"


def test_complete_valid_evidence_pass(tmp_path: Path, monkeypatch) -> None:
    events = tmp_path / ELIGIBLE_EVENTS_REL
    digest = _write_events(events)
    monkeypatch.setattr(
        "app.research.duji_strength_evidence_contract_v1.identity.EXPECTED_ELIGIBLE_EVENTS_SHA256",
        digest,
    )
    computer = SimpleNamespace(extended=_extended())
    rows = [{"signal_date": FUTURE.isoformat(), "ts_code": "TEST.SZ", "name": "T", "Frozen_S9": "YES", "Practical_V1": "YES"}]
    result = apply_strength_contract(
        rows,
        session_date=FUTURE,
        computer=computer,
        reports_dir=tmp_path / "reports",
        repo=tmp_path,
        report={"git_head": "a" * 40, "source_snapshot_hashes": {"trade_cal_hash": "t", "stock_basic_hash": "s"}},
    )
    assert result["final_status"] == "PASS"
    assert result["replay_match"] == "100%"
    assert manifest_path(FUTURE, repo=tmp_path).is_file()
    assert components_path(FUTURE, repo=tmp_path).is_file()
    assert result["rows"][0]["ts_code"] == "TEST.SZ"
    assert "ret1" in result["rows"][0]
    assert "ret1_pct" in result["rows"][0]
    assert "n_hist" in result["rows"][0]
    checked = assert_session_contract(tmp_path, FUTURE)
    assert checked["replay_match"] == "100%"


def test_zero_signal_session_valid(tmp_path: Path, monkeypatch) -> None:
    digest = _write_events(tmp_path / ELIGIBLE_EVENTS_REL)
    monkeypatch.setattr(
        "app.research.duji_strength_evidence_contract_v1.identity.EXPECTED_ELIGIBLE_EVENTS_SHA256",
        digest,
    )
    computer = SimpleNamespace(extended=_extended())
    result = apply_strength_contract(
        [],
        session_date=FUTURE,
        computer=computer,
        reports_dir=tmp_path / "reports",
        repo=tmp_path,
        report={"git_head": "b" * 40},
    )
    assert result["final_status"] == "PASS"
    assert result["rows"] == []
    assert assert_session_contract(tmp_path, FUTURE)["final_status"] == "PASS"


def test_legitimate_unrated_allowed() -> None:
    table = [{"signal_date": FUTURE.isoformat(), "ts_code": "TEST.SZ", "ret1": None, "ret10": None, "vol_ratio": None, "rank_20": None, "impulse_dd": None}]
    replayed = replay_from_table(table, session=FUTURE)
    assert replayed[0]["strength_score"] is None
    assert replayed[0]["strength_label"] == "未评级"
    assert verify_replay(replayed, replayed)["replay_match"] == "100%"


def test_historical_0930_untouched(tmp_path: Path) -> None:
    before = _sha(OFFICIAL_0930) if OFFICIAL_0930.is_file() else None
    computer = SimpleNamespace(extended=_extended())
    rows = [{"signal_date": "2026-09-30", "ts_code": "TEST.SZ", "name": "T", "Frozen_S9": "YES"}]
    result = apply_strength_contract(
        rows,
        session_date=FROZEN,
        computer=computer,
        reports_dir=tmp_path / "reports",
        repo=tmp_path,
    )
    assert result["historical_frozen"] is True
    assert result["wrote_evidence"] is False
    assert not evidence_dir(FROZEN, repo=tmp_path).exists()
    if before:
        assert _sha(OFFICIAL_0930) == before


def test_no_future_leak() -> None:
    table = [
        {"signal_date": "2026-10-09", "ts_code": "TEST.SZ", "ret1": 0.1, "ret10": 0.1, "vol_ratio": 1.0, "rank_20": 0.5, "impulse_dd": 0.2},
    ]
    with pytest.raises(StrengthEvidenceError) as exc:
        replay_from_table(table, session=FUTURE)
    assert exc.value.reason == "STRENGTH_FUTURE_LEAK"


def test_no_secret_leakage(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TUSHARE_TOKEN", SECRET)
    digest = _write_events(tmp_path / ELIGIBLE_EVENTS_REL)
    monkeypatch.setattr(
        "app.research.duji_strength_evidence_contract_v1.identity.EXPECTED_ELIGIBLE_EVENTS_SHA256",
        digest,
    )
    result = apply_strength_contract(
        [],
        session_date=FUTURE,
        computer=SimpleNamespace(extended=_extended()),
        reports_dir=tmp_path / "reports",
        repo=tmp_path,
        report={"git_head": "c" * 40},
    )
    blob = json.dumps(result)
    assert SECRET not in blob
    assert SECRET not in json.dumps(load_incident())


def test_missing_reference_not_fail_soft_unrated(tmp_path: Path) -> None:
    computer = SimpleNamespace(extended=_extended())
    rows = [{"signal_date": FUTURE.isoformat(), "ts_code": "TEST.SZ", "Frozen_S9": "YES"}]
    with pytest.raises(StrengthEvidenceError):
        apply_strength_contract(
            rows,
            session_date=FUTURE,
            computer=computer,
            reports_dir=tmp_path / "reports",
            repo=tmp_path,
        )
    with pytest.raises(StrengthReferenceMissing):
        compute_score_bundle(
            rows,
            session_date=FUTURE,
            extended=computer.extended,
            reports_dir=tmp_path / "reports",
            historical_events_path=tmp_path / "missing.jsonl",
            require_reference=True,
        )


def test_append_only_manifest(tmp_path: Path) -> None:
    write_session_evidence(
        repo=tmp_path,
        session=FUTURE,
        manifest={"signal_session": FUTURE.isoformat(), "a": 1},
        components=[],
        replay_table=[],
    )
    with pytest.raises(StrengthEvidenceError) as exc:
        write_session_evidence(
            repo=tmp_path,
            session=FUTURE,
            manifest={"signal_session": FUTURE.isoformat(), "a": 2},
            components=[],
            replay_table=[],
        )
    assert exc.value.reason == "STRENGTH_MANIFEST_OVERWRITE_FORBIDDEN"

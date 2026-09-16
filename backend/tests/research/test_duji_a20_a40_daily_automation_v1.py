from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from app.research.duji_daily_pipeline.double_trend_stage import (
    run_double_trend_stage,
)
from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.duji_daily_pipeline.website_stage import (
    assert_no_unrelated_dirty,
    commit_website_data,
)

SESSION = "2026-09-17"


def _engine(**kwargs) -> dict:
    output = Path(kwargs["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "daily_publication_preview.json").write_text(
        json.dumps(
            {
                "latest": {
                    "as_of_session": kwargs["session_date"],
                    "a20_new": [],
                    "a40_new": [],
                }
            }
        ),
        encoding="utf-8",
    )
    return {
        "engine_status": "VALID_ZERO_EVENTS",
        "resolved_session": kwargs["session_date"],
        "data_complete": True,
        "a20_event_count": 0,
        "a40_event_count": 0,
        "artifact_hash": "a" * 64,
    }


def test_dry_run_uses_exact_session_and_never_publishes(tmp_path: Path) -> None:
    published = {"count": 0}

    def publisher(**_kwargs):
        published["count"] += 1
        raise AssertionError("dry-run must not publish")

    report = run_double_trend_stage(
        repo=tmp_path,
        website_root=tmp_path / "site",
        session_date=SESSION,
        dry_run=True,
        runner=_engine,
        publisher=publisher,
    )
    assert report["resolved_session"] == SESSION
    assert report["publication_status"] == "DRY_RUN_NOT_PUBLISHED"
    assert published["count"] == 0


@pytest.mark.parametrize(
    "result",
    [
        {
            "engine_status": "VALID_ZERO_EVENTS",
            "resolved_session": "2026-09-16",
            "data_complete": True,
        },
        {
            "engine_status": "DATA_NOT_READY",
            "resolved_session": SESSION,
            "data_complete": False,
        },
    ],
)
def test_stale_or_incomplete_engine_result_is_not_published(
    tmp_path: Path,
    result: dict,
) -> None:
    with pytest.raises(PipelineStop, match="engine session/data mismatch"):
        run_double_trend_stage(
            repo=tmp_path,
            website_root=tmp_path / "site",
            session_date=SESSION,
            dry_run=False,
            runner=lambda **_kwargs: result,
            publisher=lambda **_kwargs: (_ for _ in ()).throw(
                AssertionError("must not publish")
            ),
        )


def test_engine_exception_remains_independent_failure(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="simulated"):
        run_double_trend_stage(
            repo=tmp_path,
            website_root=tmp_path / "site",
            session_date=SESSION,
            dry_run=False,
            runner=lambda **_kwargs: (_ for _ in ()).throw(
                RuntimeError("simulated engine exception")
            ),
        )


def test_successful_publication_has_independent_status(tmp_path: Path) -> None:
    report = run_double_trend_stage(
        repo=tmp_path,
        website_root=tmp_path / "site",
        session_date=SESSION,
        dry_run=False,
        runner=_engine,
        publisher=lambda **_kwargs: {
            "status": "PUBLISHED_ATOMICALLY",
            "published_session": SESSION,
            "artifact_hash": "b" * 64,
            "a20_event_count": 1,
            "a40_event_count": 2,
        },
    )
    assert report["publication_status"] == "PUBLISHED_ATOMICALLY"
    assert report["a20_event_count"] == 1
    assert report["a40_event_count"] == 2


def test_dirty_gate_allows_only_daily_family_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "app.research.duji_daily_pipeline.website_stage._porcelain",
        lambda _root: [
            " M data/duji_public/v1/latest.json",
            " M data/duji_double_trend/v1/latest.json",
        ],
    )
    assert assert_no_unrelated_dirty(tmp_path, session_date=SESSION) == []


def test_data_commit_accepts_double_trend_but_not_code(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "test"],
        cwd=tmp_path,
        check=True,
    )
    public = tmp_path / "data/duji_double_trend/v1/latest.json"
    public.parent.mkdir(parents=True)
    public.write_text("{}\n", encoding="utf-8")
    subprocess.run(["git", "add", "--", str(public)], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "commit", "-m", "seed"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    public.write_text('{"session":"new"}\n', encoding="utf-8")
    commit = commit_website_data(
        tmp_path,
        session_date=SESSION,
        dry_run=False,
    )
    assert commit
    (tmp_path / "app.js").write_text("changed", encoding="utf-8")
    with pytest.raises(PipelineStop, match="non-data website change"):
        commit_website_data(
            tmp_path,
            session_date=SESSION,
            dry_run=False,
        )

"""Thin publication / release invocation. Reuses existing website pipeline modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.research.duji_daily_pipeline.double_trend_stage import publish_candidate, run_double_trend_stage
from app.research.duji_daily_pipeline.publisher_stage import run_publisher_stage
from app.research.duji_daily_pipeline.website_stage import (
    commit_website_data,
    git_head,
    ingest_candidate,
    read_only_anti_rollback,
    resolve_website_root,
)


def invoke_publisher_stage(repo: Path, **kwargs: Any) -> dict[str, Any]:
    return run_publisher_stage(repo, **kwargs)


def invoke_ingest_candidate(**kwargs: Any) -> dict[str, Any]:
    return ingest_candidate(**kwargs)


def invoke_strength_sidecar(
    *,
    website_root: Path,
    snapshot: dict[str, Any],
    fe_report: dict[str, Any],
    session_date: str,
    write: bool,
) -> dict[str, Any]:
    from app.research.duji_daily_pipeline.website_stage import _import_website

    module = _import_website(website_root, "pipeline.strength_display_publish")
    return module.publish_strength_display(
        website_root=website_root,
        snapshot=snapshot,
        fe_report=fe_report,
        session_date=session_date,
        write=write,
    )


def invoke_double_trend_publication(**kwargs: Any) -> dict[str, Any]:
    if "source" in kwargs:
        return publish_candidate(**kwargs)
    return run_double_trend_stage(**kwargs)


def invoke_unified_b1_anti_rollback(website_root: Path) -> dict[str, Any]:
    from app.research.duji_daily_pipeline.website_stage import _import_website

    unified = _import_website(website_root, "pipeline.unified_baseline_v1")
    baseline = unified.inspect_unified_baseline(website_root)
    anti = read_only_anti_rollback(website_root)
    return {"unified": baseline, "anti_rollback": anti}


def invoke_commit_website_data(website_root: Path, *, session_date: str, dry_run: bool) -> str | None:
    return commit_website_data(website_root, session_date=session_date, dry_run=dry_run)


def resolve_release_root(website_root: Path | None, *, explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    return resolve_website_root(website_root)


def current_release_sha(website_root: Path) -> str:
    return git_head(website_root)

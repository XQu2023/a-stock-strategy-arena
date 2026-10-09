"""Authoritative research-repo git_head for PERF. Never invent a SHA."""

from __future__ import annotations

import re
from pathlib import Path

from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.duji_daily_pipeline.pipeline_v1 import research_head

_FULL_SHA = re.compile(r"^[0-9a-f]{40}$")


def resolve_research_git_head(repo: Path) -> str:
    """Caller-declared PERF git_head = official research `git rev-parse HEAD`.

    Matches DUJI Daily Pipeline V1 (`receipt.research_git_head`).
    PERF independently re-proves HEAD and never fills this value.
    """
    try:
        head = str(research_head(repo) or "").strip()
    except Exception as exc:
        raise PipelineStop("GIT_HEAD_UNRESOLVED", f"cannot read research HEAD: {exc}") from exc
    if not _FULL_SHA.fullmatch(head):
        raise PipelineStop("GIT_HEAD_UNRESOLVED", "research HEAD is not a full 40-char SHA")
    return head

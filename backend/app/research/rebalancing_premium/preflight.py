"""Safety preflight for REBALANCING PREMIUM A-SHARE V1.

This module deliberately performs no market-data writes and has no dependency on
S9, Forward Evidence, or minute-download state.  It validates paths before a
research runner is allowed to create an output artifact.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

RESEARCH_CUTOFF = "2026-08-18"
REQUIRED_BRANCH = "research/rebalancing-premium-a-share-v1"

PROTECTED_TOKENS = (
    "forward_evidence",
    "forward_oos",
    "minute",
    "s9",
    "production",
)


@dataclass(frozen=True)
class PreflightResult:
    safe: bool
    reason: str


def validate_output_path(path: Path, research_root: Path) -> PreflightResult:
    """Allow writes only beneath the dedicated research root.

    This is fail-closed: unresolved paths, root itself, or paths containing a
    protected namespace token are rejected.
    """
    try:
        root = research_root.resolve(strict=False)
        target = path.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        return PreflightResult(False, f"PATH_RESOLUTION_FAILED:{exc.__class__.__name__}")

    if target == root:
        return PreflightResult(False, "OUTPUT_MUST_BE_CHILD_OF_RESEARCH_ROOT")

    try:
        target.relative_to(root)
    except ValueError:
        return PreflightResult(False, "OUTPUT_OUTSIDE_RESEARCH_ROOT")

    lowered_parts = {part.lower() for part in target.parts}
    for token in PROTECTED_TOKENS:
        if token in lowered_parts:
            return PreflightResult(False, f"PROTECTED_NAMESPACE:{token}")

    return PreflightResult(True, "SAFE")


def validate_cutoff(requested_end_date: str) -> PreflightResult:
    if requested_end_date > RESEARCH_CUTOFF:
        return PreflightResult(False, "RESEARCH_CUTOFF_EXCEEDED")
    return PreflightResult(True, "SAFE")

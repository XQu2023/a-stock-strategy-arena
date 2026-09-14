from pathlib import Path

from app.research.rebalancing_premium.preflight import (
    validate_cutoff,
    validate_output_path,
)


def test_allows_dedicated_research_child(tmp_path: Path) -> None:
    root = tmp_path / "rebalancing_premium"
    result = validate_output_path(root / "results" / "phase1.json", root)
    assert result.safe is True


def test_rejects_path_outside_research_root(tmp_path: Path) -> None:
    root = tmp_path / "rebalancing_premium"
    result = validate_output_path(tmp_path / "other" / "result.json", root)
    assert result.safe is False
    assert result.reason == "OUTPUT_OUTSIDE_RESEARCH_ROOT"


def test_rejects_protected_namespace(tmp_path: Path) -> None:
    root = tmp_path / "rebalancing_premium"
    result = validate_output_path(root / "forward_evidence" / "result.json", root)
    assert result.safe is False
    assert result.reason == "PROTECTED_NAMESPACE:forward_evidence"


def test_cutoff_is_inclusive() -> None:
    assert validate_cutoff("2026-08-18").safe is True


def test_rejects_post_cutoff_data() -> None:
    result = validate_cutoff("2026-08-19")
    assert result.safe is False
    assert result.reason == "RESEARCH_CUTOFF_EXCEEDED"

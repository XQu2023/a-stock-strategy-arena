"""Forward Evidence data provider. No live Tushare. Isolated roots only."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Protocol

from app.research.forward_evidence.constants import (
    REQUIRED_SOURCES,
    SOURCE_COMPLETE,
    SOURCE_FAILED,
    SOURCE_PARTIAL,
    SOURCE_UNKNOWN,
)
from app.research.forward_evidence.isolation import IsolationError, assert_forward_evidence_source_root


@dataclass(frozen=True)
class SourceSnapshot:
    name: str
    status: str
    rows: tuple[dict[str, Any], ...]
    asof_session: date | None = None
    truncated: bool = False
    reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in {SOURCE_COMPLETE, SOURCE_PARTIAL, SOURCE_FAILED, SOURCE_UNKNOWN}:
            raise ValueError(f"invalid source status: {self.status}")


class ForwardEvidenceDataProvider(Protocol):
    def load_source(self, name: str, session_date: date) -> SourceSnapshot:
        """Return one required source for session_date. Must not call a live API."""


class SyntheticDataProvider:
    """In-memory provider for tests. Never touches the network."""

    def __init__(self, snapshots: dict[tuple[str, date], SourceSnapshot]) -> None:
        self._snapshots = dict(snapshots)

    def load_source(self, name: str, session_date: date) -> SourceSnapshot:
        if name not in REQUIRED_SOURCES:
            raise KeyError(name)
        key = (name, session_date)
        if key not in self._snapshots:
            return SourceSnapshot(
                name=name,
                status=SOURCE_FAILED,
                rows=(),
                reason="SYNTHETIC_SOURCE_MISSING",
            )
        return self._snapshots[key]


class FixtureDataProvider:
    """Read pre-copied fixtures from an isolated tmp root. No research-tree reads."""

    def __init__(
        self,
        source_root: Path,
        snapshots: dict[tuple[str, date], SourceSnapshot],
        *,
        repo: Path | None = None,
    ) -> None:
        self.source_root = assert_forward_evidence_source_root(source_root, repo=repo)
        self._snapshots = dict(snapshots)

    def load_source(self, name: str, session_date: date) -> SourceSnapshot:
        if name not in REQUIRED_SOURCES:
            raise KeyError(name)
        key = (name, session_date)
        if key not in self._snapshots:
            return SourceSnapshot(
                name=name,
                status=SOURCE_FAILED,
                rows=(),
                reason="FIXTURE_SOURCE_MISSING",
            )
        return self._snapshots[key]


class ForwardRawBoundProvider(FixtureDataProvider):
    """Read-only provider bound to a vault raw/ directory. No live fetch."""

    def __init__(
        self,
        vault_root: Path,
        snapshots: dict[tuple[str, date], SourceSnapshot],
        *,
        repo: Path | None = None,
    ) -> None:
        raw = Path(vault_root).resolve() / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        super().__init__(raw, snapshots, repo=repo)


def research_root_provider_blocked(source_root: Path, *, repo: Path | None = None) -> None:
    assert_forward_evidence_source_root(source_root, repo=repo)
    raise IsolationError(f"research-root provider must not be constructed: {source_root}")

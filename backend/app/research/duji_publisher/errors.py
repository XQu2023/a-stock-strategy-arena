"""Fail-closed errors for Duji Publisher V0."""
from __future__ import annotations

from typing import Any


class PublisherError(RuntimeError):
    """Base publisher failure."""


class RejectedError(PublisherError):
    """A gate rejected an object. Fail closed."""

    def __init__(self, reason: str, message: str = "", **details: Any) -> None:
        self.reason = reason
        self.details = details
        super().__init__(message or reason)


class SnapshotConflictError(PublisherError):
    """Dated snapshot already exists with a different evidence body."""


class ProductionPublicWriteBlockedError(PublisherError):
    """This phase must not write production public snapshots (V0 or V1)."""

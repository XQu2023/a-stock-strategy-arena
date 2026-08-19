"""Tushare historical coverage audit (Phase 2.1).

Research-only adapter. Reuses DataReadinessGate / HistoricalUniverse / DataView.
Does not replace the production TickFlow data path.
"""
from __future__ import annotations

from app.research.tushare.client import (
    TokenMissingError,
    TushareClient,
    TushareRequestError,
    require_token,
)

__all__ = [
    "TokenMissingError",
    "TushareClient",
    "TushareRequestError",
    "require_token",
]

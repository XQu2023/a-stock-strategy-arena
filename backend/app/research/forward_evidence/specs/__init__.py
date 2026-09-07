"""Frozen diagnostic specs. Identification only. Not exit rules."""

from app.research.forward_evidence.specs.freeze import (
    SpecOverwriteError,
    load_official_spec,
    official_spec_path,
    write_frozen_spec,
)
from app.research.forward_evidence.specs.source_consistency import (
    FreezeSourceMismatch,
    check_source_consistency,
    compute_feature_source_hash,
    source_registry_hash,
    source_registry_row,
    source_registry_row_hash,
)

__all__ = [
    "FreezeSourceMismatch",
    "SpecOverwriteError",
    "check_source_consistency",
    "compute_feature_source_hash",
    "load_official_spec",
    "official_spec_path",
    "source_registry_hash",
    "source_registry_row",
    "source_registry_row_hash",
    "write_frozen_spec",
]

from app.research.duji_strength_evidence_contract_v1.constants import (
    BACKFILL_ALLOWED,
    INCIDENT_STATUS,
    MODULE_ID,
)
from app.research.duji_strength_evidence_contract_v1.errors import StrengthEvidenceError
from app.research.duji_strength_evidence_contract_v1.paths import contract_required

__all__ = [
    "BACKFILL_ALLOWED",
    "INCIDENT_STATUS",
    "MODULE_ID",
    "StrengthEvidenceError",
    "apply_strength_contract",
    "assert_session_contract",
    "contract_required",
    "incident_frozen",
    "load_incident",
]


def __getattr__(name: str):
    if name in {"apply_strength_contract", "assert_session_contract", "incident_frozen", "load_incident"}:
        from app.research.duji_strength_evidence_contract_v1 import contract as _contract

        return getattr(_contract, name)
    raise AttributeError(name)

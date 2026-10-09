"""Unattended Production authentication and release automation. Not a research engine."""

from app.research.duji_unattended_production_auth_v1.auth_preflight import run_auth_preflight
from app.research.duji_unattended_production_auth_v1.constants import MODULE_ID
from app.research.duji_unattended_production_auth_v1.orchestrator import run_unattended_production

__all__ = ["MODULE_ID", "run_auth_preflight", "run_unattended_production"]

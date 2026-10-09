"""DUJI Strength Evidence Contract V1. Ops evidence only. No Strength math."""
from __future__ import annotations

from datetime import date

MODULE_ID = "DUJI_STRENGTH_EVIDENCE_CONTRACT_V1"
CONTRACT_VERSION = "v1"
INCIDENT_ID = "STRENGTH_INCIDENT_20260930"
INCIDENT_STATUS = "OPERATIONALLY_DEGRADED_UNRATED"
INCIDENT_SESSION = date(2026, 9, 30)
BACKFILL_ALLOWED = False
INCIDENT_REASON = "NOT_REPRODUCIBLE_INPUT_STATE_MISSING"
CONTRACT_START_AFTER = date(2026, 9, 30)
STATUS_PASS = "PASS"
STATUS_BLOCKED = "BLOCKED_STRENGTH_EVIDENCE"
STATUS_BLOCKED_REFERENCE = "BLOCKED_STRENGTH_REFERENCE"
FROZEN_PUBLIC_DISPLAY = "暂无"
ELIGIBLE_EVENTS_REL = "data/research/buy_timing_v1/eligible_events_v1.jsonl"
EXPECTED_ELIGIBLE_EVENTS_SHA256 = (
    "d4a49fd8a0a5b9e67b262fdc5e27c849fd4f8da799e85b01a140c86cca637a6b"
)
EVIDENCE_REL = "data/forward_evidence/strength_evidence/v1"
MANIFEST_NAME = "input_manifest.json"
COMPONENTS_NAME = "components.json"
REPLAY_TABLE_NAME = "replay_table.jsonl"
INCIDENT_REL = (
    "backend/app/research/duji_strength_evidence_contract_v1/"
    "strength_incident_20260930.json"
)
COMPONENT_FIELDS = (
    "ret1",
    "ret10",
    "vol_ratio",
    "rank_20",
    "impulse_dd",
    "ret1_pct",
    "ret10_pct",
    "vol_ratio_pct",
    "rank_20_pct",
    "impulse_dd_pct",
)

"""Forward Evidence constants. No live data. No daily runner."""
from __future__ import annotations

from datetime import date

SOURCE_OF_TRUTH = "IMMUTABLE_EVENT_FILES"
INDEX_ROLE = "REBUILDABLE_INDEX_ONLY"
VAULT_ROOT_RELATIVE = "data/forward_evidence"
FORWARD_RAW_RELATIVE = "data/forward_evidence/raw"
RESEARCH_TUSHARE_RELATIVE = "data/research/tushare"
AUTONOMOUS_ROOT_RELATIVE = "data/research/autonomous"
PROTECTED_OOS_RELATIVE = (
    "data/research/tushare/audit/s9_forward_oos_v1.json",
    "data/research/tushare/audit/s9_forward_oos_v1_ledger.json",
    "data/research/tushare/audit/s9_forward_oos_cache_update.json",
)
DISCOVERY_CUTOFF = date(2026, 8, 18)
OLD_OOS_DATES = (date(2026, 8, 19), date(2026, 8, 20), date(2026, 8, 21))
FREEZE_TIMESTAMP = "2026-08-23T14:52:00+00:00"
STATUS_FROZEN_DIAGNOSTIC = "FROZEN_DIAGNOSTIC_NOT_AN_EXIT"
SPEC_D2_10 = "S9-DIAG-D2-10-V1"
SPEC_D2_03 = "S9-DIAG-D2-03-V1"
SPEC_PERF_DAILY = "S9-PERF-DAILY-V1"
SPEC_OUTCOME_D20 = "S9-OUTCOME-D20"
ORIGIN_D2_10 = "FEAT-D2-10"
ORIGIN_D2_03 = "FEAT-D2-03"
EVALUATION_FIRST_SEEN = "FIRST_SEEN"
EVALUATION_LATEST_CORRECTED = "LATEST_CORRECTED"
DEFAULT_EVALUATION_POLICY = EVALUATION_FIRST_SEEN
PARALLEL_EVALUATION_POLICY = EVALUATION_LATEST_CORRECTED
EVENT_TYPES = (
    "SESSION_OPENED",
    "DATA_QUALITY_FAILED",
    "SOURCE_SNAPSHOT_RECORDED",
    "SIGNAL_RECORDED",
    "ENTRY_RECORDED",
    "DIAGNOSTIC_RECORDED",
    "OUTCOME_RECORDED",
    "PERFORMANCE_OBSERVED",
    "REVISION_RECORDED",
    "SESSION_COMMITTED",
)
NATURAL_KEY_FIELDS = (
    "event_type",
    "signal_date",
    "symbol",
    "spec_id",
    "observation_time",
)
VAULT_DIRS = (
    "raw",
    "specs",
    "events",
    "sessions",
    "citations",
    "revisions",
    "integrity",
    "daily_reports",
)
SESSION_UNCOMMITTED = "UNCOMMITTED"
SESSION_ACCEPTED = "ACCEPTED"
EVENT_STAGED = "STAGED"
EVENT_ACCEPTED = "ACCEPTED"
COMMIT_FILENAME = "COMMIT.json"
INDEX_FILENAME = "index.sqlite"
REQUIRED_SOURCES = (
    "trade_cal",
    "stock_basic",
    "daily",
    "adj_factor",
    "daily_basic",
    "stock_st",
    "suspend_d",
)
BLOCKING_SOURCES = (
    "trade_cal",
    "stock_basic",
    "daily",
    "adj_factor",
    "stock_st",
    "suspend_d",
)
# Frozen dependency audit: Practical V1 uses daily.amount / raw close / bars.
# S9 + D2-10/D2-03 use daily OHLC + adj_factor. daily_basic is not required.
NON_BLOCKING_SOURCES = ("daily_basic",)
SOURCE_COMPLETE = "COMPLETE"
SOURCE_PARTIAL = "PARTIAL"
SOURCE_FAILED = "FAILED"
SOURCE_UNKNOWN = "UNKNOWN"
GATE_PASS = "PASS"
GATE_BLOCKED = "BLOCKED"
SESSION_TRADING = "TRADING_SESSION"
SESSION_NON_TRADING = "NON_TRADING_DAY"
SESSION_UNKNOWN_CALENDAR = "UNKNOWN_CALENDAR"
DAILY_PRESENT = "PRESENT"
DAILY_LEGITIMATE_ABSENCE = "LEGITIMATE_ABSENCE"
DAILY_UNKNOWN_ABSENCE = "UNKNOWN_ABSENCE"
ST_STATUS_ST = "ST"
ST_STATUS_NON_ST = "NON_ST"
ST_STATUS_UNKNOWN = "UNKNOWN"
STOCK_ST_ROW_CAP = 1000
SYMBOL_PATTERN = r"^\d{6}\.(SH|SZ|BJ)$"
DAILY_REQUIRED_FIELDS = ("ts_code", "trade_date", "open", "high", "low", "close", "vol", "amount")
ADJ_REQUIRED_FIELDS = ("ts_code", "trade_date", "adj_factor")
UNIVERSE_MODE_MASTER = "MASTER_TABLE_RECONSTRUCTION"
ENTRY_RULE = "D+1_OPEN"
OUTCOME_HORIZON = 20
DIAGNOSTIC_HORIZON = 3
RUN_BLOCKED = "RUN_BLOCKED"
SESSION_INVALIDATED = "SESSION_INVALIDATED"
APPROVED_S9_SPEC_HASH = "96ee738e43886dd79199b15bc6c966022f8ce53b615726d5115d15cfb77c1cb2"
APPROVED_S9_ENGINE_HASH = "89bc43d14d6a89a248a595a9e56909c7c6ca5a147bf6837e29d8d3367fa338bf"
APPROVED_PRACTICAL_SPEC_HASH = "efa828eb47548d1e54919fd8f11cc9c2b3e6b17dfafc20f61cf160cfb1303989"
APPROVED_D2_10_SPEC_HASH = "660ee849403c8ebe303ba4499723fb5bc9932ae1ea7e267f2203ee741c348d7a"
APPROVED_D2_03_SPEC_HASH = "1dcf921c6e0f3918e14559cbe55a4e00cf7108c4d499a1d21cec42bbd56bbfee"

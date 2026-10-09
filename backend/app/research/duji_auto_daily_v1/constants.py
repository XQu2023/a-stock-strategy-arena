"""DUJI auto-daily identities. WHEN-to-invoke only."""

from __future__ import annotations

MODULE_ID = "DUJI_AUTO_DAILY_V1"
LAUNCHD_LABEL = "co.uk.dujee.daily"
TARGET_HOUR = 16
TARGET_MINUTE = 30
SHANGHAI_TZ = "Asia/Shanghai"
LONDON_TZ = "Europe/London"
AUTO_RETRY = False
STALE_LOCK_SECONDS = 4 * 60 * 60
COMMAND_NAME = "duji-daily"
STATUS_COMMAND = "duji-daily-status"
OFFICIAL_LAUNCHER = "/Users/user/.local/bin/duji-daily"

LOCK_REL = "tmp/audit/duji_daily_execution.lock"
STATE_REL = "tmp/audit/duji_auto_daily"
MARKERS_REL = "tmp/audit/duji_auto_daily/markers"
LOG_REL = "logs/duji_auto_daily"
PLIST_NAME = "co.uk.dujee.daily.plist"

KIND_SUCCESS = "SUCCESS"
KIND_CLOSED = "COMPLETED_CLOSED"
KIND_FAILED = "FAILED"

SUCCESS_STATUSES = frozenset({"PRODUCTION_PASS", "DRY_RUN_OK"})
CLOSED_STATUSES = frozenset({"MARKET_CLOSED"})

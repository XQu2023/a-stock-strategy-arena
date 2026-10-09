"""Asia/Shanghai business clock. London is display-only."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from app.research.duji_auto_daily_v1.constants import (
    LONDON_TZ,
    SHANGHAI_TZ,
    TARGET_HOUR,
    TARGET_MINUTE,
)


@dataclass(frozen=True)
class ClockSnapshot:
    utc: datetime
    shanghai: datetime
    london: datetime
    shanghai_date: str
    shanghai_hhmm: str
    london_hhmm: str
    london_tzname: str
    window_reached: bool


def snapshot(now: datetime | None = None) -> ClockSnapshot:
    utc = now.astimezone(ZoneInfo("UTC")) if now is not None else datetime.now(ZoneInfo("UTC"))
    shanghai = utc.astimezone(ZoneInfo(SHANGHAI_TZ))
    london = utc.astimezone(ZoneInfo(LONDON_TZ))
    reached = (shanghai.hour, shanghai.minute, shanghai.second) >= (TARGET_HOUR, TARGET_MINUTE, 0)
    return ClockSnapshot(
        utc=utc,
        shanghai=shanghai,
        london=london,
        shanghai_date=shanghai.date().isoformat(),
        shanghai_hhmm=shanghai.strftime("%H:%M"),
        london_hhmm=london.strftime("%H:%M"),
        london_tzname=str(london.tzname() or ""),
        window_reached=reached,
    )

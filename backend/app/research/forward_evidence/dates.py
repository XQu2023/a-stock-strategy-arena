"""Date / symbol helpers. No weekday inference."""
from __future__ import annotations

import re
from datetime import date, datetime

from app.research.forward_evidence.constants import SYMBOL_PATTERN

_SYMBOL_RE = re.compile(SYMBOL_PATTERN)


def parse_ymd(value: object) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip().replace("-", "")
    if len(text) != 8 or not text.isdigit():
        return None
    return date(int(text[0:4]), int(text[4:6]), int(text[6:8]))


def yyyymmdd(day: date) -> str:
    return day.strftime("%Y%m%d")


def is_open_flag(value: object) -> bool | None:
    if value in {1, "1", True}:
        return True
    if value in {0, "0", False}:
        return False
    return None


def is_valid_symbol(symbol: object) -> bool:
    return bool(_SYMBOL_RE.match(str(symbol or "").strip()))

"""D+20 retrospective outcome. EARLY/LATE never enter D+3 predictors."""
from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np

from app.research.autonomous.day2_engine import label_mask, peak_day
from app.research.autonomous.day2_registry import LABEL
from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.constants import OUTCOME_HORIZON
from app.research.forward_evidence.market_view import TemporaryScoringView


def compute_d20_outcome(
    *,
    symbol: str,
    signal_date: date,
    entry_open: float,
    calendar: TradingCalendar,
    view: TemporaryScoringView,
) -> dict[str, Any] | None:
    path_days: list[date] = []
    for n in range(1, OUTCOME_HORIZON + 1):
        day = calendar.offset(signal_date, n)
        if day is None:
            return None
        path_days.append(day)
    close20 = view.adj_px(symbol, path_days[-1], "close")
    if close20 is None or not np.isfinite(entry_open) or entry_open == 0:
        return None
    high_ret = np.full((1, OUTCOME_HORIZON), np.nan)
    mfe = np.full((1, OUTCOME_HORIZON), np.nan)
    running = -np.inf
    for i, day in enumerate(path_days):
        hi = view.adj_px(symbol, day, "high")
        if hi is None or not np.isfinite(hi):
            continue
        high_ret[0, i] = hi / entry_open - 1.0
        running = max(running, high_ret[0, i])
        mfe[0, i] = running
    d20 = np.array([close20 / entry_open - 1.0])
    pack = {
        "d20": d20,
        "mfe": mfe,
        "entry": np.array([entry_open]),
        "high_ret": high_ret,
    }
    labels = label_mask(pack)
    peak = int(labels["peaks"][0])
    meaningful = bool(labels["meaningful"][0])
    early = bool(labels["early"][0])
    late = bool(labels["late"][0])
    label = None
    if meaningful and early:
        label = "EARLY"
    elif meaningful and late:
        label = "LATE"
    return {
        "d20_return": float(d20[0]),
        "peak_day": peak,
        "mfe20": None if not np.isfinite(mfe[0, -1]) else float(mfe[0, -1]),
        "meaningful_mfe": meaningful,
        "mfe_threshold": float(LABEL["mfe_threshold"]),
        "early_max_day": int(LABEL["peak_day_max_early"]),
        "retrospective_label": label,
        "label_is_retrospective": True,
        "used_as_d3_predictor": False,
        "path_highs": [None if not np.isfinite(v) else float(v) for v in high_ret[0]],
    }


# peak_day imported so tests can prove diagnostics do not call it.
_ = peak_day

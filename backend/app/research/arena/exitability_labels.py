"""Frozen exitability outcome labels. Future data may enter Y only."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.research.arena.exitability_spec import (
    HORIZONS,
    PRIMARY_HORIZON,
    REASON_DATA_UNKNOWN,
    REASON_DELISTING,
    REASON_LIFECYCLE,
    REASON_LIMIT_DOWN,
    REASON_ST,
    REASON_SUSPENSION,
    REASON_TRADABLE,
    label_from_blocked,
)

CAUSE_NAME = {
    REASON_LIMIT_DOWN: "LIMIT_DOWN",
    REASON_SUSPENSION: "SUSPENSION",
    REASON_ST: "ST",
    REASON_DELISTING: "DELISTING_PROCESS",
    REASON_LIFECYCLE: "LIFECYCLE",
    REASON_DATA_UNKNOWN: "DATA_UNKNOWN",
}


@dataclass
class OpportunityLabels:
    blocked: dict[int, np.ndarray]
    longest: dict[int, np.ndarray]
    tradable: dict[int, np.ndarray]
    suspend_sessions: dict[int, np.ndarray]
    limit_down_sessions: dict[int, np.ndarray]
    available: dict[int, np.ndarray]
    unresolved: np.ndarray
    label: np.ndarray
    root_cause: np.ndarray
    first_block_offset: np.ndarray
    first_tradable_after_block: np.ndarray
    fwd_ret20: np.ndarray
    fwd_ret60: np.ndarray


def _longest_run(mask: np.ndarray) -> int:
    if mask.size == 0 or not mask.any():
        return 0
    padded = np.concatenate([[False], mask, [False]])
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return int((ends - starts).max())


def label_opportunities(
    *,
    signal_i: np.ndarray,
    asset_j: np.ndarray,
    sell_codes: np.ndarray,
    adj_close: np.ndarray,
    primary_horizon: int = PRIMARY_HORIZON,
) -> OpportunityLabels:
    n = signal_i.size
    n_days = sell_codes.shape[0]
    blocked = {h: np.zeros(n, dtype=np.int16) for h in HORIZONS}
    longest = {h: np.zeros(n, dtype=np.int16) for h in HORIZONS}
    tradable = {h: np.zeros(n, dtype=np.int16) for h in HORIZONS}
    suspend = {h: np.zeros(n, dtype=np.int16) for h in HORIZONS}
    limit_down = {h: np.zeros(n, dtype=np.int16) for h in HORIZONS}
    available = {h: np.zeros(n, dtype=np.int16) for h in HORIZONS}
    unresolved = np.zeros(n, dtype=bool)
    labels = np.empty(n, dtype=object)
    causes = np.empty(n, dtype=object)
    first_block = np.full(n, -1, dtype=np.int16)
    first_tradable = np.full(n, -1, dtype=np.int16)
    fwd20 = np.full(n, np.nan, dtype=np.float64)
    fwd60 = np.full(n, np.nan, dtype=np.float64)
    max_h = max(HORIZONS)
    for k in range(n):
        if k and k % 200000 == 0:
            print(f"labels {k}/{n}", flush=True)
        entry = int(signal_i[k]) + 1
        j = int(asset_j[k])
        start = entry + 1
        if start >= n_days:
            unresolved[k] = True
            labels[k] = "L4"
            causes[k] = "NONE"
            continue
        stop = min(n_days, start + max_h)
        window = sell_codes[start:stop, j]
        is_block = window != REASON_TRADABLE
        is_trade = ~is_block
        if is_block.any():
            first_block[k] = int(np.flatnonzero(is_block)[0] + 1)
            after = np.flatnonzero(is_trade & (np.arange(is_trade.size) > np.flatnonzero(is_block)[0]))
            if after.size:
                first_tradable[k] = int(after[0] + 1)
        for h in HORIZONS:
            sl = window[:h]
            avail = sl.size
            available[h][k] = avail
            blk = sl != REASON_TRADABLE
            blocked[h][k] = int(blk.sum())
            tradable[h][k] = int((~blk).sum())
            longest[h][k] = _longest_run(blk)
            suspend[h][k] = int(np.isin(sl, [REASON_SUSPENSION]).sum())
            limit_down[h][k] = int((sl == REASON_LIMIT_DOWN).sum())
        prim = window[:primary_horizon]
        n_avail = prim.size
        n_trade = int((prim == REASON_TRADABLE).sum())
        n_block = int((prim != REASON_TRADABLE).sum())
        is_unresolved = n_avail < primary_horizon and n_trade == 0
        unresolved[k] = is_unresolved
        labels[k] = label_from_blocked(n_block, unresolved=is_unresolved)
        blocked_codes = prim[prim != REASON_TRADABLE]
        if blocked_codes.size == 0:
            causes[k] = "NONE"
        else:
            classes = {CAUSE_NAME.get(int(c), "DATA_UNKNOWN") for c in np.unique(blocked_codes)}
            causes[k] = next(iter(classes)) if len(classes) == 1 else "MULTIPLE"
        px0 = float(adj_close[entry, j]) if entry < n_days else np.nan
        if np.isfinite(px0) and px0 > 0:
            t20 = entry + 20
            t60 = entry + 60
            if t20 < n_days:
                px = float(adj_close[t20, j])
                if np.isfinite(px) and px > 0:
                    fwd20[k] = px / px0 - 1.0
            if t60 < n_days:
                px = float(adj_close[t60, j])
                if np.isfinite(px) and px > 0:
                    fwd60[k] = px / px0 - 1.0
    return OpportunityLabels(
        blocked=blocked,
        longest=longest,
        tradable=tradable,
        suspend_sessions=suspend,
        limit_down_sessions=limit_down,
        available=available,
        unresolved=unresolved,
        label=labels,
        root_cause=causes,
        first_block_offset=first_block,
        first_tradable_after_block=first_tradable,
        fwd_ret20=fwd20,
        fwd_ret60=fwd60,
    )


def collect_fill_eligible(
    signal: np.ndarray,
    buy_ok: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if signal.shape[0] < 2:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    mask = signal[:-1] & buy_ok[1:]
    rows, cols = np.nonzero(mask)
    return rows.astype(np.int32), cols.astype(np.int32)


# Re-export for tests that construct labels from engine-aligned codes.
__all__ = [
    "CAUSE_NAME",
    "OpportunityLabels",
    "collect_fill_eligible",
    "label_opportunities",
]

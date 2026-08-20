"""Frozen S0-S9 selection masks. Parameters come only from the V1 spec."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.research.arena.selection_features import (
    cross_section_rank,
    drawdown_from_impulse_peak,
    impulse_end_lag,
    impulse_lookback_max,
    lagged_return,
    prior_high_excluding_d,
    random_control_mask,
    rolling_mean,
    rolling_median,
    shift,
)


@dataclass
class SelectionFeatures:
    adj_open: np.ndarray
    adj_high: np.ndarray
    adj_low: np.ndarray
    adj_close: np.ndarray
    volume: np.ndarray
    amount: np.ndarray
    circ_mv: np.ndarray
    eligible: np.ndarray
    ret5: np.ndarray
    ret10: np.ndarray
    ret20: np.ndarray
    ret60: np.ndarray
    ma5: np.ndarray
    vol_ma20: np.ndarray
    amount_med20: np.ndarray
    rank_circ: np.ndarray
    rank_20: np.ndarray
    rank_60: np.ndarray
    high10_prior: np.ndarray
    close60_prior: np.ndarray
    impulse_max10: np.ndarray
    impulse_dd: np.ndarray


def _finite(*arrays: np.ndarray) -> np.ndarray:
    out = np.ones(arrays[0].shape, dtype=bool)
    for arr in arrays:
        out &= np.isfinite(arr)
    return out


def _top_share(rank: np.ndarray, eligible: np.ndarray, share: float) -> np.ndarray:
    return eligible & np.isfinite(rank) & (rank >= 1.0 - share)


def _bottom_share(rank: np.ndarray, eligible: np.ndarray, share: float) -> np.ndarray:
    return eligible & np.isfinite(rank) & (rank <= share)


def _take_top_of_eligible(score: np.ndarray, qualify: np.ndarray, eligible: np.ndarray, share: float) -> np.ndarray:
    out = np.zeros(eligible.shape, dtype=bool)
    for i in range(eligible.shape[0]):
        elig = eligible[i]
        n_elig = int(elig.sum())
        cap = max(1, round(share * n_elig)) if n_elig else 0
        q = np.flatnonzero(qualify[i] & np.isfinite(score[i]))
        if q.size == 0 or cap <= 0:
            continue
        if q.size <= cap:
            out[i, q] = True
            continue
        order = q[np.argsort(-score[i, q], kind="mergesort")]
        out[i, order[:cap]] = True
    return out


def build_engine_masks(feat: SelectionFeatures) -> dict[str, np.ndarray]:
    elig = feat.eligible
    s1 = _bottom_share(feat.rank_circ, elig, 0.10)
    s2_score = 0.6 * feat.rank_20 + 0.4 * feat.rank_60
    s2_ok = elig & _finite(s2_score)
    s2_rank = cross_section_rank(s2_score, s2_ok)
    s2 = _top_share(s2_rank, s2_ok, 0.05)
    s3_q = elig & (feat.rank_circ <= 0.20) & (feat.rank_20 >= 0.80)
    s3_score = 0.55 * feat.rank_20 + 0.45 * (1.0 - feat.rank_circ)
    s3 = _take_top_of_eligible(s3_score, s3_q, elig, 0.05)

    ret5_ok = _finite(feat.ret5)
    s4 = (
        elig
        & (feat.impulse_max10 >= 0.20)
        & (feat.impulse_dd >= -0.25)
        & (feat.impulse_dd <= -0.08)
        & (feat.adj_close > feat.ma5)
        & (feat.ret5 > 0)
        & (feat.adj_close > feat.high10_prior)
        & (feat.ret5 <= 0.18)
        & ret5_ok
        & _finite(feat.impulse_max10, feat.impulse_dd, feat.ma5, feat.high10_prior)
    )
    s5 = s4 & (feat.rank_circ <= 0.20)
    s6 = s4 & (feat.rank_20 >= 0.90)
    s7 = (
        elig
        & (feat.adj_close > feat.close60_prior)
        & (feat.ret20 > 0)
        & _finite(feat.close60_prior, feat.ret20)
    )
    vol_ratio = feat.volume / feat.vol_ma20
    s8 = s7 & (vol_ratio >= 1.5) & (feat.amount > feat.amount_med20) & _finite(vol_ratio, feat.amount_med20)
    prev_close = shift(feat.adj_close, 1)
    s9 = (
        elig
        & (feat.ret5 <= -0.12)
        & (feat.ret20 <= -0.15)
        & (feat.adj_close > feat.adj_open)
        & (feat.adj_close >= prev_close)
        & _finite(feat.ret5, feat.ret20, feat.adj_open, prev_close)
    )
    counts = np.stack([
        s1.sum(axis=1), s2.sum(axis=1), s3.sum(axis=1), s4.sum(axis=1), s5.sum(axis=1),
        s6.sum(axis=1), s7.sum(axis=1), s8.sum(axis=1), s9.sum(axis=1),
    ], axis=1)
    return {
        "S1": s1, "S2": s2, "S3": s3, "S4": s4, "S5": s5,
        "S6": s6, "S7": s7, "S8": s8, "S9": s9,
        "_engine_counts": counts,
    }


def attach_s0(
    masks: dict[str, np.ndarray],
    feat: SelectionFeatures,
    symbols: tuple[str, ...],
    dates,
) -> dict[str, np.ndarray]:
    counts = masks["_engine_counts"]
    s0 = random_control_mask(feat.eligible, counts, symbols, dates)
    out = dict(masks)
    out["S0"] = s0
    return out


def prepare_features(
    *,
    adj_open: np.ndarray,
    adj_high: np.ndarray,
    adj_low: np.ndarray,
    adj_close: np.ndarray,
    volume: np.ndarray,
    amount: np.ndarray,
    circ_mv: np.ndarray,
    eligible: np.ndarray,
) -> SelectionFeatures:
    ret5 = lagged_return(adj_close, 5)
    ret10 = lagged_return(adj_close, 10)
    ret20 = lagged_return(adj_close, 20)
    ret60 = lagged_return(adj_close, 60)
    rank_circ = cross_section_rank(circ_mv, eligible)
    rank_20 = cross_section_rank(ret20, eligible)
    rank_60 = cross_section_rank(ret60, eligible)
    end_lag = impulse_end_lag(ret10, 40)

    return SelectionFeatures(
        adj_open=adj_open,
        adj_high=adj_high,
        adj_low=adj_low,
        adj_close=adj_close,
        volume=volume,
        amount=amount,
        circ_mv=circ_mv,
        eligible=eligible,
        ret5=ret5,
        ret10=ret10,
        ret20=ret20,
        ret60=ret60,
        ma5=rolling_mean(adj_close, 5),
        vol_ma20=rolling_mean(volume, 20),
        amount_med20=rolling_median(amount, 20),
        rank_circ=rank_circ,
        rank_20=rank_20,
        rank_60=rank_60,
        high10_prior=prior_high_excluding_d(adj_high, 10),
        close60_prior=prior_high_excluding_d(adj_close, 60),
        impulse_max10=impulse_lookback_max(ret10, 40),
        impulse_dd=drawdown_from_impulse_peak(adj_close, end_lag),
    )

"""Round-1 frozen signal generators. Parameters come only from FROZEN_SPEC."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.research.arena.data import ArenaMarket
from app.research.arena.features import ArenaFeatures, rolling_max
from app.research.arena.spec import FROZEN_SPEC, STRATEGY_IDS


@dataclass
class StrategySignals:
    strategy_id: str
    entry: np.ndarray
    exit: np.ndarray
    tier: np.ndarray
    strength: np.ndarray
    stop_loss_pct: float | None
    take_profit_pct: float | None
    max_hold_days: int | None


def _shift(values: np.ndarray, lag: int = 1) -> np.ndarray:
    out = np.full_like(values, np.nan, dtype=np.float64)
    if values.dtype == np.bool_:
        out = np.zeros(values.shape, dtype=bool)
        out[lag:] = values[:-lag]
        return out
    out[lag:] = values[:-lag]
    return out


def _finite(values: np.ndarray) -> np.ndarray:
    return np.isfinite(values)


def _delay_present(raw: np.ndarray, present: np.ndarray) -> np.ndarray:
    delayed = np.zeros(raw.shape, dtype=bool)
    for j in range(raw.shape[1]):
        rows = np.flatnonzero(present[:, j])
        if len(rows) <= 1:
            continue
        active = raw[rows[:-1], j]
        delayed[rows[1:][active], j] = True
    return delayed


def _trade_mask(market: ArenaMarket) -> np.ndarray:
    mask = np.zeros(market.present.shape, dtype=bool)
    mask[market.trade_start_index :] = True
    return mask & market.present & market.eligible


def _tier_from_ranks(
    base: np.ndarray,
    medium: np.ndarray,
    high: np.ndarray,
) -> np.ndarray:
    tier = np.zeros(base.shape, dtype=np.float64)
    tier[base] = 0.20
    tier[base & medium] = 0.30
    tier[base & medium & high] = 0.50
    return tier


def _s1(market: ArenaMarket, feat: ArenaFeatures, mask: np.ndarray) -> StrategySignals:
    cfg = FROZEN_SPEC["strategies"]["S1"]
    entry_cfg = cfg["entry"]
    impulse = (
        (feat.ret_1d >= entry_cfg["impulse_1d_min"])
        | (feat.ret_10d >= entry_cfg["impulse_10d_min"])
    ) & _finite(feat.ret_1d)
    look = int(entry_cfg["impulse_lookback"])
    impulse_f = np.where(market.present, impulse.astype(np.float64), np.nan)
    had_impulse = _shift(rolling_max(impulse_f, look)) >= 1.0
    prior_high = _shift(feat.high_10d)
    contraction = (
        _finite(feat.atr5)
        & _finite(feat.atr15)
        & (feat.atr5 <= entry_cfg["atr_fast_vs_slow_max"] * feat.atr15)
        & (feat.ret_5d >= entry_cfg["ret_5d_min"])
        & (feat.ret_5d <= entry_cfg["ret_5d_max"])
        & (feat.adj_close > feat.ma20)
    )
    breakout = (
        (feat.adj_close >= prior_high)
        & (feat.volume_ratio >= entry_cfg["breakout_volume_ratio"])
        & (market.amount >= entry_cfg["min_amount"])
    )
    base = mask & had_impulse & contraction & breakout
    medium = feat.rs20_rank >= 0.70
    high = (feat.rs20_rank >= 0.85) & (feat.volume_ratio >= 1.5)
    exit_sig = feat.adj_close < feat.ma20
    return StrategySignals(
        "S1",
        base,
        exit_sig,
        _tier_from_ranks(base, medium, high),
        np.where(_finite(feat.rs20_rank), feat.rs20_rank, -1.0),
        cfg["exit"]["stop_loss_pct"],
        None,
        cfg["exit"]["max_hold_days"],
    )


def _s2(market: ArenaMarket, feat: ArenaFeatures, mask: np.ndarray) -> StrategySignals:
    cfg = FROZEN_SPEC["strategies"]["S2"]
    entry_cfg = cfg["entry"]
    regime_ok = feat.universe_median_ret20 >= 0.0
    setup = (
        mask
        & (feat.rs20_rank >= entry_cfg["rs20_rank_min"])
        & (feat.rs60_rank >= entry_cfg["rs60_rank_min"])
        & (feat.adj_close > feat.ma20)
        & (feat.ma20 > feat.ma60)
        & (market.amount >= entry_cfg["min_amount"])
        & regime_ok[:, None]
    )
    medium = (feat.rs20_rank >= 0.95) & (feat.rs60_rank >= 0.85)
    high = (feat.rs20_rank >= 0.97) & (feat.rs60_rank >= 0.90)
    exit_sig = (feat.rs20_rank < cfg["exit"]["rs20_rank_below"]) | (feat.adj_close < feat.ma20)
    return StrategySignals(
        "S2",
        setup,
        exit_sig,
        _tier_from_ranks(setup, medium, high),
        np.where(_finite(feat.rs20_rank), feat.rs20_rank, -1.0),
        cfg["exit"]["stop_loss_pct"],
        None,
        cfg["exit"]["max_hold_days"],
    )


def _s3(market: ArenaMarket, feat: ArenaFeatures, mask: np.ndarray) -> StrategySignals:
    cfg = FROZEN_SPEC["strategies"]["S3"]
    entry_cfg = cfg["entry"]
    prior_limit = _shift(feat.ordinary_limit_up)
    prev_close = _shift(market.close)
    prev_high = _shift(market.high)
    prev_amount = _shift(market.amount)
    hold = market.close >= prev_close * entry_cfg["hold_vs_event_close_min"]
    setup = (
        mask
        & prior_limit
        & ~feat.ordinary_limit_up
        & hold
        & (market.amount >= entry_cfg["min_amount"])
    )
    medium = prev_amount >= 50000
    high = medium & (market.close > prev_high)
    exit_sig = market.close < prev_close
    return StrategySignals(
        "S3",
        setup,
        exit_sig,
        _tier_from_ranks(setup, medium, high),
        np.where(_finite(prev_amount), prev_amount, -1.0),
        cfg["exit"]["stop_loss_pct"],
        None,
        cfg["exit"]["max_hold_days"],
    )


def _s4(market: ArenaMarket, feat: ArenaFeatures, mask: np.ndarray) -> StrategySignals:
    cfg = FROZEN_SPEC["strategies"]["S4"]
    entry_cfg = cfg["entry"]
    pullback = 1.0 - feat.adj_close / feat.high_20d
    setup = (
        mask
        & (feat.ret_60d >= entry_cfg["prior_60d_return_min"])
        & (pullback >= entry_cfg["pullback_from_20d_high_min"])
        & (pullback <= entry_cfg["pullback_from_20d_high_max"])
        & (feat.adj_close > feat.ma60)
        & (feat.adj_close > feat.ma20)
        & (market.amount >= entry_cfg["min_amount"])
    )
    medium = feat.rs60_rank >= 0.70
    high = (pullback >= 0.10) & (pullback <= 0.18) & (feat.rs60_rank >= 0.85)
    exit_sig = feat.adj_close < feat.ma60
    return StrategySignals(
        "S4",
        setup,
        exit_sig,
        _tier_from_ranks(setup, medium, high),
        np.where(_finite(feat.rs60_rank), feat.rs60_rank, -1.0),
        cfg["exit"]["stop_loss_pct"],
        None,
        cfg["exit"]["max_hold_days"],
    )


def _s5(market: ArenaMarket, feat: ArenaFeatures, mask: np.ndarray) -> StrategySignals:
    cfg = FROZEN_SPEC["strategies"]["S5"]
    entry_cfg = cfg["entry"]
    panic = (feat.ret_1d <= entry_cfg["panic_1d_max"]) | (feat.ret_3d <= entry_cfg["panic_3d_max"])
    prior_panic = _shift(panic)
    panic_low = _shift(feat.adj_low)
    reversal = (
        (feat.adj_close > feat.adj_open)
        & (feat.adj_close > _shift(feat.adj_close))
        & (feat.volume_ratio >= entry_cfg["reversal_volume_ratio"])
    )
    setup = (
        mask
        & prior_panic
        & reversal
        & (feat.ret_60d >= entry_cfg["prior_60d_return_min"])
        & (feat.adj_close >= feat.ma60 * entry_cfg["close_vs_ma60_floor"])
        & (market.amount >= entry_cfg["min_amount"])
    )
    medium = feat.ret_60d >= 0.10
    high = medium & (market.amount >= 30000) & (feat.adj_close > feat.ma20)
    exit_sig = feat.adj_close < panic_low
    depth = np.where(_finite(feat.ret_1d), -feat.ret_1d, -1.0)
    return StrategySignals(
        "S5",
        setup,
        exit_sig,
        _tier_from_ranks(setup, medium, high),
        _shift(depth),
        cfg["exit"]["stop_loss_pct"],
        cfg["exit"]["take_profit_pct"],
        cfg["exit"]["max_hold_days"],
    )


def _s6(market: ArenaMarket, feat: ArenaFeatures, mask: np.ndarray) -> StrategySignals:
    cfg = FROZEN_SPEC["strategies"]["S6"]
    entry_cfg = cfg["entry"]
    regime_ok = feat.universe_median_ret20 >= -0.03
    compression = feat.range_10d / feat.adj_close <= entry_cfg["compression_range_pct_max"]
    breakout = feat.adj_close >= feat.high_20d
    setup = (
        mask
        & (feat.ret_60d >= entry_cfg["prior_60d_return_min"])
        & (feat.adj_close > feat.ma60)
        & (feat.ma20 > feat.ma60)
        & compression
        & breakout
        & (feat.volume_ratio >= entry_cfg["volume_ratio_min"])
        & (market.amount >= entry_cfg["min_amount"])
        & regime_ok[:, None]
    )
    medium = feat.rs20_rank >= 0.80
    high = (feat.rs20_rank >= 0.90) & (feat.volume_ratio >= 2.0)
    exit_sig = feat.adj_close < feat.ma20
    return StrategySignals(
        "S6",
        setup,
        exit_sig,
        _tier_from_ranks(setup, medium, high),
        np.where(_finite(feat.rs20_rank), feat.rs20_rank, -1.0),
        cfg["exit"]["stop_loss_pct"],
        None,
        cfg["exit"]["max_hold_days"],
    )


_BUILDERS = {
    "S1": _s1,
    "S2": _s2,
    "S3": _s3,
    "S4": _s4,
    "S5": _s5,
    "S6": _s6,
}


def build_strategy_signals(market: ArenaMarket, feat: ArenaFeatures) -> dict[str, StrategySignals]:
    mask = _trade_mask(market)
    out: dict[str, StrategySignals] = {}
    for sid in STRATEGY_IDS:
        raw = _BUILDERS[sid](market, feat, mask)
        delayed_entry = _delay_present(raw.entry, market.present)
        delayed_exit = _delay_present(raw.exit, market.present)
        delayed_tier = np.zeros_like(raw.tier)
        delayed_strength = np.full_like(raw.strength, -1.0)
        for j in range(raw.tier.shape[1]):
            rows = np.flatnonzero(market.present[:, j])
            if len(rows) <= 1:
                continue
            delayed_tier[rows[1:], j] = raw.tier[rows[:-1], j]
            delayed_strength[rows[1:], j] = raw.strength[rows[:-1], j]
        delayed_tier[~delayed_entry] = 0.0
        out[sid] = StrategySignals(
            sid,
            delayed_entry,
            delayed_exit,
            delayed_tier,
            delayed_strength,
            raw.stop_loss_pct,
            raw.take_profit_pct,
            raw.max_hold_days,
        )
    return out

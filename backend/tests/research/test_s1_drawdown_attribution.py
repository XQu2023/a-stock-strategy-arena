"""Phase 3.8.2 drawdown attribution tests. Synthetic only. No 5886 scan."""
from __future__ import annotations

from inspect import getsource

from app.research.arena.s1_drawdown_attribution import (
    accounting_split,
    episode_from_curve,
    window_speed,
)
from app.research.arena.s1_drawdown_attribution_spec import (
    FROZEN_CLASSIFICATION,
    IDENTITY_MDD,
    REQUIRED_HEAD,
    SOURCE_PRIORITY,
    classify_drawdown_source,
    require_valid_spec,
)
from app.research.arena.trading_portfolio_v2 import simulate_portfolio_v2
from app.research.arena.trading_spec_v2 import structure_config


def test_spec_freezes_classification_d_and_source_priority():
    spec = require_valid_spec()
    assert spec["frozen_classification"] == FROZEN_CLASSIFICATION == "D"
    assert spec["classification_d_frozen"] is True
    assert spec["required_head"] == REQUIRED_HEAD
    assert tuple(spec["source_priority"]) == SOURCE_PRIORITY
    assert spec["not_trading_arena_v3"] is True
    assert spec["identity_mdd"]["G1"] == IDENTITY_MDD["G1"]
    assert spec["identity_mdd"]["G2"] == IDENTITY_MDD["G2"]


def test_classify_source_priority_without_looking_at_arena_nav():
    spec = require_valid_spec()
    assert classify_drawdown_source(
        spec, residual_in_tradable=True, blocked_mark_share=0.9,
        single_name_share=0.9, top5_share=0.9, drop_20d_share=0.9, duration_sessions=200,
    ) == "RESIDUAL_LEAK"
    assert classify_drawdown_source(
        spec, residual_in_tradable=False, blocked_mark_share=0.35,
        single_name_share=0.1, top5_share=0.1, drop_20d_share=0.1, duration_sessions=200,
    ) == "BLOCKED_EXIT"
    assert classify_drawdown_source(
        spec, residual_in_tradable=False, blocked_mark_share=0.0,
        single_name_share=0.45, top5_share=0.6, drop_20d_share=0.8, duration_sessions=200,
    ) == "SINGLE_NAME"
    assert classify_drawdown_source(
        spec, residual_in_tradable=False, blocked_mark_share=0.0,
        single_name_share=0.10, top5_share=0.55, drop_20d_share=0.8, duration_sessions=200,
    ) == "CONCENTRATED_BOOK"
    assert classify_drawdown_source(
        spec, residual_in_tradable=False, blocked_mark_share=0.0,
        single_name_share=0.10, top5_share=0.20, drop_20d_share=0.75, duration_sessions=40,
    ) == "FAST_CRASH"
    assert classify_drawdown_source(
        spec, residual_in_tradable=False, blocked_mark_share=0.0,
        single_name_share=0.10, top5_share=0.20, drop_20d_share=0.25, duration_sessions=80,
    ) == "SLOW_BLEED"
    assert classify_drawdown_source(
        spec, residual_in_tradable=False, blocked_mark_share=0.0,
        single_name_share=0.10, top5_share=0.20, drop_20d_share=0.55, duration_sessions=80,
    ) == "MIXED"


def test_episode_peak_trough_and_accounting_split():
    curve = [
        {"date": "2022-01-03", "tradable_nav": 100.0, "cash": 40.0, "tradable_mark_value": 60.0},
        {"date": "2022-01-04", "tradable_nav": 120.0, "cash": 40.0, "tradable_mark_value": 80.0},
        {"date": "2022-01-05", "tradable_nav": 90.0, "cash": 40.0, "tradable_mark_value": 50.0},
        {"date": "2022-01-06", "tradable_nav": 60.0, "cash": 30.0, "tradable_mark_value": 30.0},
        {"date": "2022-01-07", "tradable_nav": 80.0, "cash": 30.0, "tradable_mark_value": 50.0},
    ]
    episode = episode_from_curve(curve)
    assert episode["peak_date"] == "2022-01-04"
    assert episode["trough_date"] == "2022-01-06"
    assert abs(episode["mdd"] - 0.5) < 1e-12
    assert episode["nav_drop"] == 60.0
    assert episode["duration_sessions"] == 2
    assert episode["recovery_date"] is None
    split = accounting_split(curve[1], curve[3])
    assert abs(split["nav_delta"] - (split["cash_delta"] + split["mark_delta"])) < 1e-12
    assert split["residual_in_tradable"] is False
    speed = window_speed(curve, episode)
    assert speed["max_1d_drop"] == 30.0
    assert abs(speed["max_20d_share_of_mdd"] - 1.0) < 1e-12


def test_strategy_and_accounting_untouched():
    cfg = structure_config("S1-A")
    assert cfg["priority"] == "smallest_first"
    assert abs(float(cfg["tier"]) - 0.05) < 1e-12
    text = getsource(simulate_portfolio_v2)
    assert "equity_before = cash + _tradable_market_value()" in text
    assert "len(positions) >= max_positions" not in text

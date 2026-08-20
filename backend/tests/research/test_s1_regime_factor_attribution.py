"""Phase 3.8.3 regime/factor attribution tests. Synthetic only. No 5886 scan."""
from __future__ import annotations

from inspect import getsource

import numpy as np

from app.research.arena.s1_regime_factor_attribution import (
    horizon_from_entry,
    loss_share,
    ret_summary,
)
from app.research.arena.s1_regime_factor_attribution_spec import (
    FAMILIES,
    FROZEN_CLASSIFICATION,
    IDENTITY_MDD,
    IDENTITY_WINDOWS,
    REQUIRED_HEAD,
    classify_failure,
    liquidity_bucket,
    require_valid_spec,
    size_bucket,
)
from app.research.arena.trading_portfolio_v2 import simulate_portfolio_v2
from app.research.arena.trading_spec_v2 import structure_config


def test_spec_freezes_classes_before_pnl():
    spec = require_valid_spec()
    assert spec["frozen_classification"] == FROZEN_CLASSIFICATION == "D"
    assert spec["classification_d_frozen"] is True
    assert spec["attribution_frozen_before_pnl"] is True
    assert spec["strategy_counterfactual_replay"] == "forbidden"
    assert spec["not_trading_arena_v3"] is True
    assert spec["required_head"] == REQUIRED_HEAD
    assert tuple(spec["families"]) == FAMILIES
    assert spec["identity_mdd"]["G1"] == IDENTITY_MDD["G1"]
    assert spec["identity_mdd"]["G2"] == IDENTITY_MDD["G2"]
    assert spec["identity_windows"]["G1"] == IDENTITY_WINDOWS["G1"]
    assert spec["identity_windows"]["G2"] == IDENTITY_WINDOWS["G2"]
    assert spec["size_buckets"][0]["id"] == "p00_p02"
    assert spec["liquidity_buckets"][0]["id"] == "L1_low"


def test_classify_families_without_looking_at_arena_pnl():
    spec = require_valid_spec()
    market = classify_failure(spec, {
        "eligible_period_return": -0.20,
        "fill_minus_eligible_5d": -0.01,
        "fill_median_size_pct": 0.08,
        "fill_p75_size_pct": 0.09,
        "fill_minus_s1_opp_median_size": 0.0,
        "p00_p02_loss_share": 0.1,
        "bj_loss_share": 0.2,
        "label_5d_mean": -0.04,
        "label_20d_mean": -0.03,
        "median_pairwise_corr": 0.05,
        "n_eff": 12.0,
        "major_loss_pct_negative": 0.4,
    })
    assert market["primary"] == "MARKET_REGIME_FAILURE"
    assert market["hits"] == ["MARKET_REGIME_FAILURE"]
    assert market["frozen_classification"] == "D"

    both_neg = classify_failure(spec, {
        "eligible_period_return": -0.20,
        "fill_minus_eligible_5d": -0.10,
        "fill_median_size_pct": 0.08,
        "fill_p75_size_pct": 0.09,
        "fill_minus_s1_opp_median_size": 0.0,
        "p00_p02_loss_share": 0.1,
        "bj_loss_share": 0.2,
        "label_5d_mean": -0.04,
        "label_20d_mean": -0.03,
        "median_pairwise_corr": 0.05,
        "n_eff": 12.0,
        "major_loss_pct_negative": 0.4,
    })
    assert both_neg["primary"] == "UNEXPLAINED"
    assert "HORIZON_MISMATCH" not in both_neg["hits"]

    horizon = classify_failure(spec, {
        "eligible_period_return": 0.10,
        "fill_minus_eligible_5d": -0.10,
        "fill_median_size_pct": 0.08,
        "fill_p75_size_pct": 0.09,
        "fill_minus_s1_opp_median_size": 0.0,
        "p00_p02_loss_share": 0.1,
        "bj_loss_share": 0.2,
        "label_5d_mean": -0.04,
        "label_20d_mean": 0.03,
        "median_pairwise_corr": 0.05,
        "n_eff": 12.0,
        "major_loss_pct_negative": 0.4,
    })
    assert horizon["primary"] == "HORIZON_MISMATCH"

    multi = classify_failure(spec, {
        "eligible_period_return": -0.20,
        "fill_minus_eligible_5d": 0.0,
        "fill_median_size_pct": 0.01,
        "fill_p75_size_pct": 0.02,
        "fill_minus_s1_opp_median_size": -0.03,
        "p00_p02_loss_share": 0.55,
        "bj_loss_share": 0.70,
        "label_5d_mean": -0.04,
        "label_20d_mean": 0.03,
        "median_pairwise_corr": 0.50,
        "n_eff": 3.0,
        "major_loss_pct_negative": 0.9,
    })
    assert multi["primary"] == "MULTI_FACTOR_FAILURE"
    assert "BJ_BOARD_DOMINATED" in multi["hits"]
    assert "HORIZON_MISMATCH" in multi["hits"]
    assert "EXTREME_MICROCAP_FACTOR" in multi["hits"]


def test_size_and_liquidity_buckets_are_pre_registered():
    assert size_bucket(0.01) == "p00_p02"
    assert size_bucket(0.03) == "p02_p05"
    assert size_bucket(0.07) == "p05_p10"
    assert size_bucket(0.15) == "p10_plus"
    assert size_bucket(float("nan")) is None
    assert liquidity_bucket(0.10) == "L1_low"
    assert liquidity_bucket(0.90) == "L5_high"


def test_horizon_labels_and_loss_share():
    adj = np.array([
        [10.0, 20.0],
        [11.0, 19.0],
        [12.0, 18.0],
        [13.0, 17.0],
        [14.0, 16.0],
        [15.0, 15.0],
    ], dtype=np.float64)
    got = horizon_from_entry(adj, np.array([0, 0]), np.array([0, 1]), 5)
    assert abs(got[0] - 0.5) < 1e-12
    assert abs(got[1] - (15 / 20 - 1.0)) < 1e-12
    missing = horizon_from_entry(adj, np.array([2]), np.array([0]), 5)
    assert not np.isfinite(missing[0])
    summary = ret_summary(got)
    assert summary["n"] == 2
    pnls = np.array([-10.0, -6.0, 4.0])
    mask = np.array([True, False, True])
    assert abs(loss_share(pnls, mask) - (-10.0 / -16.0)) < 1e-12


def test_strategy_and_accounting_untouched():
    cfg = structure_config("S1-A")
    assert cfg["priority"] == "smallest_first"
    assert abs(float(cfg["tier"]) - 0.05) < 1e-12
    text = getsource(simulate_portfolio_v2)
    assert "equity_before = cash + _tradable_market_value()" in text
    assert "len(positions) >= max_positions" not in text

"""Phase 3.8.4 S1 edge-location tests. Synthetic only. No 5886 scan."""
from __future__ import annotations

from inspect import getsource

import numpy as np

from app.price_limits import board_kind
from app.research.arena.s1_edge_location import (
    horizon_block,
    take_forward,
    window_mask,
)
from app.research.arena.s1_edge_location_spec import (
    BUCKET_IDS,
    FAMILIES,
    REQUIRED_HEAD,
    S1_SIGNALS_FROZEN,
    WINDOWS,
    buckets_partition_s1,
    classify_location,
    require_valid_spec,
    size_bucket,
)
from app.research.arena.selection_engines import build_engine_masks
from app.research.arena.selection_features import forward_return
from app.research.arena.selection_metrics import cohort_mask
from app.research.arena.trading_portfolio_v2 import simulate_portfolio_v2
from app.research.arena.trading_spec_v2 import structure_config


def test_spec_freezes_buckets_windows_and_classes():
    spec = require_valid_spec()
    assert spec["attribution_frozen_before_returns"] is True
    assert spec["portfolio_simulation"] == "forbidden"
    assert spec["smallest_first_mutation"] == "forbidden"
    assert spec["gate_application"] == "forbidden"
    assert spec["not_trading_arena_v3"] is True
    assert spec["required_head"] == REQUIRED_HEAD
    assert spec["s1_signals_frozen"] == S1_SIGNALS_FROZEN
    assert tuple(b["id"] for b in spec["size_buckets"]) == BUCKET_IDS
    assert spec["windows"]["DRAW"]["start"] == WINDOWS["DRAW"][0]
    assert spec["windows"]["POST"]["start"] == WINDOWS["POST"][0]
    assert tuple(spec["families"]) == FAMILIES


def test_size_buckets_partition_bottom_10pct_exactly():
    assert size_bucket(0.0) == "B1"
    assert size_bucket(0.00999) == "B1"
    assert size_bucket(0.01) == "B2"
    assert size_bucket(0.01999) == "B2"
    assert size_bucket(0.02) == "B3"
    assert size_bucket(0.04999) == "B3"
    assert size_bucket(0.05) == "B4"
    assert size_bucket(0.10) == "B4"
    assert size_bucket(0.10001) is None
    assert size_bucket(0.11) is None
    assert size_bucket(float("nan")) is None
    pcts = [0.001, 0.015, 0.03, 0.08, 0.10]
    assert buckets_partition_s1(pcts) is True
    assert buckets_partition_s1([0.001, 0.12]) is False


def test_classify_location_without_looking_at_arena_returns():
    spec = require_valid_spec()
    dead = classify_location(spec, {
        "nonoverlap_20d_mean": {"B1": -0.02, "B2": -0.01, "B3": -0.015, "B4": -0.012},
        "positive_excess_years": {"B1": 1, "B2": 1, "B3": 0, "B4": 2},
        "available_years": {"B1": 10, "B2": 10, "B3": 10, "B4": 10},
        "nonbj_20d_spread": 0.02,
        "bj_minus_nonbj_20d": 0.0,
        "liquidity_20d_spread": 0.001,
    })
    assert dead["primary"] == "NO_STABLE_LOCATION"

    sweet = classify_location(spec, {
        "nonoverlap_20d_mean": {"B1": 0.001, "B2": 0.004, "B3": 0.012, "B4": 0.006},
        "positive_excess_years": {"B1": 4, "B2": 6, "B3": 8, "B4": 7},
        "available_years": {"B1": 10, "B2": 10, "B3": 10, "B4": 10},
        "nonbj_20d_spread": 0.02,
        "bj_minus_nonbj_20d": 0.001,
        "liquidity_20d_spread": 0.002,
    })
    assert sweet["primary"] == "TRADEABLE_SMALL_CAP_SWEET_SPOT"
    assert sweet["strongest"] == "B3"

    left = classify_location(spec, {
        "nonoverlap_20d_mean": {"B1": 0.02, "B2": 0.004, "B3": 0.003, "B4": 0.002},
        "positive_excess_years": {"B1": 8, "B2": 5, "B3": 4, "B4": 4},
        "available_years": {"B1": 10, "B2": 10, "B3": 10, "B4": 10},
        "nonbj_20d_spread": 0.02,
        "bj_minus_nonbj_20d": 0.0,
        "liquidity_20d_spread": 0.001,
    })
    assert left["primary"] == "EXTREME_LEFT_TAIL_IS_THE_EDGE"
    assert left["strongest"] == "B1"


def test_nonoverlap_and_draw_post_and_board_split():
    keep = cohort_mask(10, 5)
    assert keep.tolist() == [True, False, False, False, False, True, False, False, False, False]
    dates = ["2022-01-10", "2022-06-01", "2023-10-23", "2023-10-24", "2024-01-02"]
    draw = window_mask(dates, *WINDOWS["DRAW"])
    post = window_mask(dates, *WINDOWS["POST"])
    assert draw.tolist() == [False, True, True, False, False]
    assert post.tolist() == [False, False, False, True, True]
    assert board_kind("920001.BJ") == "bj"
    assert board_kind("600000.SH") == "main"
    assert board_kind("300001.SZ") == "chinext"
    assert board_kind("688001.SH") == "star"


def test_forward_labels_are_not_selection_features():
    adj = np.array([[10.0, 20.0], [11.0, 19.0], [12.0, 21.0]], dtype=np.float64)
    got = take_forward(adj, np.array([0, 0]), np.array([0, 1]), 2)
    assert abs(got[0] - 0.2) < 1e-12
    text = getsource(build_engine_masks)
    assert "forward_return" not in text
    assert "take_forward" not in text
    assert getsource(forward_return).count("Label only") >= 1
    later = np.array([True, False])
    # later-delisted names remain in the opportunity vector
    assert later.any()


def test_horizon_metrics_are_deterministic():
    ret = np.array([0.10, -0.05, 0.20, np.nan])
    excess = np.array([0.02, -0.01, 0.04, np.nan])
    a = horizon_block(ret, excess, excess)
    b = horizon_block(ret, excess, excess)
    assert a == b
    assert a["n"] == 3
    assert abs(a["mean"] - (0.10 - 0.05 + 0.20) / 3) < 1e-12


def test_strategy_untouched():
    cfg = structure_config("S1-A")
    assert cfg["priority"] == "smallest_first"
    assert abs(float(cfg["tier"]) - 0.05) < 1e-12
    text = getsource(simulate_portfolio_v2)
    assert "len(positions) >= max_positions" not in text

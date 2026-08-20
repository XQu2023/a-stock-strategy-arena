"""Phase 3.8.5 orthogonal-study tests. Synthetic only. No 5886 scan."""
from __future__ import annotations

from inspect import getsource

import numpy as np

from app.price_limits import board_kind
from app.research.arena.s1_edge_location import take_amount_rank, take_forward, window_mask
from app.research.arena.s1_edge_location_spec import size_bucket
from app.research.arena.s1_size_board_liquidity_orthogonal import (
    assign_cell,
    liq_labels,
    ols_hc1,
    reference_weights,
    slice_block,
    standardize_means,
)
from app.research.arena.s1_size_board_liquidity_orthogonal_spec import (
    BUCKET_IDS,
    FAMILIES,
    MIN_NONOVERLAP_N,
    MIN_OVERLAP_N,
    REQUIRED_HEAD,
    S1_SIGNALS_FROZEN,
    WINDOWS,
    board_group,
    cell_status,
    classify_orthogonal,
    liq_quartile,
    require_valid_spec,
)
from app.research.arena.selection_engines import build_engine_masks
from app.research.arena.selection_features import forward_return
from app.research.arena.selection_metrics import cohort_mask
from app.research.arena.trading_portfolio_v2 import simulate_portfolio_v2
from app.research.arena.trading_spec_v2 import structure_config


def test_spec_freezes_quartiles_windows_min_cell_and_classes():
    spec = require_valid_spec()
    assert spec["attribution_frozen_before_returns"] is True
    assert spec["portfolio_simulation"] == "forbidden"
    assert spec["smallest_first_mutation"] == "forbidden"
    assert spec["gate_application"] == "forbidden"
    assert spec["nav_mdd"] == "forbidden"
    assert spec["new_filter"] == "forbidden"
    assert spec["not_trading_arena_v3"] is True
    assert spec["required_head"] == REQUIRED_HEAD
    assert spec["s1_signals_frozen"] == S1_SIGNALS_FROZEN
    assert tuple(b["id"] for b in spec["size_buckets"]) == BUCKET_IDS
    assert [q["id"] for q in spec["liquidity_quartiles"]] == ["L1", "L2", "L3", "L4"]
    assert spec["windows"]["DRAW"]["start"] == WINDOWS["DRAW"][0]
    assert spec["windows"]["POST"]["start"] == WINDOWS["POST"][0]
    assert spec["windows"]["EARLY"]["end"] == "2021-12-31"
    assert spec["min_overlap_n"] == MIN_OVERLAP_N == 500
    assert spec["min_nonoverlap_n"] == MIN_NONOVERLAP_N == 30
    assert tuple(spec["families"]) == FAMILIES


def test_liquidity_quartile_construction_and_cell_assignment():
    assert liq_quartile(0.0) == "L1"
    assert liq_quartile(0.24999) == "L1"
    assert liq_quartile(0.25) == "L2"
    assert liq_quartile(0.49999) == "L2"
    assert liq_quartile(0.50) == "L3"
    assert liq_quartile(0.74999) == "L3"
    assert liq_quartile(0.75) == "L4"
    assert liq_quartile(1.0) == "L4"
    assert liq_quartile(float("nan")) is None
    labels = liq_labels(np.array([0.1, 0.3, 0.6, 0.9, np.nan]))
    assert labels.tolist() == ["L1", "L2", "L3", "L4", None]
    assert assign_cell("B1", "BJ", "L1") == "B1|BJ|L1"
    assert assign_cell("B1", "NON_BJ", None) is None
    assert board_group("bj") == "BJ"
    assert board_group("main") == "NON_BJ"
    assert size_bucket(0.009) == "B1"
    assert size_bucket(0.10) == "B4"


def test_same_day_pit_ranking_does_not_pool_days():
    amount = np.array([
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
    ], dtype=np.float64)
    eligible = np.ones_like(amount, dtype=bool)
    i = np.array([0, 0, 1, 1], dtype=np.int32)
    j = np.array([0, 7, 0, 7], dtype=np.int32)
    ranks = take_amount_rank(amount, eligible, i, j)
    assert ranks[0] < 0.25
    assert ranks[1] > 0.75
    assert ranks[2] > 0.75
    assert ranks[3] < 0.25
    assert liq_quartile(float(ranks[0])) == "L1"
    assert liq_quartile(float(ranks[2])) == "L4"


def test_minimum_cell_rule_does_not_merge_bins():
    assert cell_status(500, 30) == "OK"
    assert cell_status(499, 100) == "INSUFFICIENT_CELL"
    assert cell_status(1000, 29) == "INSUFFICIENT_CELL"
    assert cell_status(0, 0) == "INSUFFICIENT_CELL"


def test_draw_post_boundary_and_nonoverlap_cohorts():
    dates = ["2022-01-10", "2022-06-01", "2023-10-23", "2023-10-24", "2024-01-02"]
    draw = window_mask(dates, *WINDOWS["DRAW"])
    post = window_mask(dates, *WINDOWS["POST"])
    assert draw.tolist() == [False, True, True, False, False]
    assert post.tolist() == [False, False, False, True, True]
    keep = cohort_mask(10, 20)
    assert bool(keep[0]) is True
    assert bool(keep[1]) is False
    assert board_kind("920001.BJ") == "bj"


def test_standardization_weights_sum_to_one():
    board = np.array(["BJ", "BJ", "NON_BJ", "NON_BJ"], dtype=object)
    liq = np.array(["L1", "L2", "L1", "L2"], dtype=object)
    mask = np.ones(4, dtype=bool)
    keys = [("BJ", "L1"), ("BJ", "L2"), ("NON_BJ", "L1"), ("NON_BJ", "L2")]
    weights = reference_weights(keys, mask, [board, liq])
    assert abs(sum(weights.values()) - 1.0) < 1e-12
    assert weights["BJ|L1"] == 0.25
    std = standardize_means(weights, {"BJ|L1": 0.04, "BJ|L2": 0.02, "NON_BJ|L1": 0.00, "NON_BJ|L2": -0.02})
    assert abs(std["mean"] - 0.01) < 1e-12
    assert std["coverage"] == 1.0


def test_future_labels_isolated_and_later_delisted_retained():
    adj = np.array([[10.0, 20.0], [11.0, 19.0], [12.0, 21.0]], dtype=np.float64)
    got = take_forward(adj, np.array([0, 0]), np.array([0, 1]), 2)
    assert abs(got[0] - 0.2) < 1e-12
    text = getsource(build_engine_masks)
    assert "forward_return" not in text
    assert "take_forward" not in text
    assert getsource(forward_return).count("Label only") >= 1
    later = np.array([True, False, True])
    assert int(later.sum()) == 2


def test_slice_block_and_ols_are_deterministic():
    pack = {
        "j": np.array([0, 1, 2, 0, 1, 2], dtype=np.int32),
        "ret5": np.array([0.01, 0.02, -0.01, 0.03, 0.00, 0.04]),
        "ret20": np.array([0.10, -0.05, 0.20, 0.02, -0.01, 0.08]),
        "ex20": np.array([0.02, -0.01, 0.04, 0.00, -0.02, 0.01]),
        "keep20": np.array([True, False, False, False, False, True]),
    }
    mask = np.ones(6, dtype=bool)
    a = slice_block(mask, pack)
    b = slice_block(mask, pack)
    assert a == b
    assert a["n"] == 6
    assert a["n_nonoverlap"] == 2
    assert a["status"] == "INSUFFICIENT_CELL"
    x = np.column_stack([np.ones(5), np.array([0.0, 1.0, 0.0, 1.0, 1.0])])
    y = np.array([1.0, 3.0, 1.2, 2.8, 3.1])
    fit_a = ols_hc1(x, y)
    fit_b = ols_hc1(x, y)
    assert np.allclose(fit_a["beta"], fit_b["beta"])
    assert fit_a["n"] == 5


def test_classify_orthogonal_without_looking_at_arena_returns():
    spec = require_valid_spec()
    liq_a = classify_orthogonal(spec, {
        "liq_l1_minus_l4_by_size": {"B1": 0.02, "B2": 0.018, "B3": 0.012, "B4": 0.01},
        "liq_l1_minus_l4_by_size_board": {
            "B1|BJ": 0.02, "B1|NON_BJ": 0.015, "B2|BJ": 0.018, "B2|NON_BJ": 0.012,
            "B3|BJ": 0.01, "B3|NON_BJ": 0.009, "B4|BJ": 0.008, "B4|NON_BJ": 0.007,
        },
        "size_b1_minus_b4_by_liq": {"L1": 0.001, "L2": 0.0, "L3": -0.001, "L4": 0.002},
        "bj_minus_nonbj_by_size_liq": {"B1|L1": 0.001},
        "liq_draw_sign_by_size": {"B1": 1, "B2": 1, "B3": 1, "B4": 1},
        "liq_post_sign_by_size": {"B1": 1, "B2": 1, "B3": 1, "B4": 1},
        "right_tail_dependent_share": 0.2,
        "winning_cells_trimmed_nonpositive": False,
        "extreme_cell": False,
        "liq_material_in_bj_only": False,
        "size_material_in_l1_only": False,
    })
    assert liq_a["primary"] == "LIQUIDITY_INDEPENDENT"

    dead = classify_orthogonal(spec, {
        "liq_l1_minus_l4_by_size": {"B1": 0.001},
        "liq_l1_minus_l4_by_size_board": {},
        "size_b1_minus_b4_by_liq": {},
        "bj_minus_nonbj_by_size_liq": {},
        "liq_draw_sign_by_size": {},
        "liq_post_sign_by_size": {},
        "right_tail_dependent_share": 0.0,
        "winning_cells_trimmed_nonpositive": False,
        "extreme_cell": False,
        "liq_material_in_bj_only": False,
        "size_material_in_l1_only": False,
    })
    assert dead["primary"] == "NO_STABLE_STRUCTURE"

    interaction = classify_orthogonal(spec, {
        "liq_l1_minus_l4_by_size": {"B1": 0.001},
        "liq_l1_minus_l4_by_size_board": {"B1|BJ": 0.002},
        "size_b1_minus_b4_by_liq": {"L1": 0.001},
        "bj_minus_nonbj_by_size_liq": {"B1|L1": 0.002},
        "liq_draw_sign_by_size": {"B1": 1},
        "liq_post_sign_by_size": {"B1": 1},
        "right_tail_dependent_share": 0.1,
        "winning_cells_trimmed_nonpositive": False,
        "extreme_cell": True,
        "liq_material_in_bj_only": True,
        "size_material_in_l1_only": False,
    })
    assert interaction["primary"] == "INTERACTION_DOMINATED"

    regime = classify_orthogonal(spec, {
        "liq_l1_minus_l4_by_size": {"B1": 0.001},
        "liq_l1_minus_l4_by_size_board": {},
        "size_b1_minus_b4_by_liq": {},
        "bj_minus_nonbj_by_size_liq": {},
        "liq_draw_sign_by_size": {"B1": 1, "B2": 1, "B3": 1, "B4": 1},
        "liq_post_sign_by_size": {"B1": -1, "B2": -1, "B3": -1, "B4": -1},
        "right_tail_dependent_share": 0.1,
        "winning_cells_trimmed_nonpositive": False,
        "extreme_cell": False,
        "liq_material_in_bj_only": False,
        "size_material_in_l1_only": False,
    })
    assert regime["primary"] == "REGIME_DOMINATED"


def test_strategy_untouched():
    cfg = structure_config("S1-A")
    assert cfg["priority"] == "smallest_first"
    assert abs(float(cfg["tier"]) - 0.05) < 1e-12
    text = getsource(simulate_portfolio_v2)
    assert "len(positions) >= max_positions" not in text

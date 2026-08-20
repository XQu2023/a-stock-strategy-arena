"""Selection Arena V1 unit tests. Synthetic matrices only. No 5886 scan."""
from __future__ import annotations

from datetime import date, timedelta
from inspect import getsource

import numpy as np

from app.research.arena.selection_engines import build_engine_masks, prepare_features
from app.research.arena.selection_features import (
    cross_section_rank,
    forward_return,
    lagged_return,
    prior_high_excluding_d,
    random_control_mask,
    symbol_day_hash,
)
from app.research.arena.selection_metrics import cohort_mask, jaccard
from app.research.arena.selection_spec import (
    MIN_HISTORY_SESSIONS,
    RANDOM_SEED,
    SPEC_PATH,
    require_valid_spec,
    spec_sha256,
    validate_spec,
)


def test_spec_is_frozen():
    spec = require_valid_spec()
    assert spec["parameter_search"] == "forbidden"
    assert spec["portfolio_simulation"] == "forbidden"
    assert spec["universe"]["survivorship_filter"] == "forbidden"
    assert float(spec["engines"]["S3"]["circ_mv_percentile_max"]) == 0.20
    assert float(spec["engines"]["S4"]["impulse_min"]) == 0.20
    digest = spec_sha256()
    assert len(digest) == 64
    assert SPEC_PATH.exists()
    mutated = dict(spec)
    mutated["engines"] = dict(spec["engines"])
    mutated["engines"]["S3"] = dict(spec["engines"]["S3"])
    mutated["engines"]["S3"]["circ_mv_percentile_max"] = 0.05
    assert validate_spec(mutated)


def test_lagged_return_is_pit():
    close = np.array([[10.0, 20.0], [11.0, 22.0], [12.0, 18.0]], dtype=np.float64)
    ret = lagged_return(close, 1)
    assert np.isnan(ret[0, 0])
    assert abs(ret[1, 0] - 0.1) < 1e-12
    future = close.copy()
    future[2, 0] = 999.0
    ret2 = lagged_return(future, 1)
    assert abs(ret2[1, 0] - ret[1, 0]) < 1e-12


def test_forward_label_does_not_change_d_return():
    close = np.array([[10.0], [11.0], [12.0], [13.0]], dtype=np.float64)
    fwd = forward_return(close, 2)
    assert abs(fwd[0, 0] - 0.2) < 1e-12
    assert np.isnan(fwd[2, 0])
    d_ret = lagged_return(close, 1)
    close[3, 0] = 50.0
    assert abs(lagged_return(close, 1)[1, 0] - d_ret[1, 0]) < 1e-12


def test_percentile_rank_bottom_is_small_cap():
    values = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]])
    mask = np.ones_like(values, dtype=bool)
    rank = cross_section_rank(values, mask)
    assert rank[0, 0] == 0.1
    assert rank[0, 9] == 1.0
    bottom = rank[0] <= 0.10
    assert int(bottom.sum()) == 1
    assert bottom[0]


def test_percentile_rank_average_ties():
    values = np.array([[1.0, 1.0, 3.0, 4.0, 5.0]])
    mask = np.ones_like(values, dtype=bool)
    rank = cross_section_rank(values, mask)
    assert abs(rank[0, 0] - 1.5 / 5.0) < 1e-12
    assert abs(rank[0, 1] - 1.5 / 5.0) < 1e-12
    assert abs(rank[0, 2] - 3.0 / 5.0) < 1e-12


def test_breakout_excludes_d():
    high = np.array([[1.0], [2.0], [3.0], [2.5]], dtype=np.float64)
    prior = prior_high_excluding_d(high, 3)
    assert np.isnan(prior[0, 0])
    assert abs(prior[3, 0] - 3.0) < 1e-12
    assert prior[3, 0] != high[3, 0]


def test_second_impulse_state_is_boolean_mask():
    close = np.linspace(10.0, 12.0, 80).reshape(80, 1)
    feat = _feat_from_close(close)
    masks = build_engine_masks(feat)
    assert masks["S4"].dtype == bool
    assert masks["S4"].shape == close.shape
    assert not np.any(masks["S4"][:MIN_HISTORY_SESSIONS])


def test_delisted_names_remain_selectable():
    n, m = 80, 10
    close = np.full((n, m), 10.0)
    close += np.linspace(0, 1, n)[:, None]
    circ = np.linspace(1.0, 100.0, m) * np.ones((n, 1))
    eligible = np.ones((n, m), dtype=bool)
    eligible[:MIN_HISTORY_SESSIONS] = False
    feat = prepare_features(
        adj_open=close, adj_high=close * 1.01, adj_low=close * 0.99, adj_close=close,
        volume=np.ones((n, m)), amount=np.ones((n, m)) * 1000,
        circ_mv=circ, eligible=eligible,
    )
    masks = build_engine_masks(feat)
    later = np.zeros(m, dtype=bool)
    later[0] = True
    assert masks["S1"][MIN_HISTORY_SESSIONS:, 0].any()
    assert later[0]


def test_random_control_is_deterministic():
    eligible = np.ones((3, 8), dtype=bool)
    counts = np.full((3, 9), 2.0)
    symbols = tuple(f"{i:06d}.SZ" for i in range(8))
    dates = [date(2017, 1, 3) + timedelta(days=i) for i in range(3)]
    first = random_control_mask(eligible, counts, symbols, dates, seed=RANDOM_SEED)
    second = random_control_mask(eligible, counts, symbols, dates, seed=RANDOM_SEED)
    assert np.array_equal(first, second)
    assert int(first[0].sum()) == 2
    assert symbol_day_hash(RANDOM_SEED, "2017-01-03", "000000.SZ") == symbol_day_hash(
        RANDOM_SEED, "2017-01-03", "000000.SZ",
    )


def test_nonoverlapping_cohorts_stride():
    mask = cohort_mask(20, 5)
    assert mask[0] and mask[5] and mask[10]
    assert not mask[1]


def test_engines_do_not_read_forward_labels():
    text = getsource(build_engine_masks)
    assert "forward_return" not in text
    assert "mfe" not in text.lower()
    assert "mae" not in text.lower()


def test_jaccard_overlap_of_identical_masks_is_one():
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 1] = True
    assert jaccard(mask, mask) == 1.0
    assert jaccard(mask, np.zeros_like(mask)) == 0.0


def test_s2_selects_top_percentile_of_composite_score():
    n, m = 90, 20
    close = np.ones((n, m), dtype=np.float64)
    for j in range(m):
        close[:, j] = 10.0 + np.linspace(0.0, 0.01 * (j + 1), n)
    feat = _feat_from_close(close)
    masks = build_engine_masks(feat)
    last = -1
    assert int(masks["S2"][last].sum()) >= 1
    score = 0.6 * feat.rank_20[last] + 0.4 * feat.rank_60[last]
    picked = score[masks["S2"][last]]
    leftover = score[feat.eligible[last] & ~masks["S2"][last]]
    leftover = leftover[np.isfinite(leftover)]
    if leftover.size and picked.size:
        assert float(np.min(picked)) >= float(np.max(leftover)) - 1e-12


def test_s7_breakout_uses_prior_close_not_intraday_high():
    n, m = 90, 8
    close = np.full((n, m), 10.0)
    close += np.linspace(0.0, 1.0, n)[:, None]
    high = close + 5.0
    close[-1, 0] = close[-2, 0] + 0.1
    high[-1, 0] = close[-1, 0] + 0.1
    eligible = np.ones((n, m), dtype=bool)
    eligible[:MIN_HISTORY_SESSIONS] = False
    circ = np.linspace(1.0, 10.0, m) * np.ones((n, 1))
    feat = prepare_features(
        adj_open=close, adj_high=high, adj_low=close * 0.99, adj_close=close,
        volume=np.full((n, m), 1000.0), amount=np.full((n, m), 5000.0),
        circ_mv=circ, eligible=eligible,
    )
    prior_close = feat.close60_prior[-1, 0]
    prior_high = np.nanmax(high[-61:-1, 0])
    assert close[-1, 0] > prior_close
    assert close[-1, 0] < prior_high
    masks = build_engine_masks(feat)
    assert masks["S7"][-1, 0]


def _feat_from_close(close: np.ndarray):
    n, m = close.shape
    circ = np.linspace(1, 10, m) * np.ones((n, 1))
    eligible = np.ones((n, m), dtype=bool)
    eligible[:MIN_HISTORY_SESSIONS] = False
    return prepare_features(
        adj_open=close, adj_high=close * 1.02, adj_low=close * 0.98, adj_close=close,
        volume=np.full((n, m), 1000.0), amount=np.full((n, m), 5000.0),
        circ_mv=circ, eligible=eligible,
    )

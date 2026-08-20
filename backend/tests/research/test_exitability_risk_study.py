"""Exitability Risk Study V1 tests. Synthetic markets only. No 5886 scan."""
from __future__ import annotations

import numpy as np

from app.research.arena.exitability_features import _sessions_listed, _sessions_since
from app.research.arena.exitability_labels import collect_fill_eligible, label_opportunities
from app.research.arena.exitability_models import average_precision, roc_auc
from app.research.arena.exitability_session import (
    buy_allowed,
    fen_matches_engine,
    sell_blocked,
    sell_reason_codes,
    session_flags,
)
from app.research.arena.exitability_spec import (
    CONTINUOUS_FEATURES,
    FORBIDDEN_PREDICTORS,
    FORWARD_YEARS,
    PRIMARY_HORIZON,
    REQUIRED_HEAD,
    TRAIN_YEARS,
    label_from_blocked,
    require_valid_spec,
    spec_sha256,
)
from app.research.arena.selection_features import lagged_return
from app.research.arena.selection_spec import spec_sha256 as selection_sha
from app.research.arena.trading_exec import side_allowed
from app.research.arena.trading_spec import spec_sha256 as trading_v1_sha
from app.research.arena.trading_spec_v2 import spec_sha256 as trading_v2_sha
from app.research.tradability import TradabilityEngine
from tests.research.test_trading_arena_v2 import _mini_market


def test_align_members_joins_by_symbol_not_row_order():
    from types import SimpleNamespace

    from app.research.arena.trading_market import align_members_to_symbols

    members = [SimpleNamespace(symbol="000001.SZ"), SimpleNamespace(symbol="002827.SZ")]
    aligned = align_members_to_symbols(members, ("002827.SZ", "000001.SZ"))
    assert [item.symbol for item in aligned] == ["002827.SZ", "000001.SZ"]


def test_normal_open_is_not_limit_down():
    market = _mini_market(n_days=8, n_sym=1, price=8.63)
    market.selection.open[3, 0] = 8.16
    market.selection.high[3, 0] = 8.66
    market.selection.low[3, 0] = 8.09
    market.selection.close[3, 0] = 8.63
    market.up_limit[3, 0] = 9.08
    market.down_limit[3, 0] = 7.43
    flags = session_flags(market)
    assert not flags["limit_down"][3, 0]
    assert sell_reason_codes(flags)[3, 0] == 0


def test_tushare_sentinel_pair_is_not_sell_limit_down():
    market = _mini_market(n_days=8, n_sym=1, price=10.0)
    market.up_limit[4, 0] = 99999.999
    market.down_limit[4, 0] = 0.01
    flags = session_flags(market)
    assert not flags["limit_down"][4, 0]
    assert not flags["unknown_limit"][4, 0]
    assert sell_reason_codes(flags)[4, 0] == 0


def test_spec_frozen_and_baselines_unchanged():
    spec = require_valid_spec()
    assert spec["strategy_filter"] == "forbidden"
    assert spec["parameter_search"] == "forbidden"
    assert spec["labels"]["primary_horizon"] == PRIMARY_HORIZON
    assert spec["required_head"] == REQUIRED_HEAD
    digest = spec_sha256()
    assert len(digest) == 64
    assert selection_sha() == spec["selection_arena_v1_sha256"]
    assert trading_v1_sha() == spec["trading_arena_v1_sha256"]
    assert trading_v2_sha() == spec["trading_arena_v2_spec_sha256"]


def test_label_thresholds_are_frozen():
    assert label_from_blocked(0, unresolved=False) == "L0"
    assert label_from_blocked(1, unresolved=False) == "L1"
    assert label_from_blocked(5, unresolved=False) == "L1"
    assert label_from_blocked(6, unresolved=False) == "L2"
    assert label_from_blocked(20, unresolved=False) == "L2"
    assert label_from_blocked(21, unresolved=False) == "L3"
    assert label_from_blocked(60, unresolved=False) == "L3"
    assert label_from_blocked(61, unresolved=False) == "L4"
    assert label_from_blocked(0, unresolved=True) == "L4"


def test_fen_matches_tradability_engine():
    for price in (0.01, 1.0, 9.99, 10.0, 17.37, 28.82, 94.09, 250.15):
        assert fen_matches_engine(price)


def test_blocked_session_counting_and_duration():
    market = _mini_market(n_days=40, n_sym=2, price=10.0)
    signal_i = np.array([1], dtype=np.int32)
    asset_j = np.array([0], dtype=np.int32)
    codes = np.zeros((40, 2), dtype=np.uint8)
    codes[4:10, 0] = 1
    codes[12:14, 0] = 1
    lab = label_opportunities(
        signal_i=signal_i, asset_j=asset_j, sell_codes=codes,
        adj_close=market.selection.close.astype(np.float64),
    )
    assert int(lab.blocked[20][0]) == 8
    assert int(lab.longest[20][0]) == 6
    assert int(lab.tradable[20][0]) == 12
    assert lab.label[0] == "L2"


def test_limit_down_and_suspension_reasons_match_engine():
    market = _mini_market(n_days=16, n_sym=2, price=10.0)
    market.selection.open[5, 0] = 9.0
    market.selection.high[5, 0] = 9.0
    market.selection.low[5, 0] = 9.0
    market.selection.close[5, 0] = 9.0
    market.down_limit[5, 0] = 9.0
    market.selection.open[6, 1] = 0.0
    market.selection.high[6, 1] = 0.0
    flags = session_flags(market)
    codes = sell_reason_codes(flags)
    assert codes[5, 0] == 1
    assert codes[6, 1] == 2
    engine = TradabilityEngine(market.universe, t_plus_one=True, fill_policy="conservative")
    ok_dn, reason_dn = side_allowed(
        market, engine, 5, 0, 9.0, side="sell", held_since=market.dates[1],
    )
    ok_h, _reason_h = side_allowed(
        market, engine, 6, 1, 10.0, side="sell", held_since=market.dates[1],
    )
    assert ok_dn is False and "limit_down" in reason_dn
    assert ok_h is False
    assert sell_blocked(flags)[5, 0]
    assert sell_blocked(flags)[6, 1]


def test_fill_eligible_population_and_later_delisted_retained():
    market = _mini_market(n_days=10, n_sym=3, price=10.0)
    market.selection.later_delisted[2] = True
    signal = np.zeros((10, 3), dtype=bool)
    signal[1] = True
    flags = session_flags(market)
    buy_ok = buy_allowed(flags)
    _i, j = collect_fill_eligible(signal, buy_ok)
    assert set(j.tolist()) == {0, 1, 2}
    assert 2 in j.tolist()


def test_pit_feature_cutoff_ignores_future_prices():
    close = np.linspace(10, 20, 40).reshape(40, 1)
    alt = close.copy()
    alt[10:] *= 2.0
    a = lagged_return(close, 5)
    b = lagged_return(alt, 5)
    assert np.allclose(a[9], b[9], equal_nan=True)
    assert not np.allclose(a[14], b[14], equal_nan=True)


def test_market_cap_and_st_and_suspend_history_are_pit():
    listed = np.zeros((12, 2), dtype=bool)
    listed[3:, 0] = True
    age = _sessions_listed(listed)
    assert np.isnan(age[2, 0])
    assert age[3, 0] == 1
    assert age[5, 0] == 3
    halt = np.zeros((12, 1), dtype=bool)
    halt[4, 0] = True
    since = _sessions_since(halt)
    assert since[4, 0] == 0
    assert since[6, 0] == 2
    assert np.isnan(since[3, 0])


def test_time_split_does_not_shuffle_across_time():
    assert 2017 in TRAIN_YEARS and 2021 in TRAIN_YEARS
    assert 2022 in FORWARD_YEARS and 2026 in FORWARD_YEARS
    assert TRAIN_YEARS.isdisjoint(FORWARD_YEARS)


def test_deterministic_label_and_population():
    market = _mini_market(n_days=20, n_sym=4, price=10.0)
    signal = np.zeros((20, 4), dtype=bool)
    signal[2] = True
    flags = session_flags(market)
    buy_ok = buy_allowed(flags)
    a = collect_fill_eligible(signal, buy_ok)
    b = collect_fill_eligible(signal, buy_ok)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    codes = sell_reason_codes(flags)
    lab1 = label_opportunities(
        signal_i=a[0], asset_j=a[1], sell_codes=codes,
        adj_close=market.selection.close.astype(np.float64),
    )
    lab2 = label_opportunities(
        signal_i=a[0], asset_j=a[1], sell_codes=codes,
        adj_close=market.selection.close.astype(np.float64),
    )
    assert list(lab1.label) == list(lab2.label)


def test_unresolved_truncated_lifecycle_is_l4():
    codes = np.zeros((8, 1), dtype=np.uint8)
    codes[3:, 0] = 2
    lab = label_opportunities(
        signal_i=np.array([1], dtype=np.int32),
        asset_j=np.array([0], dtype=np.int32),
        sell_codes=codes,
        adj_close=np.ones((8, 1), dtype=np.float64) * 10,
    )
    assert bool(lab.unresolved[0]) is True
    assert lab.label[0] == "L4"


def test_metrics_rank_extreme_block_higher():
    y = np.array([0, 0, 0, 1, 1], dtype=np.int8)
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert roc_auc(y, p) == 1.0
    assert average_precision(y, p) == 1.0


def test_future_poison_of_delist_flag_is_not_a_predictor_name():
    assert "later_delisted" not in CONTINUOUS_FEATURES
    assert "later_delisted" in FORBIDDEN_PREDICTORS
    assert "blocked_sell_sessions" in FORBIDDEN_PREDICTORS

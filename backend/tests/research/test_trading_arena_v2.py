"""Trading Arena V2 tests. Synthetic matrices only. No 5886 scan."""
from __future__ import annotations

from datetime import date, timedelta
from inspect import getsource

import numpy as np

from app.research.arena.selection_engines import build_engine_masks
from app.research.arena.selection_features import symbol_day_hash
from app.research.arena.selection_market import SelectionMarket
from app.research.arena.selection_spec import spec_sha256 as selection_sha
from app.research.arena.trading_metrics_v2 import (
    concentration_metrics,
    drawdown_forensic,
    s1_bucket_fills,
)
from app.research.arena.trading_portfolio_v2 import (
    hash_order,
    iter_round_robin,
    simulate_portfolio_v2,
    split_s1_buckets,
)
from app.research.arena.trading_spec import spec_sha256 as trading_v1_sha
from app.research.arena.trading_spec_v2 import (
    HASH_SEED,
    S1_SIGNALS_FROZEN,
    S9_SIGNALS_FROZEN,
    SELECTION_SHA_FROZEN,
    SPEC_PATH,
    TRADING_V1_SHA_FROZEN,
    require_valid_spec,
    spec_sha256,
    structure_config,
    validate_spec,
)
from app.research.universe import HistoricalUniverse, InstrumentLifetime


def test_v2_spec_is_frozen_and_baselines_unchanged():
    spec = require_valid_spec()
    assert spec["parameter_search"] == "forbidden"
    assert spec["selection_mutation"] == "forbidden"
    assert spec["threshold_optimization_against_nav_mdd"] == "forbidden"
    assert spec["position_sizes"]["allowed"] == ["P5", "P10"]
    assert spec["s9"]["entry"] == "E1"
    assert spec["s9"]["primary_exit"] == "X7"
    assert spec["s1"]["exit"] == "X1"
    assert spec["execution"]["no_d2_chase"] is True
    assert spec["hash_seed"] == HASH_SEED
    assert spec["frozen_signals"]["S9"] == S9_SIGNALS_FROZEN
    assert spec["frozen_signals"]["S1"] == S1_SIGNALS_FROZEN
    assert selection_sha() == SELECTION_SHA_FROZEN
    assert trading_v1_sha() == TRADING_V1_SHA_FROZEN
    assert spec["selection_arena_v1_sha256"] == SELECTION_SHA_FROZEN
    assert spec["trading_arena_v1_sha256"] == TRADING_V1_SHA_FROZEN
    digest = spec_sha256()
    assert len(digest) == 64
    assert SPEC_PATH.exists()
    mutated = dict(spec)
    mutated["s9"] = dict(spec["s9"])
    mutated["s9"]["selection"] = "retuned"
    assert validate_spec(mutated)


def test_frozen_s9_and_s1_source_unchanged_in_v2():
    text = getsource(build_engine_masks)
    assert "ret5 <= -0.12" in text
    assert "ret20 <= -0.15" in text
    assert "rank_circ, elig, 0.10" in text
    assert "regime" not in text


def test_same_day_s9_one_per_day_throttle():
    market = _mini_market(n_days=10, n_sym=5, price=10.0)
    signal = np.zeros((10, 5), dtype=bool)
    signal[1] = True
    result = simulate_portfolio_v2(
        market, signal, selector="S9", structure_id="S9-B", priority="s9_intensity",
        max_hold_days=20, tier=0.05, max_positions=20, throttle_new_per_signal_date=1,
        rank_keys=(np.zeros((10, 5)),),
    )
    assert result.capacity["fills"] == 1
    assert result.capacity["THROTTLE"] == 4
    assert result.capacity["THROTTLE"] != result.capacity["MAX_POSITIONS"]


def test_same_day_s9_three_per_day_throttle():
    market = _mini_market(n_days=10, n_sym=5, price=10.0)
    signal = np.zeros((10, 5), dtype=bool)
    signal[1] = True
    result = simulate_portfolio_v2(
        market, signal, selector="S9", structure_id="S9-C", priority="s9_intensity",
        max_hold_days=20, tier=0.05, max_positions=20, throttle_new_per_signal_date=3,
        rank_keys=(np.zeros((10, 5)),),
    )
    assert result.capacity["fills"] == 3
    assert result.capacity["THROTTLE"] == 2


def test_already_held_suppression():
    market = _mini_market(n_days=12, n_sym=1, price=10.0)
    signal = np.zeros((12, 1), dtype=bool)
    signal[1, 0] = True
    signal[2, 0] = True
    result = simulate_portfolio_v2(
        market, signal, selector="S9", structure_id="S9-A", priority="s9_intensity",
        max_hold_days=20, tier=0.05, max_positions=20,
        rank_keys=(np.zeros((12, 1)),),
    )
    assert result.capacity["fills"] == 1
    assert result.capacity["ALREADY_HELD"] >= 1


def test_blocked_exit_continuation():
    market = _mini_market(n_days=12, n_sym=1, price=10.0)
    signal = np.zeros((12, 1), dtype=bool)
    signal[1, 0] = True
    sell_i = 7
    market.selection.open[sell_i, 0] = 9.0
    market.selection.high[sell_i, 0] = 9.0
    market.selection.low[sell_i, 0] = 9.0
    market.selection.close[sell_i, 0] = 9.0
    result = simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=5, tier=0.05, max_positions=20,
        circ_mv=market.selection.circ_mv.astype(np.float64),
    )
    assert result.trades
    assert result.trades[0].blocked_exit_days >= 1
    assert result.trades[0].exit_reason == "max_hold"


def test_five_percent_and_ten_percent_sizing():
    market = _mini_market(n_days=10, n_sym=1, price=10.0)
    signal = np.zeros((10, 1), dtype=bool)
    signal[1, 0] = True
    five = simulate_portfolio_v2(
        market, signal, selector="S9", structure_id="S9-A", priority="s9_intensity",
        max_hold_days=20, tier=0.05, max_positions=20,
        rank_keys=(np.zeros((10, 1)),),
    )
    ten = simulate_portfolio_v2(
        market, signal, selector="S9", structure_id="S9-D", priority="s9_intensity",
        max_hold_days=20, tier=0.10, max_positions=10,
        rank_keys=(np.zeros((10, 1)),),
    )
    assert five.trades
    assert ten.trades
    assert 0.04 < five.trades[0].position_pct < 0.06
    assert 0.09 < ten.trades[0].position_pct < 0.12
    assert ten.trades[0].entry_value > five.trades[0].entry_value


def test_s1_bucket_construction_is_pit():
    circ = np.array([
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        [10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
    ], dtype=np.float64)
    symbols = tuple(f"{i:06d}.SZ" for i in range(10))
    ids = np.arange(10)
    d0 = split_s1_buckets(circ[0], ids, symbols)
    poisoned = circ.copy()
    poisoned[1] = poisoned[1][::-1]
    d0_after = split_s1_buckets(poisoned[0], ids, symbols)
    assert d0 == d0_after
    assert d0[0][0] == 0
    assert d0[4][-1] == 9
    assert sum(len(b) for b in d0) == 10
    assert [len(b) for b in d0] == [2, 2, 2, 2, 2]


def test_s1_round_robin_interleaves_buckets():
    buckets = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
    ordered = iter_round_robin(buckets, held=set())
    assert ordered[:5] == [0, 2, 4, 6, 8]
    assert ordered[5:] == [1, 3, 5, 7, 9]
    market = _mini_market(n_days=10, n_sym=10, price=10.0)
    signal = np.zeros((10, 10), dtype=bool)
    signal[1] = True
    result = simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-B",
        priority="decile_balanced_round_robin", max_hold_days=5, tier=0.05, max_positions=20,
        circ_mv=market.selection.circ_mv.astype(np.float64),
    )
    assert result.fill_buckets[:5] == [0, 1, 2, 3, 4]
    mix = s1_bucket_fills(result.fill_buckets)
    assert mix["B1"] >= 1 and mix["B5"] >= 1


def test_deterministic_hash_ordering():
    market = _mini_market(n_days=10, n_sym=3, price=10.0)
    day = market.dates[1].isoformat()
    ordered = hash_order(day, [0, 1, 2], market.symbols, seed=HASH_SEED)
    expected = sorted(
        [0, 1, 2],
        key=lambda j: (symbol_day_hash(HASH_SEED, day, market.symbols[j]), market.symbols[j]),
    )
    assert ordered == expected
    signal = np.zeros((10, 3), dtype=bool)
    signal[1] = True
    result = simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-C", priority="deterministic_hash",
        max_hold_days=5, tier=0.05, max_positions=20, throttle_new_per_signal_date=1,
        circ_mv=market.selection.circ_mv.astype(np.float64),
    )
    assert result.trades
    assert result.trades[0].symbol == market.symbols[ordered[0]]


def test_capacity_reject_reasons_are_separate():
    market = _mini_market(n_days=10, n_sym=5, price=10.0)
    signal = np.zeros((10, 5), dtype=bool)
    signal[1] = True
    uncapped = simulate_portfolio_v2(
        market, signal, selector="S9", structure_id="S9-A", priority="s9_intensity",
        max_hold_days=20, tier=0.05, max_positions=2,
        rank_keys=(np.zeros((10, 5)),),
    )
    assert uncapped.capacity["fills"] == 5
    assert uncapped.capacity["MAX_POSITIONS"] == 0
    assert uncapped.capacity["THROTTLE"] == 0
    throttled = simulate_portfolio_v2(
        market, signal, selector="S9", structure_id="S9-B", priority="s9_intensity",
        max_hold_days=20, tier=0.05, max_positions=20, throttle_new_per_signal_date=1,
        rank_keys=(np.zeros((10, 5)),),
    )
    assert throttled.capacity["THROTTLE"] == 4
    assert throttled.capacity["MAX_POSITIONS"] == 0
    market.selection.open[2, 0] = 11.0
    market.selection.high[2, 0] = 11.0
    market.selection.low[2, 0] = 11.0
    market.selection.close[2, 0] = 11.0
    limited = simulate_portfolio_v2(
        market, signal, selector="S9", structure_id="S9-B", priority="s9_intensity",
        max_hold_days=20, tier=0.05, max_positions=20, throttle_new_per_signal_date=1,
        rank_keys=(np.array([[i] * 5 for i in range(10)], dtype=np.float64),),
    )
    assert limited.capacity["LIMIT_UP"] >= 1
    assert limited.capacity["ALREADY_HELD"] == 0
    keys = [
        "INSUFFICIENT_CASH", "EXPOSURE_LIMIT", "LOT_TOO_SMALL", "MAX_POSITIONS",
        "THROTTLE", "ALREADY_HELD", "LIMIT_UP", "INELIGIBLE", "GAP",
    ]
    for key in keys:
        assert key in limited.capacity


def test_no_d2_chase_after_limit_up():
    market = _mini_market(n_days=8, n_sym=1, price=10.0)
    signal = np.zeros((8, 1), dtype=bool)
    signal[1, 0] = True
    market.selection.open[2, 0] = 11.0
    market.selection.high[2, 0] = 11.0
    market.selection.low[2, 0] = 11.0
    market.selection.close[2, 0] = 11.0
    result = simulate_portfolio_v2(
        market, signal, selector="S9", structure_id="S9-A", priority="s9_intensity",
        max_hold_days=20, tier=0.05, max_positions=20,
        rank_keys=(np.zeros((8, 1)),),
    )
    assert result.capacity["fills"] == 0
    assert result.capacity["LIMIT_UP"] == 1


def test_concentration_metrics_and_drawdown_forensic():
    curve = [
        {"date": "2017-01-04", "value": 100000.0, "cash": 50000.0, "exposure": 0.5, "n_positions": 4, "n_blocked": 0},
        {"date": "2017-01-05", "value": 120000.0, "cash": 40000.0, "exposure": 0.7, "n_positions": 6, "n_blocked": 0},
        {"date": "2017-01-06", "value": 80000.0, "cash": 20000.0, "exposure": 0.8, "n_positions": 8, "n_blocked": 1},
        {"date": "2017-01-09", "value": 90000.0, "cash": 30000.0, "exposure": 0.6, "n_positions": 5, "n_blocked": 0},
    ]
    trades = [
        _trade("000001.SZ", "2017-01-04", "2017-01-06", -20000.0, blocked=1),
        _trade("000002.SZ", "2017-01-04", "2017-01-09", -5000.0, blocked=0),
        _trade("000003.SZ", "2017-01-05", "2017-01-09", 3000.0, blocked=0),
    ]
    conc = concentration_metrics(curve, trades)
    assert conc["maximum_positions"] == 8
    assert conc["average_positions"] == 5.75
    assert conc["hhi_trade_pnl_by_symbol"] is not None
    dates = (date(2017, 1, 4), date(2017, 1, 5), date(2017, 1, 6), date(2017, 1, 9))
    regimes = np.array([0, 0, 0, 1], dtype=np.int8)
    forensic = drawdown_forensic(curve, trades, regimes=regimes, dates=dates)
    assert forensic["mdd_start_peak_date"] == "2017-01-05"
    assert forensic["trough_date"] == "2017-01-06"
    assert forensic["cause"] in {"A", "B", "C", "D", "E"}
    assert forensic["blocked_exit_trades_in_window"] >= 1


def test_structure_config_matches_frozen_spec():
    s9b = structure_config("S9-B")
    assert s9b["tier"] == 0.05
    assert s9b["throttle_new_per_signal_date"] == 1
    s9d = structure_config("S9-D")
    assert s9d["tier"] == 0.10
    assert s9d["max_positions"] == 10
    s1b = structure_config("S1-B")
    assert s1b["priority"] == "decile_balanced_round_robin"


def _trade(symbol: str, entry: str, exit: str, pnl: float, *, blocked: int):
    from app.backtest.engine import TradeRecord
    return TradeRecord(
        symbol=symbol,
        entry_date=entry,
        exit_date=exit,
        entry_price=10.0,
        exit_price=10.0,
        pnl_pct=pnl / 10000.0,
        duration=2,
        exit_reason="max_hold",
        pnl_amount=pnl,
        blocked_exit_days=blocked,
    )


def _mini_market(*, n_days: int, n_sym: int, price: float):
    from app.research.arena.trading_market import TradingMarket

    dates = tuple(date(2017, 1, 3) + timedelta(days=i) for i in range(n_days))
    symbols = tuple(f"{i:06d}.SZ" for i in range(n_sym))
    ones = np.ones((n_days, n_sym), dtype=np.float32) * price
    vol = np.full((n_days, n_sym), 1_000_000.0, dtype=np.float32)
    adj = np.ones((n_days, n_sym), dtype=np.float32)
    eligible = np.ones((n_days, n_sym), dtype=bool)
    listed = np.ones((n_days, n_sym), dtype=bool)
    st_known = np.ones((n_days, n_sym), dtype=bool)
    circ = np.linspace(10, 100, n_sym).astype(np.float32) * np.ones((n_days, 1), dtype=np.float32)
    selection = SelectionMarket(
        symbols=symbols,
        dates=dates,
        later_delisted=np.zeros(n_sym, dtype=bool),
        listed=listed,
        open=ones.copy(),
        high=ones * 1.01,
        low=ones * 0.99,
        close=ones.copy(),
        volume=vol,
        amount=vol * price,
        adj=adj,
        circ_mv=circ,
        st_known=st_known,
        eligible=eligible,
        universe_sha="test",
        peak_rss_mb=1.0,
        leak=False,
    )
    lifetimes = [
        InstrumentLifetime(
            symbol=symbol,
            asset_type="stock",
            list_date=date(2010, 1, 1),
            delist_date=None,
            list_date_known=True,
            delist_date_known=True,
            names_known=True,
            risk_warnings=(),
            risk_warnings_known=True,
            list_date_source="authoritative",
            delist_date_source="authoritative",
        )
        for symbol in symbols
    ]
    return TradingMarket(
        selection=selection,
        up_limit=ones * 1.1,
        down_limit=ones * 0.9,
        st_risk=np.zeros((n_days, n_sym), dtype=bool),
        universe=HistoricalUniverse.from_lifetimes(lifetimes, includes_delisted=True),
        peak_rss_mb=1.0,
    )

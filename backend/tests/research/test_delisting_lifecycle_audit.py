"""Phase 3.7.2 delisting lifecycle audit tests. Synthetic only. No 5886 scan."""
from __future__ import annotations

from datetime import date
from inspect import getsource

import numpy as np

from app.research.arena.delisting_lifecycle_audit import (
    CLASS_A,
    CLASS_B,
    CLASS_C,
    CLASS_D,
    TARGET_COUNT,
    classify_exit_opportunity,
    detect_data_conflicts,
    economic_state_from_session,
    future_delist_leakage_in_gate,
    later_delisted_retained_in_members,
    pit_delist_visible,
    replay_sell_path,
    session_availability_state,
    stale_mark_accounting,
    zombie_targets_from_payload,
)
from app.research.arena.exitability_spec import FORBIDDEN_PREDICTORS
from app.research.arena.exitability_tail_gate_spec import GATE_FEATURES
from app.research.arena.trading_portfolio_v2 import simulate_portfolio_v2
from app.research.tushare.dynamic_universe import members_from_stock_basic
from tests.research.test_trading_arena_v2 import _mini_market


def _unresolved_payload() -> dict:
    symbols = [
        "000835.SZ", "600385.SH", "000673.SZ", "000585.SZ", "000687.SZ",
        "002473.SZ", "002260.SZ", "000502.SZ", "600695.SH", "600146.SH",
        "002464.SZ", "000613.SZ", "300178.SZ", "300312.SZ", "688555.SH",
        "002417.SZ", "300392.SZ", "300089.SZ",
    ]
    episodes = [
        {"symbol": sym, "entry_date": "2022-05-18", "unresolved": True, "entry_value": 1.0}
        for sym in symbols
    ]
    episodes.append({
        "symbol": "000835.SZ", "entry_date": "2022-03-16", "exit_date": "2022-04-27",
        "unresolved": False, "blocked_sessions": 2,
    })
    return {"top20_lock_episodes": episodes, "holdings_at_death": [
        {"symbol": "000835.SZ", "shares": 10300.0, "entry_date": "2022-05-18", "entry_price": 0.33},
    ]}


def test_target_population_exactly_18():
    rows = zombie_targets_from_payload(_unresolved_payload())
    assert len(rows) == TARGET_COUNT
    assert len({row["symbol"] for row in rows}) == 18
    assert rows[0]["shares"] == 10300.0


def test_last_daily_and_post_last_price_state():
    last = date(2022, 6, 1)
    later = date(2022, 6, 2)
    state = session_availability_state(
        day=later,
        has_daily_row=False,
        open_px=float("nan"),
        high=float("nan"),
        volume=float("nan"),
        sell_reason=None,
        suspended_interval=False,
        last_trading_day=last,
        delist_date=date(2022, 7, 1),
    )
    assert state == "POST_LAST_TRADING_DAY"
    delisted = session_availability_state(
        day=date(2022, 7, 1),
        has_daily_row=False,
        open_px=float("nan"),
        high=float("nan"),
        volume=float("nan"),
        sell_reason=None,
        suspended_interval=False,
        last_trading_day=last,
        delist_date=date(2022, 7, 1),
    )
    assert delisted == "POST_DELIST_DATE"
    assert delisted != "NO_DAILY_ROW"


def test_temporary_suspension_vs_final_exit():
    halt = session_availability_state(
        day=date(2022, 5, 10),
        has_daily_row=True,
        open_px=0.0,
        high=0.0,
        volume=0.0,
        sell_reason="sell_suspended",
        suspended_interval=True,
        last_trading_day=date(2022, 8, 1),
        delist_date=date(2022, 9, 1),
    )
    final = session_availability_state(
        day=date(2022, 8, 2),
        has_daily_row=False,
        open_px=float("nan"),
        high=float("nan"),
        volume=float("nan"),
        sell_reason=None,
        suspended_interval=False,
        last_trading_day=date(2022, 8, 1),
        delist_date=date(2022, 9, 1),
    )
    assert halt == "SUSPENDED"
    assert final == "POST_LAST_TRADING_DAY"
    assert economic_state_from_session(halt) == "TEMPORARILY_UNTRADABLE"
    assert economic_state_from_session(final) == "FINAL_EXCHANGE_EXIT"


def test_000835_retry_control_canonical_engine():
    """Intended exit -> limit-down -> pending -> retry -> tradable sell."""
    market = _mini_market(n_days=14, n_sym=1, price=10.0)
    for i in (7, 8):
        market.selection.open[i, 0] = 9.0
        market.selection.high[i, 0] = 9.0
        market.selection.low[i, 0] = 9.0
        market.selection.close[i, 0] = 9.0
        market.down_limit[i, 0] = 9.0
    fill_day = market.dates[2]
    path = replay_sell_path(
        market, symbol=market.symbols[0], entry_date=fill_day, hold_days=5,
        stop_after_first_allow=True,
    )
    assert path["intended_exit_date"] == market.dates[7].isoformat()
    assert path["intended_allowed"] is False
    assert "limit_down" in str(path["intended_reason"])
    assert path["first_real_exit_date"] == market.dates[9].isoformat()
    signal = np.zeros((14, 1), dtype=bool)
    signal[1, 0] = True
    result = simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=5, tier=0.05, max_positions=20,
        circ_mv=market.selection.circ_mv.astype(np.float64),
    )
    assert result.trades
    assert result.trades[0].blocked_exit_days == 2
    assert str(result.trades[0].exit_date) == market.dates[9].isoformat()


def test_no_future_delist_leakage():
    assert not future_delist_leakage_in_gate()
    assert "later_delisted" not in GATE_FEATURES
    assert "delist_date" not in GATE_FEATURES
    assert "later_delisted" in FORBIDDEN_PREDICTORS
    assert pit_delist_visible(date(2022, 1, 1), date(2023, 6, 1)) is False
    assert pit_delist_visible(date(2023, 6, 1), date(2023, 6, 1)) is True


def test_later_delisted_retained():
    assert later_delisted_retained_in_members()
    text = getsource(members_from_stock_basic)
    assert "Do not drop delisted" in text


def test_stale_mark_accounting_separates_cash():
    sessions = [date(2022, 1, 4), date(2022, 1, 5), date(2022, 1, 6), date(2022, 1, 7)]
    out = stale_mark_accounting(
        last_close=0.35,
        shares=10000.0,
        last_daily=date(2022, 1, 4),
        sessions=sessions,
        through=date(2022, 1, 7),
    )
    assert out["stale_marked_mv"] == 3500.0
    assert out["stale_sessions_through"] == 3
    assert out["cash_value"] == 0.0
    assert out["liquidatable_value"] is None
    assert out["recovery_value"] == "RECOVERY_VALUE_UNKNOWN"


def test_deterministic_lifecycle_classification():
    assert classify_exit_opportunity(
        first_real_exit=date(2022, 6, 10),
        intended_exit_allowed=True,
        last_tradable=date(2022, 8, 1),
        delist_date=date(2022, 9, 1),
        evidence_complete=True,
    ) == CLASS_A
    assert classify_exit_opportunity(
        first_real_exit=date(2022, 6, 20),
        intended_exit_allowed=False,
        last_tradable=date(2022, 8, 1),
        delist_date=date(2022, 9, 1),
        evidence_complete=True,
    ) == CLASS_B
    assert classify_exit_opportunity(
        first_real_exit=None,
        intended_exit_allowed=False,
        last_tradable=date(2022, 8, 1),
        delist_date=date(2022, 9, 1),
        evidence_complete=True,
    ) == CLASS_C
    assert classify_exit_opportunity(
        first_real_exit=None,
        intended_exit_allowed=None,
        last_tradable=None,
        delist_date=None,
        evidence_complete=False,
    ) == CLASS_D


def test_data_conflict_detection():
    day = date(2022, 5, 10)
    conflicts = detect_data_conflicts(
        daily_dates={day, date(2022, 9, 2)},
        halt_days={day},
        basic_dates={day, date(2022, 5, 11)},
        limit_dates={day, date(2022, 5, 12)},
        delist_date=date(2022, 9, 1),
        last_daily=date(2022, 9, 2),
        resume_dates=[date(2022, 6, 1)],
        price_after_resume=False,
    )
    assert "daily_bar_during_full_suspension" in conflicts
    assert "daily_bar_after_official_delist_date" in conflicts
    assert "delist_date_before_final_trading_bar" in conflicts
    assert "daily_basic_without_daily" in conflicts
    assert "stk_limit_without_daily" in conflicts
    assert "resume_event_but_no_price_return" in conflicts
    clean = detect_data_conflicts(
        daily_dates={date(2022, 5, 10)},
        halt_days=set(),
        basic_dates={date(2022, 5, 10)},
        limit_dates={date(2022, 5, 10)},
        delist_date=date(2022, 9, 1),
        last_daily=date(2022, 8, 1),
        resume_dates=[],
        price_after_resume=True,
    )
    assert clean == []


def test_simulator_invalid_price_gap_untouched():
    text = getsource(simulate_portfolio_v2)
    assert "sell_invalid_price" in text
    assert "if not _finite_positive(price):" in text
    assert "pending_exit_reason" in text

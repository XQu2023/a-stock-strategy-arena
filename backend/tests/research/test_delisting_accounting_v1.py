"""Phase 3.8 delisting accounting tests. Synthetic + exact-18. No 5886 scan."""
from __future__ import annotations

import json
from datetime import date

import numpy as np

from app.research.arena.delisting_accounting_spec import (
    SEMANTIC_ID,
    SIZING_EQUITY,
    require_valid_spec,
    spec_sha256,
)
from app.research.arena.delisting_lifecycle_audit import TARGET_COUNT
from app.research.arena.exitability_spec import FORBIDDEN_PREDICTORS
from app.research.arena.exitability_tail_gate_spec import GATE_FEATURES
from app.research.arena.portfolio_accounting import (
    PositionView,
    assert_invariants,
    decompose_account,
)
from app.research.arena.position_lifecycle import (
    ACTIVE_TRADABLE,
    FINAL_EXCHANGE_EXIT,
    POST_DELIST_UNPRICED_ASSET,
    TEMPORARILY_UNTRADABLE,
    UNKNOWN_DATA_STATE,
    LifecycleEvidence,
    classify_lifecycle,
    settle_state,
    should_retry_exchange_sell,
    visible_delist_date,
)
from app.research.arena.trading_portfolio_v2 import simulate_portfolio_v2
from app.research.universe import HistoricalUniverse, InstrumentLifetime
from tests.research.test_trading_arena_v2 import _mini_market


def _evidence(**kwargs) -> LifecycleEvidence:
    defaults = dict(
        as_of=date(2022, 6, 1),
        stored_delist_date=date(2022, 6, 10),
        has_valid_daily=True,
        halted=False,
        listed=True,
    )
    defaults.update(kwargs)
    return LifecycleEvidence(**defaults)


def test_spec_frozen_and_sizing_equity_is_tradable_nav():
    spec = require_valid_spec()
    assert spec["semantic_id"] == SEMANTIC_ID
    assert spec["sizing_equity"] == SIZING_EQUITY == "TRADABLE_NAV"
    assert spec["sizing_excludes_post_delist_marks"] is True
    assert spec["realized_pnl_on_delist_transition"] is False
    assert len(spec_sha256()) == 64


def test_final_exchange_exit_transitions_without_cash_or_pnl():
    classified = classify_lifecycle(_evidence(as_of=date(2022, 6, 10), has_valid_daily=False))
    assert classified == FINAL_EXCHANGE_EXIT
    state, reason = settle_state(None, classified)
    assert state == POST_DELIST_UNPRICED_ASSET
    assert reason == "FINAL_EXCHANGE_EXIT_UNPRICED"
    snap = decompose_account(1000.0, [PositionView(
        shares=1000, last_mark=0.35, cost_basis=400.0, state=state, last_exchange_close=0.35,
    )])
    assert snap.cash == 1000.0
    assert snap.tradable_mark_value == 0.0
    assert snap.unpriced_residual_last_mark == 350.0
    assert snap.recovery_value_unknown_count == 1
    assert snap.liquidatable_value_known is False
    assert snap.tradable_exposure == 0.0
    assert not assert_invariants(snap)


def test_no_fake_realized_pnl_and_last_mark_preserved():
    state, reason = settle_state(None, FINAL_EXCHANGE_EXIT)
    pos = PositionView(shares=200, last_mark=1.5, cost_basis=300.0, state=state, last_exchange_close=1.5)
    snap = decompose_account(50.0, [pos])
    assert reason == "FINAL_EXCHANGE_EXIT_UNPRICED"
    assert snap.unpriced_residual_last_mark == 300.0
    assert snap.tradable_nav == 50.0
    assert snap.reference_nav == 350.0
    assert abs(snap.reference_nav - snap.tradable_nav - snap.unpriced_residual_last_mark) < 1e-9


def test_sizing_equity_excludes_unpriced_residual():
    snap = decompose_account(2000.0, [
        PositionView(shares=100, last_mark=10.0, cost_basis=1000.0, state=ACTIVE_TRADABLE),
        PositionView(
            shares=10000, last_mark=0.35, cost_basis=4000.0,
            state=POST_DELIST_UNPRICED_ASSET, last_exchange_close=0.35,
        ),
    ])
    assert snap.sizing_equity == snap.tradable_nav == 3000.0
    assert snap.unpriced_residual_last_mark == 3500.0
    assert snap.tradable_exposure == 1000.0 / 3000.0
    assert 3500.0 not in {snap.sizing_equity, snap.tradable_mark_value}


def test_unknown_lifecycle_fail_closed():
    state = classify_lifecycle(_evidence(as_of=date(2022, 6, 10), has_valid_daily=True))
    assert state == UNKNOWN_DATA_STATE
    assert state != ACTIVE_TRADABLE
    settled, _reason = settle_state(None, state)
    assert settled == UNKNOWN_DATA_STATE
    assert not should_retry_exchange_sell(settled)
    snap = decompose_account(10.0, [PositionView(
        shares=100, last_mark=2.0, cost_basis=100.0, state=settled,
    )])
    assert snap.tradable_mark_value == 0.0
    assert snap.unknown_lifecycle_last_mark == 200.0


def test_future_delist_invisible_before_event():
    stored = date(2022, 7, 1)
    assert visible_delist_date(date(2022, 6, 30), stored) is None
    before = classify_lifecycle(_evidence(
        as_of=date(2022, 6, 30), stored_delist_date=stored, has_valid_daily=True, listed=True,
    ))
    assert before == ACTIVE_TRADABLE
    assert "later_delisted" not in GATE_FEATURES
    assert "delist_date" not in GATE_FEATURES
    assert "later_delisted" in FORBIDDEN_PREDICTORS


def test_temporary_halt_remains_retryable():
    state = classify_lifecycle(_evidence(
        as_of=date(2022, 6, 1), stored_delist_date=date(2022, 9, 1),
        has_valid_daily=False, halted=True, listed=True,
    ))
    assert state == TEMPORARILY_UNTRADABLE
    assert should_retry_exchange_sell(state)
    settled, reason = settle_state(None, state)
    assert settled == TEMPORARILY_UNTRADABLE
    assert reason is None


def test_stk_limit_alone_does_not_prove_tradeability():
    state = classify_lifecycle(_evidence(
        has_valid_daily=False, listed=True, stk_limit_only=True,
        stored_delist_date=date(2022, 9, 1), as_of=date(2022, 6, 1),
    ))
    assert state != ACTIVE_TRADABLE
    assert state == TEMPORARILY_UNTRADABLE


def test_000835_temporary_block_then_real_sell():
    market = _mini_market(n_days=14, n_sym=1, price=10.0)
    for i in (7, 8):
        market.selection.open[i, 0] = 9.0
        market.selection.high[i, 0] = 9.0
        market.selection.low[i, 0] = 9.0
        market.selection.close[i, 0] = 9.0
        market.down_limit[i, 0] = 9.0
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
    assert result.trades[0].exit_reason != "FINAL_EXCHANGE_EXIT_UNPRICED"
    assert not any(
        row.get("n_unpriced", 0) for row in result.equity_curve
    )


def test_synthetic_delist_no_fictitious_sell():
    market = _mini_market(n_days=16, n_sym=1, price=10.0)
    lifetimes = [
        InstrumentLifetime(
            symbol=market.symbols[0],
            asset_type="stock",
            list_date=date(2010, 1, 1),
            delist_date=market.dates[10],
            list_date_known=True,
            delist_date_known=True,
            names_known=True,
            risk_warnings=(),
            risk_warnings_known=True,
            list_date_source="authoritative",
            delist_date_source="authoritative",
        ),
    ]
    market.universe = HistoricalUniverse.from_lifetimes(lifetimes, includes_delisted=True)
    for i in range(10, 16):
        market.selection.open[i, 0] = np.nan
        market.selection.high[i, 0] = np.nan
        market.selection.low[i, 0] = np.nan
        market.selection.close[i, 0] = np.nan
        market.selection.listed[i, 0] = False
    signal = np.zeros((16, 1), dtype=bool)
    signal[1, 0] = True
    cash_at_delist = []

    def hook(event):
        if event.get("event") == "eod" and event["date"] >= market.dates[10].isoformat():
            cash_at_delist.append(event)

    result = simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=20, tier=0.05, max_positions=20,
        circ_mv=market.selection.circ_mv.astype(np.float64), audit_hook=hook,
    )
    assert result.trades == []
    assert cash_at_delist
    first = cash_at_delist[0]
    last = cash_at_delist[-1]
    assert abs(first["cash"] - last["cash"]) < 1e-6
    assert first["n_unpriced"] == 1
    assert first["tradable_exposure"] == 0.0 or first["tradable_mark_value"] == 0.0
    assert first["unpriced_residual_last_mark"] > 0
    assert abs(first["reference_nav"] - first["tradable_nav"] - first["unpriced_residual_last_mark"]) < 0.05
    assert first["recovery_value_unknown_count"] == 1
    assert result.lifecycle_events
    assert result.lifecycle_events[0]["reason"] == "FINAL_EXCHANGE_EXIT_UNPRICED"
    assert result.lifecycle_events[0]["cash_delta"] == 0.0
    assert result.lifecycle_events[0]["realized_pnl"] is None


def test_exact_18_regression_from_lifecycle_artifact():
    from app.research.arena.delisting_accounting_run import regress_zombie
    from app.research.tushare.cache import ResearchCache

    path = ResearchCache.default().root / "audit" / "delisting_lifecycle_audit.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["targets"]
    assert len(rows) == TARGET_COUNT
    out = []
    for row in rows:
        delist = date.fromisoformat(row["official_delist_date"])
        item = regress_zombie(row, delist)
        out.append(item)
        assert item["state"] == POST_DELIST_UNPRICED_ASSET
        assert item["fictitious_sell"] is False
        assert item["cash_delta"] == 0.0
        assert item["realized_pnl"] is None
        assert item["recovery_value"] == "RECOVERY_VALUE_UNKNOWN"
        before = classify_lifecycle(LifecycleEvidence(
            as_of=date.fromisoformat(row["s1_entry_date"]),
            stored_delist_date=delist,
            has_valid_daily=True,
            listed=True,
        ))
        assert before != POST_DELIST_UNPRICED_ASSET
    residual = sum(item["unpriced_residual_last_mark"] for item in out)
    assert abs(residual - 57275.0) < 1.0
    snap = decompose_account(2621.71, [
        PositionView(
            shares=float(row["shares"]),
            last_mark=float(row["stale_mark"]["last_close"]),
            cost_basis=float(row.get("entry_value") or 0),
            state=POST_DELIST_UNPRICED_ASSET,
            last_exchange_close=float(row["stale_mark"]["last_close"]),
        )
        for row in rows
    ])
    assert snap.tradable_exposure == 0.0
    assert snap.unpriced_asset_count == 18
    assert snap.recovery_value_unknown_count == 18
    assert not assert_invariants(snap)

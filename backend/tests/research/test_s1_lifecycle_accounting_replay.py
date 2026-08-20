"""Phase 3.8.1 S1 lifecycle-accounting replay tests. Synthetic only. No 5886 scan."""
from __future__ import annotations

from datetime import date
from inspect import getsource

import numpy as np

from app.research.arena.exitability_spec import FORBIDDEN_PREDICTORS
from app.research.arena.exitability_tail_gate_spec import GATE_FEATURES
from app.research.arena.portfolio_accounting import (
    PositionView,
    assert_invariants,
    decompose_account,
)
from app.research.arena.position_lifecycle import (
    DELISTING_PROCESS_TRADABLE,
    POST_DELIST_UNPRICED_ASSET,
    visible_delist_date,
)
from app.research.arena.s1_lifecycle_accounting_replay import LeanTrace, _replay_s1
from app.research.arena.s1_lifecycle_accounting_replay_spec import (
    ACCOUNTING_SHA,
    CLASSIFICATION_PRIORITY,
    OLD_DEAD_BOOK_START,
    classify_replay,
    require_valid_spec,
)
from app.research.arena.trading_portfolio_v2 import simulate_portfolio_v2
from app.research.arena.trading_spec_v2 import structure_config
from app.research.universe import HistoricalUniverse, InstrumentLifetime
from tests.research.test_trading_arena_v2 import _mini_market


def _delist(market, *, asset_id: int, from_day: int) -> None:
    lifetimes = []
    for j, symbol in enumerate(market.symbols):
        lifetimes.append(InstrumentLifetime(
            symbol=symbol,
            asset_type="stock",
            list_date=date(2010, 1, 1),
            delist_date=market.dates[from_day] if j == asset_id else None,
            list_date_known=True,
            delist_date_known=True,
            names_known=True,
            risk_warnings=(),
            risk_warnings_known=True,
            list_date_source="authoritative",
            delist_date_source="authoritative",
        ))
    market.universe = HistoricalUniverse.from_lifetimes(lifetimes, includes_delisted=True)
    n_days = len(market.dates)
    for i in range(from_day, n_days):
        market.selection.open[i, asset_id] = np.nan
        market.selection.high[i, asset_id] = np.nan
        market.selection.low[i, asset_id] = np.nan
        market.selection.close[i, asset_id] = np.nan
        market.selection.listed[i, asset_id] = False


def _metrics(*, cagr: float, mdd: float, post_death_fills: int = 0) -> dict:
    return {"cagr": cagr, "tradable_nav_mdd": mdd, "post_death_fills": post_death_fills}


def test_classification_frozen_before_nav():
    spec = require_valid_spec()
    assert spec["classification_frozen_before_nav"] is True
    assert tuple(spec["classification_priority"]) == CLASSIFICATION_PRIORITY == ("E", "C", "A", "D", "B")
    assert spec["old_dead_book_start"] == OLD_DEAD_BOOK_START
    assert spec["accounting_spec_sha256"] == ACCOUNTING_SHA
    assert spec["s9_replay"] == "forbidden"
    assert spec["not_trading_arena_v3"] is True


def test_classify_e_c_a_d_b_without_nav_lookup():
    spec = require_valid_spec()
    assert classify_replay(
        spec, pit_violations=1, sizing_violations=0, accounting_violations=0, incomplete=False,
        g0=_metrics(cagr=0.1, mdd=0.1, post_death_fills=1),
        g1=_metrics(cagr=0.1, mdd=0.1), g2=_metrics(cagr=0.1, mdd=0.1),
        edge_retention_g1=1.0, edge_retention_g2=1.0, l4_reduction_g1=1.0, l4_reduction_g2=1.0,
    ) == "E"
    assert classify_replay(
        spec, pit_violations=0, sizing_violations=0, accounting_violations=0, incomplete=False,
        g0=_metrics(cagr=0.05, mdd=0.20, post_death_fills=3),
        g1=_metrics(cagr=0.06, mdd=0.19), g2=_metrics(cagr=0.06, mdd=0.18),
        edge_retention_g1=0.9, edge_retention_g2=0.9, l4_reduction_g1=0.6, l4_reduction_g2=0.6,
    ) == "C"
    assert classify_replay(
        spec, pit_violations=0, sizing_violations=0, accounting_violations=0, incomplete=False,
        g0=_metrics(cagr=-0.2, mdd=0.8, post_death_fills=0),
        g1=_metrics(cagr=0.05, mdd=0.20), g2=_metrics(cagr=-0.1, mdd=0.7),
        edge_retention_g1=0.80, edge_retention_g2=0.1, l4_reduction_g1=0.60, l4_reduction_g2=0.1,
    ) == "A"
    assert classify_replay(
        spec, pit_violations=0, sizing_violations=0, accounting_violations=0, incomplete=False,
        g0=_metrics(cagr=-0.4, mdd=0.9, post_death_fills=0),
        g1=_metrics(cagr=-0.3, mdd=0.8), g2=_metrics(cagr=-0.2, mdd=0.7),
        edge_retention_g1=0.9, edge_retention_g2=0.9, l4_reduction_g1=0.9, l4_reduction_g2=0.9,
    ) == "D"
    assert classify_replay(
        spec, pit_violations=0, sizing_violations=0, accounting_violations=0, incomplete=False,
        g0=_metrics(cagr=-0.2, mdd=0.8, post_death_fills=2),
        g1=_metrics(cagr=0.05, mdd=0.25), g2=_metrics(cagr=0.02, mdd=0.40),
        edge_retention_g1=0.10, edge_retention_g2=0.10, l4_reduction_g1=0.10, l4_reduction_g2=0.10,
    ) == "B"


def test_s1_structure_and_thresholds_untouched():
    cfg = structure_config("S1-A")
    assert cfg["priority"] == "smallest_first"
    assert abs(float(cfg["tier"]) - 0.05) < 1e-12
    text = getsource(simulate_portfolio_v2)
    assert "equity_before = cash + _tradable_market_value()" in text
    assert "len(positions) >= max_positions" not in text


def test_delisting_process_mark_separated_from_residual():
    snap = decompose_account(100.0, [
        PositionView(shares=10, last_mark=2.0, cost_basis=20.0, state=DELISTING_PROCESS_TRADABLE),
        PositionView(
            shares=10, last_mark=3.0, cost_basis=30.0,
            state=POST_DELIST_UNPRICED_ASSET, last_exchange_close=3.0,
        ),
    ])
    assert snap.delisting_process_mark_value == 20.0
    assert snap.unpriced_residual_last_mark == 30.0
    assert snap.tradable_nav == 120.0
    assert snap.sizing_equity == 120.0
    assert snap.tradable_exposure == 20.0 / 120.0
    assert not assert_invariants(snap)


def test_g0_lifecycle_transition_excludes_residual_from_exposure_and_sizing():
    market = _mini_market(n_days=18, n_sym=2, price=10.0)
    _delist(market, asset_id=0, from_day=10)
    signal = np.zeros((18, 2), dtype=bool)
    signal[1, 0] = True
    signal[12, 1] = True
    fills: list[dict] = []

    def hook(event):
        if event.get("event") == "fill":
            fills.append(event)
        if event.get("event") == "eod" and event["date"] >= market.dates[10].isoformat():
            assert event["tradable_exposure"] <= 1.0 + 1e-9
            if event["n_unpriced"] == 1 and event.get("n_tradable", 0) == 0:
                assert event["tradable_mark_value"] == 0.0
                assert abs(event["tradable_nav"] - event["cash"]) < 1e-6
                assert event["unpriced_residual_last_mark"] > 0
                assert abs(event["sizing_equity"] - event["tradable_nav"]) < 1e-9

    result = simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=20, tier=0.05, max_positions=20,
        circ_mv=market.selection.circ_mv.astype(np.float64), audit_hook=hook,
    )
    assert result.lifecycle_events
    assert result.lifecycle_events[0]["reason"] == "FINAL_EXCHANGE_EXIT_UNPRICED"
    assert result.lifecycle_events[0]["cash_delta"] == 0.0
    assert result.lifecycle_events[0]["realized_pnl"] is None
    assert result.lifecycle_events[0]["entry_date"]
    assert all(str(getattr(t, "exit_reason", "")) != "FINAL_EXCHANGE_EXIT_UNPRICED" for t in result.trades)
    delist_iso = market.dates[10].isoformat()
    around = [row for row in result.equity_curve if row["date"] >= delist_iso]
    assert around
    assert abs(around[0]["cash"] - result.equity_curve[8]["cash"]) < 1e-6
    assert around[0]["n_unpriced"] == 1
    assert around[0]["tradable_exposure"] == 0.0
    second = [row for row in fills if row["symbol"] == market.symbols[1]]
    assert second, "G0 must be able to resume buying after residual is excluded from exposure"
    buy = second[0]
    assert abs(buy["allocation"] - buy["tradable_nav_before"] * 0.05) < 1e-6
    assert abs(buy["allocation"] - buy["reference_nav_before"] * 0.05) > 1e-4
    assert buy["n_unpriced"] == 1
    assert buy["tradable_nav_before"] < buy["reference_nav_before"]


def test_cash_unchanged_at_transition_and_no_fake_sell():
    market = _mini_market(n_days=16, n_sym=1, price=10.0)
    _delist(market, asset_id=0, from_day=10)
    signal = np.zeros((16, 1), dtype=bool)
    signal[1, 0] = True
    result = simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=20, tier=0.05, max_positions=20,
        circ_mv=market.selection.circ_mv.astype(np.float64),
    )
    assert result.trades == []
    pre = next(row for row in result.equity_curve if row["date"] == market.dates[9].isoformat())
    post = next(row for row in result.equity_curve if row["date"] == market.dates[10].isoformat())
    assert abs(pre["cash"] - post["cash"]) < 1e-9
    assert post["n_unpriced"] == 1
    assert post["tradable_exposure"] == 0.0
    assert abs(post["reference_nav"] - post["tradable_nav"] - post["unpriced_residual_last_mark"]) < 1e-6
    assert post["recovery_value_unknown_count"] == 1


def test_g0_g1_g2_deterministic_mini_replay():
    market = _mini_market(n_days=8, n_sym=3, price=10.0)
    signal = np.zeros((8, 3), dtype=bool)
    signal[1, :] = True
    reject = np.zeros((8, 3), dtype=bool)
    reject[1, 0] = True
    circ = market.selection.circ_mv.astype(np.float64)
    g0 = _replay_s1(market, signal, gate_reject=None, circ=circ, audit_hook=None)
    g1 = _replay_s1(market, signal, gate_reject=reject, circ=circ, audit_hook=None)
    g2 = _replay_s1(market, signal, gate_reject=reject, circ=circ, audit_hook=None)
    g0_names = {t.symbol for t in g0.trades}
    g1_names = {t.symbol for t in g1.trades}
    assert market.symbols[0] in g0_names
    assert market.symbols[0] not in g1_names
    assert {t.symbol for t in g2.trades} == g1_names
    assert g0.capacity["RISK_GATE"] == 0
    assert g1.capacity["RISK_GATE"] >= 1


def test_fill_sizing_uses_tradable_nav_not_reference():
    market = _mini_market(n_days=6, n_sym=1, price=10.0)
    signal = np.zeros((6, 1), dtype=bool)
    signal[1, 0] = True
    trace = LeanTrace()
    simulate_portfolio_v2(
        market, signal, selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=5, tier=0.05, max_positions=20,
        circ_mv=market.selection.circ_mv.astype(np.float64), audit_hook=trace,
    )
    assert trace.fills
    row = trace.fills[0]
    assert abs(row["allocation"] - row["tradable_nav_before"] * 0.05) < 1e-6
    assert trace.sizing_violations == 0
    assert trace.accounting_violations == 0
    last = trace.days[-1]
    assert abs(last["reference_nav"] - last["tradable_nav"] - last["unpriced_residual_last_mark"]) < 1e-6


def test_pit_no_future_delist_and_no_later_delisted_predictor():
    assert visible_delist_date(date(2022, 6, 30), date(2022, 7, 1)) is None
    assert "later_delisted" in FORBIDDEN_PREDICTORS
    assert "later_delisted" not in GATE_FEATURES
    assert "delist_date" not in GATE_FEATURES
    from app.research.arena.position_lifecycle import classify_lifecycle
    assert "as_of < stored_delist" in getsource(visible_delist_date)
    assert "later_delisted" not in getsource(simulate_portfolio_v2)
    assert "later_delisted" not in getsource(classify_lifecycle)

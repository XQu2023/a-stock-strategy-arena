"""Exitability Tail-Gate V1 tests. Synthetic markets only. No 5886 scan."""
from __future__ import annotations

from inspect import getsource

import numpy as np
import pytest

from app.research.arena.exitability_features import _rolling_sum, _sessions_listed
from app.research.arena.exitability_labels import collect_fill_eligible
from app.research.arena.exitability_models import design_matrix, fit_l2_logistic, predict_proba
from app.research.arena.exitability_session import buy_allowed, session_flags
from app.research.arena.exitability_spec import (
    FORBIDDEN_PREDICTORS,
    FORWARD_YEARS,
    TRAIN_YEARS,
)
from app.research.arena.exitability_tail_gate_run import (
    _spec_payload,
    run_study,
)
from app.research.arena.exitability_tail_gate_spec import (
    G1_PERCENTILE,
    G2_PERCENTILE,
    GATE_FEATURES,
    HYGIENE_DROPPED,
    S1_REP,
    S9_REP,
    SPEC_PATH,
    frozen_thresholds,
    require_valid_spec,
    spec_sha256,
    validate_spec,
    write_spec,
)
from app.research.arena.selection_features import lagged_return
from app.research.arena.trading_market import align_members_to_symbols, load_trading_market
from app.research.arena.trading_portfolio_v2 import simulate_portfolio_v2
from app.research.arena.trading_spec_v2 import LOT_SIZE, MAX_EXPOSURE
from tests.research.test_trading_arena_v2 import _mini_market


def _rows(n: int, *, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    rows: dict[str, np.ndarray] = {}
    for name in GATE_FEATURES:
        rows[name] = rng.normal(size=n)
    rows["board"] = np.array(["main"] * n, dtype=object)
    rows["selector"] = np.array(["S9"] * (n // 2) + ["S1"] * (n - n // 2), dtype=object)
    rows["st_status_d"] = np.array(["normal"] * n, dtype=object)
    return rows


def _payload() -> dict:
    return _spec_payload(t1=0.12, t2=0.25, train_missing_suspend=1.0)


def test_common_model_and_hygiene_drop():
    assert "sessions_since_suspend" not in GATE_FEATURES
    assert HYGIENE_DROPPED == ("sessions_since_suspend",)
    src = getsource(run_study)
    assert src.count("fit_l2_logistic(") == 1
    assert "xgboost" not in src.lower()
    assert "lightgbm" not in src.lower()
    assert "random forest" not in src.lower()
    assert S9_REP["structure"] == "S9-A"
    assert S1_REP["structure"] == "S1-A"


def test_train_forward_split_is_true_time():
    assert max(TRAIN_YEARS) == 2021
    assert min(FORWARD_YEARS) == 2022
    assert TRAIN_YEARS.isdisjoint(FORWARD_YEARS)
    src = getsource(run_study)
    assert "years <= 2021" in src
    assert "years >= 2022" in src
    assert "train = years <= 2021" in src


def test_g1_g2_are_exactly_training_top_decile_and_top_5pct():
    p = np.linspace(0.0, 1.0, 10_000)
    t1, t2 = frozen_thresholds(p)
    assert G1_PERCENTILE == 0.90
    assert G2_PERCENTILE == 0.95
    assert abs(float((p >= t1).mean()) - 0.10) < 0.002
    assert abs(float((p >= t2).mean()) - 0.05) < 0.002
    src = getsource(run_study)
    assert src.count("frozen_thresholds(") == 1
    assert "quantile" in getsource(frozen_thresholds)
    assert "range(2022" not in getsource(frozen_thresholds)
    assert _payload()["annual_threshold_recalculation"] == "forbidden"


def test_frozen_numeric_thresholds_do_not_recompute_by_year(tmp_path):
    payload = _payload()
    path = tmp_path / "exitability_tail_gate_v1_spec.json"
    sha1 = write_spec(payload, path)
    sha2 = write_spec(payload, path)
    assert sha1 == sha2
    mutated = dict(payload)
    mutated["gates"] = dict(payload["gates"])
    mutated["gates"]["G1"] = dict(payload["gates"]["G1"])
    mutated["gates"]["G1"]["threshold"] = 0.99
    with pytest.raises(RuntimeError, match="already frozen"):
        write_spec(mutated, path)
    loaded = require_valid_spec(path)
    assert loaded["gates"]["G1"]["threshold"] == 0.12
    assert loaded["gates"]["G2"]["threshold"] == 0.25
    assert loaded["common_model"] is True
    assert loaded["separate_s9_s1_models"] == "forbidden"


def test_spec_rejects_separate_models_and_extra_percentiles():
    payload = _payload()
    bad = dict(payload)
    bad["separate_s9_s1_models"] = "allowed"
    assert "separate models must be forbidden" in validate_spec(bad)
    bad2 = dict(payload)
    bad2["gates"] = dict(payload["gates"])
    bad2["gates"]["G1"] = dict(payload["gates"]["G1"])
    bad2["gates"]["G1"]["train_percentile"] = 0.08
    assert "G1 percentile mutated" in validate_spec(bad2)


def test_symbol_based_limit_join_and_no_ticker_cap():
    from types import SimpleNamespace

    members = [SimpleNamespace(symbol="000001.SZ"), SimpleNamespace(symbol="002827.SZ")]
    aligned = align_members_to_symbols(members, ("002827.SZ", "000001.SZ"))
    assert [item.symbol for item in aligned] == ["002827.SZ", "000001.SZ"]
    text = getsource(load_trading_market)
    assert "align_members_to_symbols" in text
    assert "limit_tasks[task.symbol]" in text
    sim = getsource(simulate_portfolio_v2)
    assert "len(positions) >= max_positions" not in sim
    assert LOT_SIZE == 100
    assert MAX_EXPOSURE == 1.0


def test_gate_rejects_before_fill_and_blocked_cash_unchanged():
    market = _mini_market(n_days=12, n_sym=2, price=10.0)
    signal = np.zeros((12, 2), dtype=bool)
    signal[1] = True
    reject = np.zeros((12, 2), dtype=bool)
    reject[1, 0] = True
    gated = simulate_portfolio_v2(
        market, signal, selector="S9", structure_id="S9-A", priority="s9_intensity",
        max_hold_days=20, tier=0.05, max_positions=20,
        rank_keys=(np.zeros((12, 2)),), gate_reject=reject,
    )
    assert gated.capacity["RISK_GATE"] >= 1
    assert gated.capacity["MAX_POSITIONS"] == 0
    blocked_m = _mini_market(n_days=12, n_sym=1, price=10.0)
    one = np.zeros((12, 1), dtype=bool)
    one[1, 0] = True
    blocked_m.selection.open[7, 0] = 9.0
    blocked_m.selection.high[7, 0] = 9.0
    blocked_m.selection.low[7, 0] = 9.0
    blocked_m.selection.close[7, 0] = 9.0
    eod = []

    def hook(event):
        if event.get("event") == "eod":
            eod.append(event)

    blocked = simulate_portfolio_v2(
        blocked_m, one, selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=5, tier=0.05, max_positions=20,
        circ_mv=blocked_m.selection.circ_mv.astype(np.float64), audit_hook=hook,
    )
    day = next(row for row in eod if row["date"] == blocked_m.dates[7].isoformat())
    prior = next(row for row in eod if row["date"] == blocked_m.dates[6].isoformat())
    assert day["n_positions"] == 1
    assert day["n_blocked"] == 1
    assert day["cash"] == prior["cash"]
    assert blocked.trades[0].blocked_exit_days >= 1
    assert all(row["exposure"] <= 1.0 + 1e-9 for row in blocked.equity_curve)


def test_lot_size_and_100pct_exposure_still_bind():
    expensive = _mini_market(n_days=8, n_sym=1, price=80.0)
    sig = np.zeros((8, 1), dtype=bool)
    sig[1, 0] = True
    lots = simulate_portfolio_v2(
        expensive, sig, selector="S9", structure_id="S9-A", priority="s9_intensity",
        max_hold_days=20, tier=0.05, max_positions=20, initial_capital=10000.0,
        rank_keys=(np.zeros((8, 1)),),
    )
    assert lots.capacity["LOT_TOO_SMALL"] == 1
    cheap = _mini_market(n_days=8, n_sym=21, price=1.0)
    wide = np.zeros((8, 21), dtype=bool)
    wide[0] = True
    exp = simulate_portfolio_v2(
        cheap, wide, selector="S1", structure_id="S1-A", priority="smallest_first",
        max_hold_days=20, tier=0.05, max_positions=20,
        circ_mv=cheap.selection.circ_mv.astype(np.float64),
    )
    assert exp.capacity["EXPOSURE_LIMIT"] >= 1
    assert all(row["exposure"] <= 1.0 + 1e-9 for row in exp.equity_curve)


def test_pit_cutoff_future_returns_and_limit_down_invisible():
    close = np.linspace(10, 20, 40).reshape(40, 1)
    alt = close.copy()
    alt[10:] *= 2.0
    a = lagged_return(close, 5)
    b = lagged_return(alt, 5)
    assert np.allclose(a[9], b[9], equal_nan=True)
    assert not np.allclose(a[14], b[14], equal_nan=True)
    down = np.zeros((30, 1), dtype=bool)
    base = _rolling_sum(down, 5)
    down[20, 0] = True
    poisoned = _rolling_sum(down, 5)
    assert base[10, 0] == poisoned[10, 0]
    assert poisoned[20, 0] == 1


def test_future_st_suspend_delist_and_blocked_count_are_invisible():
    st = np.zeros((30, 1), dtype=bool)
    a = _rolling_sum(st, 5)
    st[22, 0] = True
    b = _rolling_sum(st, 5)
    assert a[8, 0] == b[8, 0]
    halt = np.zeros((30, 1), dtype=bool)
    h0 = _rolling_sum(halt, 5)
    halt[18, 0] = True
    h1 = _rolling_sum(halt, 5)
    assert h0[10, 0] == h1[10, 0]
    listed = np.ones((12, 2), dtype=bool)
    age = _sessions_listed(listed)
    assert age[0, 1] == 1
    for name in (
        "later_delisted", "future_delist", "future_st", "future_suspend",
        "blocked_sell_sessions", "label", "root_cause",
    ):
        assert name in FORBIDDEN_PREDICTORS
        assert name not in GATE_FEATURES


def test_later_delisted_names_remain_in_universe():
    market = _mini_market(n_days=10, n_sym=3, price=10.0)
    market.selection.later_delisted[2] = True
    signal = np.zeros((10, 3), dtype=bool)
    signal[1] = True
    buy_ok = buy_allowed(session_flags(market))
    _i, j = collect_fill_eligible(signal, buy_ok)
    assert 2 in j.tolist()


def test_deterministic_scoring_gate_and_forward_replay():
    rows = _rows(240, seed=7)
    y = (rows["mdd_20"] < np.median(rows["mdd_20"])).astype(np.float64)
    x1, _names, means, stds = design_matrix(rows, continuous=GATE_FEATURES)
    w1 = fit_l2_logistic(x1, y)
    p1 = predict_proba(x1, w1)
    x2, _, _, _ = design_matrix(rows, train_mean=means, train_std=stds, continuous=GATE_FEATURES)
    w2 = fit_l2_logistic(x2, y)
    p2 = predict_proba(x2, w2)
    assert np.allclose(p1, p2)
    t1a, t2a = frozen_thresholds(p1)
    t1b, t2b = frozen_thresholds(p1)
    assert t1a == t1b and t2a == t2b
    g1 = p1 >= t1a
    assert g1.sum() == (p1 >= t1b).sum()
    market = _mini_market(n_days=10, n_sym=6, price=10.0)
    signal = np.zeros((10, 6), dtype=bool)
    signal[1] = True
    reject = np.zeros((10, 6), dtype=bool)
    reject[1, :2] = True
    kwargs = dict(
        selector="S9", structure_id="S9-A", priority="s9_intensity",
        max_hold_days=20, tier=0.05, max_positions=20,
        rank_keys=(np.zeros((10, 6)),), gate_reject=reject,
    )
    a = simulate_portfolio_v2(market, signal, **kwargs)
    b = simulate_portfolio_v2(market, signal, **kwargs)
    assert a.capacity["fills"] == b.capacity["fills"]
    assert a.capacity["RISK_GATE"] == b.capacity["RISK_GATE"]
    assert [t.symbol for t in a.trades] == [t.symbol for t in b.trades]


def test_production_spec_if_present_stays_frozen():
    if not SPEC_PATH.exists():
        return
    spec = require_valid_spec()
    assert spec["common_model"] is True
    assert spec["gates"]["G1"]["train_percentile"] == 0.90
    assert spec["gates"]["G2"]["train_percentile"] == 0.95
    assert isinstance(spec["gates"]["G1"]["threshold"], (int, float))
    assert isinstance(spec["gates"]["G2"]["threshold"], (int, float))
    assert len(spec_sha256()) == 64

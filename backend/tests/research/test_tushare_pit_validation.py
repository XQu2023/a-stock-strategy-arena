"""Independent interior-cutoff PIT validation. Does not change Stage B/Gate/strategy."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import polars as pl

from app.research import gate as gate_mod
from app.research.gate import BLOCKING_REASONS
from app.research.tushare import runner as runner_mod
from app.research.tushare.audit import pit_poison_test
from app.research.tushare.mapping import RESEARCH_START_DATE, adj_factor_events
from app.research.tushare.pit_validation import (
    FROZEN_STAGE_B_END,
    FROZEN_STAGE_B_START,
    aggregate_cutoff_results,
    independent_pit_verdict,
    poison_symbols_after,
    select_interior_cutoffs,
)
from app.research.tushare.runner import study_window


def _events(rows: list[tuple[str, date, float]]) -> pl.DataFrame:
    return pl.DataFrame({
        "symbol": [row[0] for row in rows],
        "trade_date": [row[1] for row in rows],
        "ex_factor": [row[2] for row in rows],
    })


def _ohlcv(symbol: str, days: list[date], raw: float = 10.0) -> pl.DataFrame:
    return pl.DataFrame({
        "symbol": [symbol] * len(days),
        "date": days,
        "open": [raw] * len(days),
        "high": [raw] * len(days),
        "low": [raw] * len(days),
        "close": [raw] * len(days),
        "raw_close": [raw] * len(days),
        "volume": [1000.0] * len(days),
    })


def test_poison_selector_finds_future_adj_factor_change():
    events = _events([
        ("600000.SH", date(2018, 6, 1), 1.1),
        ("600000.SH", date(2023, 5, 4), 1.2),
        ("000001.SZ", date(2018, 3, 1), 1.05),
    ])
    found = poison_symbols_after(
        events, cutoff=date(2019, 6, 3), horizon=date(2026, 8, 18),
        symbols=["600000.SH", "000001.SZ"],
    )
    assert found == ["600000.SH"]
    none = poison_symbols_after(
        events, cutoff=date(2024, 1, 2), horizon=date(2026, 8, 18),
    )
    assert none == []


def test_tested_zero_cannot_pass():
    assert independent_pit_verdict(tested=0, mismatch_count=0, poison_visible=True) == "NOT_TESTED"
    result = pit_poison_test(
        pl.DataFrame(), pl.DataFrame(),
        symbols=[], cutoff=date(2019, 6, 3), later=date(2026, 8, 18),
    )
    assert result["tested"] == 0
    assert result["verdict"] == "NOT_TESTED"
    assert result["pass"] is False


def test_poison_visible_false_cannot_pass():
    assert independent_pit_verdict(tested=3, mismatch_count=0, poison_visible=False) != "PASS"
    assert independent_pit_verdict(tested=3, mismatch_count=0, poison_visible=False) == "FAIL"


def test_mismatch_must_fail():
    assert independent_pit_verdict(tested=2, mismatch_count=1, poison_visible=True) == "FAIL"


def test_zero_mismatch_real_poison_tested_passes():
    days = [date(2019, 1, 2), date(2019, 1, 3), date(2019, 1, 4)]
    ohlcv = _ohlcv("600000.SH", days)
    events = adj_factor_events(pl.DataFrame({
        "ts_code": ["600000.SH", "600000.SH"],
        "trade_date": ["20190102", "20190104"],
        "adj_factor": [1.0, 2.0],
    }))
    result = pit_poison_test(
        ohlcv, events, symbols=["600000.SH"],
        cutoff=date(2019, 1, 3), later=date(2019, 1, 4),
    )
    assert result["tested"] > 0
    assert result["mismatches"] == []
    assert result["poison_visible"] is True
    assert result["verdict"] == "PASS"
    assert independent_pit_verdict(
        tested=result["tested"],
        mismatch_count=len(result["mismatches"]),
        poison_visible=True,
    ) == "PASS"


def test_multi_cutoff_aggregation():
    pass_one = {
        "cutoff": "2019-06-03",
        "tested": 2,
        "tested_symbols": ["AAA", "BBB"],
        "mismatches": [],
        "poison_visible": True,
        "verdict": "PASS",
    }
    pass_two = {
        "cutoff": "2022-06-01",
        "tested": 3,
        "tested_symbols": ["AAA", "CCC", "DDD"],
        "mismatches": [],
        "poison_visible": True,
        "verdict": "PASS",
    }
    fail = {
        "cutoff": "2024-01-02",
        "tested": 1,
        "tested_symbols": ["EEE"],
        "mismatches": ["EEE"],
        "poison_visible": True,
        "verdict": "FAIL",
    }
    empty = {
        "cutoff": "2018-01-02",
        "tested": 0,
        "tested_symbols": [],
        "mismatches": [],
        "poison_visible": False,
        "verdict": "NOT_TESTED",
    }
    all_pass = aggregate_cutoff_results([pass_one, pass_two])
    assert all_pass["verdict"] == "PASS"
    assert all_pass["tested"] == 5
    assert all_pass["poison_visible"] is True
    assert len(all_pass["tested_symbol_cutoff_pairs"]) == 5
    mixed_fail = aggregate_cutoff_results([pass_one, fail])
    assert mixed_fail["verdict"] == "FAIL"
    assert mixed_fail["mismatches"] == [{"symbol": "EEE", "cutoff": "2024-01-02"}]
    none = aggregate_cutoff_results([empty])
    assert none["verdict"] == "NOT_TESTED"
    assert none["pass"] is False


def test_interior_cutoffs_are_real_sessions_with_future_poison():
    trading = [date(2017, 1, 3) + timedelta(days=offset) for offset in range(0, 400, 7)]
    trading += [date(2021, 6, 1), date(2024, 3, 1), date(2026, 8, 18)]
    trading = sorted(set(trading))
    events = _events([
        ("600000.SH", date(2018, 6, 5), 1.1),
        ("600000.SH", date(2022, 1, 4), 1.2),
        ("600000.SH", date(2025, 2, 10), 1.15),
        ("000001.SZ", date(2020, 3, 2), 1.08),
        ("000001.SZ", date(2024, 9, 2), 1.09),
    ])
    choices = select_interior_cutoffs(
        events,
        trading,
        window_start=date(2017, 1, 1),
        window_end=date(2026, 8, 18),
        symbols=["600000.SH", "000001.SZ"],
        n=3,
        min_history=2,
        min_future=2,
    )
    assert len(choices) == 3
    assert choices[0].cutoff < choices[1].cutoff < choices[2].cutoff
    assert date(2026, 8, 18) not in {item.cutoff for item in choices}
    assert all(item.poison_symbols for item in choices)
    assert all(item.cutoff in trading for item in choices)


def test_stage_b_window_and_research_start_unchanged():
    assert date(2017, 1, 1) == FROZEN_STAGE_B_START
    assert date(2017, 1, 1) == RESEARCH_START_DATE
    assert date(2026, 8, 18) == FROZEN_STAGE_B_END
    start, end = study_window("B", [date(2017, 1, 3), date(2026, 8, 18)])
    assert start == date(2017, 1, 1)
    assert end == date(2026, 8, 18)
    runner_src = Path(runner_mod.__file__).read_text(encoding="utf-8")
    assert "RESEARCH_START_DATE" in runner_src


def test_gate_unchanged_by_independent_pit():
    source = Path(gate_mod.__file__).read_text(encoding="utf-8")
    assert "RESEARCH_START_DATE" not in source
    assert "pit_validation" not in source
    assert "UNKNOWN_ST_STATUS" in BLOCKING_REASONS


def test_strategy_unchanged_by_independent_pit():
    from app.backtest import strategy as backtest_strategy
    from app.strategy import engine as strategy_engine

    for module in (backtest_strategy, strategy_engine):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "pit_validation" not in source
        assert "RESEARCH_START_DATE" not in source
        assert "FROZEN_STAGE_B_END" not in source

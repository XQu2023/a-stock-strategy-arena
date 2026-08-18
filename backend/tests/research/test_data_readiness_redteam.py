"""Phase 1.3 red team: Data Readiness Gate on the canonical engine.

Does not modify Phase 1.1 assertion functions. New pills only.
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest

from app.backtest.engine import BacktestEngine
from app.backtest.matrix import build_market_matrix
from app.backtest.strategy import StrategyBacktestConfig, StrategyBacktestService
from app.indicators.pipeline import _apply_adj_factor
from app.research.gate import (
    DELISTED,
    INVALID_OHLC,
    MISSING_RAW_OHLC,
    UNKNOWN_ST_STATUS,
    DataReadinessGate,
    SymbolDaySnapshot,
)
from app.strategy.engine import StrategyEngine
from app.tickflow.repository import DataStore, KlineRepository, enriched_dirname
from tests.research.test_canonical_engine_redteam import (
    _CLEAN_KWARGS,
    _CLEAN_OVERRIDES,
    _LISTED,
    _STRATEGY_SOURCE,
    MAIN,
    ST_SYMBOL,
    STRATEGY_ID,
    _bar,
    _disable_matrix_disk_cache,
    _instrument,
    _make_service,
    _run,
    _series,
    _warmup_days,
)


def test_missing_raw_close_must_not_fallback_to_enriched_close(tmp_path, monkeypatch):
    event = date(2026, 2, 10)
    rows = _series("300001.SZ", _warmup_days(event), close=10.5)
    for row in rows:
        row.pop("raw_close", None)
        row["close"] = 99.0
    service, _ = _make_service(
        tmp_path,
        instruments=[_instrument("300001.SZ", "chinext")],
        rows=rows,
        monkeypatch=monkeypatch,
    )
    result = _run(
        service,
        symbols=["300001.SZ"],
        start=event,
        end=event + timedelta(days=3),
        params={"min_close": 90.0, "max_close": 100.0},
    )
    trades = [] if result.error else result.trades
    assert not trades, "missing raw_close must not trade on leaky enriched close"
    reasons = (result.stats.get("data_readiness") or {}).get("reason_counts") or {}
    assert reasons.get(MISSING_RAW_OHLC, 0) > 0


def test_future_adjustment_on_enriched_close_must_not_change_raw_path(tmp_path, monkeypatch):
    is_start = date(2026, 2, 1)
    is_end = date(2026, 3, 1)
    oos_ex = date(2026, 4, 15)
    start_day = is_start - timedelta(days=130)
    days = []
    cur = start_day
    while cur <= oos_ex + timedelta(days=2):
        days.append(cur)
        cur += timedelta(days=1)
    raw_rows = _series("300001.SZ", days, close=10.5)
    raw = pl.DataFrame(raw_rows).with_columns(pl.col("date").cast(pl.Date))
    factors = pl.DataFrame({
        "symbol": ["300001.SZ"],
        "trade_date": [oos_ex],
        "ex_factor": [1.2],
    })
    leaky = _apply_adj_factor(raw, factors)
    keep = [
        "symbol", "date", "open", "high", "low", "close", "volume", "amount",
        "raw_open", "raw_high", "raw_low", "raw_close",
    ]
    instruments = [_instrument("300001.SZ", "chinext")]
    pit_service, _ = _make_service(
        tmp_path / "pit", instruments=instruments,
        rows=raw.select(keep).to_dicts(), monkeypatch=monkeypatch,
    )
    leak_service, _ = _make_service(
        tmp_path / "leak", instruments=instruments,
        rows=leaky.select(keep).to_dicts(), monkeypatch=monkeypatch,
    )
    params = {"min_close": 10.2, "max_close": 1000.0}
    pit_res = _run(pit_service, symbols=["300001.SZ"], start=is_start, end=is_end, params=params)
    leak_res = _run(leak_service, symbols=["300001.SZ"], start=is_start, end=is_end, params=params)
    assert pit_res.error is None, pit_res.error
    assert leak_res.error is None, leak_res.error
    assert int(leak_res.stats.get("n_trades") or 0) == int(pit_res.stats.get("n_trades") or 0)
    readiness = pit_res.stats.get("data_readiness") or {}
    assert readiness.get("present_symbol_days", 0) > 0
    assert "eligible_coverage_pct" in readiness
    assert "reason_counts" in readiness
    assert "by_asset_type" in readiness


def test_kline_gap_must_not_auto_delist(tmp_path, monkeypatch):
    buy = date(2026, 2, 10)
    all_days = _warmup_days(buy)
    gap_start = date(2026, 1, 1)
    gap_end = date(2026, 1, 30)
    days = [day for day in all_days if day < gap_start or day > gap_end]
    assert sum(1 for day in all_days if gap_start <= day <= gap_end) >= 30
    rows = _series("300001.SZ", days, close=10.0)
    service, _ = _make_service(
        tmp_path,
        instruments=[_instrument("300001.SZ", "chinext")],
        rows=rows,
        monkeypatch=monkeypatch,
    )
    result = _run(
        service,
        symbols=["300001.SZ"],
        start=buy,
        end=buy + timedelta(days=3),
        params={"min_close": 0.0, "max_close": 1000.0},
    )
    assert result.error is None, result.error
    assert result.trades, "a 30-day kline gap must not permanently drop the symbol"
    reasons = (result.stats.get("data_readiness") or {}).get("reason_counts") or {}
    assert DELISTED not in reasons


def test_current_st_name_unknown_history_must_not_trade_main_board(tmp_path, monkeypatch):
    event = date(2026, 6, 8)
    rows = _series(
        ST_SYMBOL,
        _warmup_days(event),
        close=10.0,
        overrides={event: {"close": 10.50, "open": 10.50, "high": 10.50, "low": 10.50}},
    )
    service, _ = _make_service(
        tmp_path,
        instruments=[_instrument(ST_SYMBOL, "*ST leak")],
        rows=rows,
        monkeypatch=monkeypatch,
    )
    result = _run(
        service,
        symbols=[ST_SYMBOL],
        start=event,
        end=event + timedelta(days=3),
        params={"min_close": 10.4, "max_close": 10.6},
    )
    trades = [] if result.error else result.trades
    assert not trades
    verdict = DataReadinessGate().evaluate(SymbolDaySnapshot(
        symbol=ST_SYMBOL,
        trade_date=event,
        raw_open=10.50,
        raw_high=10.50,
        raw_low=10.50,
        raw_close=10.50,
        volume=1000.0,
        list_date=date(2000, 1, 4),
        list_date_source="authoritative",
        delist_date_source="authoritative",
        st_known=False,
        st_status="unknown",
    ))
    assert UNKNOWN_ST_STATUS in verdict.reasons
    assert verdict.st_status == "unknown"


def test_unknown_st_and_st_dependent_limit_must_not_trade(tmp_path, monkeypatch):
    event = date(2026, 2, 10)
    rows = _series(MAIN, _warmup_days(event), close=10.2)
    service, _ = _make_service(
        tmp_path,
        instruments=[_instrument(MAIN, "board name")],
        rows=rows,
        monkeypatch=monkeypatch,
    )
    result = _run(
        service,
        symbols=[MAIN],
        start=event,
        end=event + timedelta(days=3),
        params={"min_close": 10.0, "max_close": 11.0},
    )
    trades = [] if result.error else result.trades
    assert not trades, "main-board ST unknown must not enter when limits depend on ST"
    reasons = (result.stats.get("data_readiness") or {}).get("reason_counts") or {}
    assert reasons.get(UNKNOWN_ST_STATUS, 0) > 0


def test_etf_without_st_metadata_can_fill(tmp_path, monkeypatch):
    event = date(2026, 2, 10)
    etf = "510300.SH"
    rows = _series(etf, _warmup_days(event), close=10.2)
    service = _make_etf_service(tmp_path, rows, monkeypatch)
    result = service.run(
        StrategyBacktestConfig(
            strategy_id=STRATEGY_ID,
            symbols=[etf],
            start=event,
            end=event + timedelta(days=3),
            params={"min_close": 10.0, "max_close": 11.0},
            overrides=_CLEAN_OVERRIDES,
            asset_type="etf",
            **_CLEAN_KWARGS,
        )
    )
    assert result.error is None, result.error
    assert result.trades, "ETF must not be dropped for missing stock ST metadata"
    reasons = (result.stats.get("data_readiness") or {}).get("reason_counts") or {}
    assert UNKNOWN_ST_STATUS not in reasons


def test_zero_volume_day_does_not_fill_but_symbol_resumes(tmp_path, monkeypatch):
    buy = date(2026, 2, 10)
    halt = date(2026, 2, 11)
    resume = date(2026, 2, 12)
    rows = _series(
        "300001.SZ",
        _warmup_days(buy),
        close=10.0,
        overrides={
            halt: {"open": 10.0, "high": 10.0, "low": 8.0, "close": 8.0, "volume": 0.0},
            resume: {"close": 10.1},
        },
    )
    service, _ = _make_service(
        tmp_path,
        instruments=[_instrument("300001.SZ", "chinext")],
        rows=rows,
        monkeypatch=monkeypatch,
    )
    result = _run(
        service,
        symbols=["300001.SZ"],
        start=buy,
        end=buy + timedelta(days=6),
        params={"min_close": 0.0, "max_close": 1000.0},
        overrides={"max_hold_days": 1},
    )
    assert result.error is None, result.error
    assert result.trades
    halt_exits = [t for t in result.trades if t["exit_date"] == halt.isoformat()]
    assert not halt_exits
    assert any(t["symbol"] == "300001.SZ" for t in result.trades)


def test_invalid_ohlc_must_not_trade_that_day(tmp_path, monkeypatch):
    event = date(2026, 2, 10)
    rows = _series(
        "300001.SZ",
        _warmup_days(event),
        close=10.0,
        overrides={
            event: {"open": 10.50, "high": 10.20, "low": 10.60, "close": 10.50},
        },
    )
    service, _ = _make_service(
        tmp_path,
        instruments=[_instrument("300001.SZ", "chinext")],
        rows=rows,
        monkeypatch=monkeypatch,
    )
    result = _run(
        service,
        symbols=["300001.SZ"],
        start=event,
        end=event + timedelta(days=3),
        params={"min_close": 10.4, "max_close": 10.6},
    )
    trades = [] if result.error else result.trades
    assert not any(trade.get("entry_date") == event.isoformat() for trade in trades)
    reasons = (result.stats.get("data_readiness") or {}).get("reason_counts") or {}
    assert reasons.get(INVALID_OHLC, 0) > 0


def test_duplicate_symbol_date_fails_before_canonical_matrix():
    panel = pl.DataFrame([
        _bar("A", date(2024, 1, 1), 10.0),
        _bar("A", date(2024, 1, 1), 11.0),
    ])
    with pytest.raises(ValueError, match="unique timestamp/symbol"):
        build_market_matrix(panel, None, None)


def test_missing_raw_reason_code_is_machine_readable():
    verdict = DataReadinessGate().evaluate(SymbolDaySnapshot(
        symbol=MAIN,
        trade_date=date(2024, 1, 3),
        raw_open=10.0,
        raw_high=10.0,
        raw_low=10.0,
        raw_close=None,
        volume=1000.0,
        list_date=date(1999, 11, 10),
        list_date_source="authoritative",
        st_known=True,
        st_status="normal",
    ))
    assert MISSING_RAW_OHLC in verdict.reasons
    assert verdict.eligibility == "ineligible"


def test_main_board_unknown_st_is_ineligible(tmp_path, monkeypatch):
    """MAIN_BOARD_UNKNOWN_ST_IS_INELIGIBLE: unknown ST is not default-normal."""
    event = date(2026, 2, 10)
    captured: dict = {}
    original = StrategyBacktestService._apply_canonical_integrity

    def wrapped(self, market, cutoff, asset_type):
        finalized, universe, report = original(self, market, cutoff, asset_type)
        captured["eligible"] = finalized.fields.get("research_eligible")
        return finalized, universe, report

    monkeypatch.setattr(StrategyBacktestService, "_apply_canonical_integrity", wrapped)

    service, _ = _make_service(
        tmp_path / "main",
        instruments=[_instrument(MAIN, "board name", list_date=_LISTED)],
        rows=_series(MAIN, _warmup_days(event), close=10.2),
        monkeypatch=monkeypatch,
    )
    result = _run(
        service,
        symbols=[MAIN],
        start=event,
        end=event + timedelta(days=3),
        params={"min_close": 10.0, "max_close": 11.0},
    )
    trades = [] if result.error else result.trades
    assert not trades
    assert int(result.stats.get("n_trades") or 0) == 0
    report = result.stats.get("data_readiness") or {}
    assert report.get("eligible_symbol_days", 1) == 0
    assert (report.get("reason_counts") or {}).get(UNKNOWN_ST_STATUS, 0) > 0
    mask = captured.get("eligible")
    assert mask is not None
    assert int(mask.sum()) == 0

    etf = "510300.SH"
    etf_result = _make_etf_service(
        tmp_path / "etf",
        _series(etf, _warmup_days(event), close=10.2),
        monkeypatch,
    ).run(
        StrategyBacktestConfig(
            strategy_id=STRATEGY_ID,
            symbols=[etf],
            start=event,
            end=event + timedelta(days=3),
            params={"min_close": 10.0, "max_close": 11.0},
            overrides=_CLEAN_OVERRIDES,
            asset_type="etf",
            **_CLEAN_KWARGS,
        )
    )
    assert etf_result.error is None, etf_result.error
    assert etf_result.trades
    etf_reasons = (etf_result.stats.get("data_readiness") or {}).get("reason_counts") or {}
    assert UNKNOWN_ST_STATUS not in etf_reasons


def _make_etf_service(tmp_path: Path, rows: list[dict], monkeypatch) -> StrategyBacktestService:
    _disable_matrix_disk_cache(monkeypatch)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    store = DataStore(data_dir)
    inst_dir = data_dir / "instruments_etf"
    inst_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame([{
        "symbol": "510300.SH",
        "name": "csi 300 etf",
        "asset_type": "etf",
        "list_date": date(2012, 5, 28),
    }]).write_parquet(inst_dir / "instruments_etf.parquet")
    root = data_dir / enriched_dirname("etf")
    frame = pl.DataFrame(rows).with_columns(pl.col("date").cast(pl.Date))
    for day, part in frame.group_by("date", maintain_order=True):
        trade_date = day[0] if isinstance(day, tuple) else day
        folder = root / f"date={trade_date.isoformat()}"
        folder.mkdir(parents=True, exist_ok=True)
        part.write_parquet(folder / "part.parquet")
    strat_dir = tmp_path / "strategies"
    strat_dir.mkdir(parents=True, exist_ok=True)
    (strat_dir / "redteam_threshold_long.py").write_text(
        _STRATEGY_SOURCE.replace('"asset_types": ["stock"]', '"asset_types": ["etf"]'),
        encoding="utf-8",
    )
    return StrategyBacktestService(
        BacktestEngine(KlineRepository(store)),
        StrategyEngine(strategy_dirs=[strat_dir]),
    )

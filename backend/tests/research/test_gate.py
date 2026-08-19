"""Data Readiness Gate: fail closed, no adjusted-price fallback."""
from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl

from app.research.gate import (
    ADJUSTMENT_IDENTITY,
    DUPLICATE_BAR,
    INFERRED_LIFECYCLE,
    INVALID_OHLC,
    MISSING_RAW_OHLC,
    MISSING_VOLUME,
    SUSPENDED,
    UNKNOWN_ST_STATUS,
    DataReadinessGate,
    SymbolDaySnapshot,
    evaluate_market_matrix,
)
from app.research.provider import lifetimes_from_instruments
from app.research.universe import HistoricalUniverse, InstrumentLifetime


def _snap(**overrides) -> SymbolDaySnapshot:
    base = dict(
        symbol="600000.SH",
        trade_date=date(2024, 1, 3),
        asset_type="stock",
        raw_open=10.0,
        raw_high=10.2,
        raw_low=9.9,
        raw_close=10.1,
        volume=1000.0,
        list_date=date(1999, 11, 10),
        list_date_source="authoritative",
        delist_date_source="authoritative",
        st_status="normal",
        st_known=True,
        adjustment="identity",
    )
    base.update(overrides)
    return SymbolDaySnapshot(**base)


def test_missing_raw_close_is_ineligible():
    gate = DataReadinessGate()
    verdict = gate.evaluate(_snap(raw_close=None))
    assert verdict.eligibility == "ineligible"
    assert MISSING_RAW_OHLC in verdict.reasons
    assert not verdict.tradable


def test_missing_volume_is_ineligible():
    gate = DataReadinessGate()
    verdict = gate.evaluate(_snap(volume=None))
    assert verdict.eligibility == "ineligible"
    assert MISSING_VOLUME in verdict.reasons


def test_zero_volume_is_untradable_but_research_eligible():
    gate = DataReadinessGate()
    verdict = gate.evaluate(_snap(volume=0.0))
    assert verdict.eligibility == "eligible"
    assert not verdict.tradable
    assert SUSPENDED in verdict.reasons


def test_invalid_ohlc_is_ineligible():
    gate = DataReadinessGate()
    verdict = gate.evaluate(_snap(raw_high=9.0, raw_low=10.5, raw_close=10.2))
    assert verdict.eligibility == "ineligible"
    assert INVALID_OHLC in verdict.reasons


def test_duplicate_bar_is_ineligible():
    gate = DataReadinessGate()
    frame = pl.DataFrame({
        "symbol": ["600000.SH", "600000.SH"],
        "date": [date(2024, 1, 3), date(2024, 1, 3)],
        "raw_open": [10.0, 10.1],
        "raw_high": [10.2, 10.3],
        "raw_low": [9.9, 9.8],
        "raw_close": [10.1, 10.0],
        "volume": [1000.0, 1000.0],
        "list_date": [date(1999, 11, 10), date(1999, 11, 10)],
        "list_date_source": ["authoritative", "authoritative"],
        "st_known": [True, True],
        "st_status": ["normal", "normal"],
    })
    verdicts = gate.evaluate_frame(frame)
    assert all(DUPLICATE_BAR in item.reasons for item in verdicts)
    assert all(item.eligibility == "ineligible" for item in verdicts)


def test_inferred_lifecycle_is_tagged_not_blocking():
    gate = DataReadinessGate()
    verdict = gate.evaluate(_snap(list_date_source="inferred"))
    assert verdict.eligibility == "eligible"
    assert INFERRED_LIFECYCLE in verdict.reasons
    assert ADJUSTMENT_IDENTITY in verdict.reasons


def test_unknown_st_on_main_board_before_rule_change_is_ineligible():
    gate = DataReadinessGate()
    verdict = gate.evaluate(_snap(st_known=False, st_status="unknown"))
    assert verdict.eligibility == "ineligible"
    assert UNKNOWN_ST_STATUS in verdict.reasons


def test_unknown_st_does_not_use_current_name():
    gate = DataReadinessGate()
    verdict = gate.evaluate(_snap(
        symbol="600001.SH",
        st_known=False,
        st_status="unknown",
        trade_date=date(2026, 6, 8),
    ))
    assert UNKNOWN_ST_STATUS in verdict.reasons
    assert verdict.st_status == "unknown"


def test_unknown_st_on_chinext_is_eligible():
    gate = DataReadinessGate()
    verdict = gate.evaluate(_snap(
        symbol="300001.SZ",
        st_known=False,
        st_status="unknown",
        trade_date=date(2026, 2, 10),
    ))
    assert verdict.eligibility == "eligible"
    assert UNKNOWN_ST_STATUS not in verdict.reasons


def test_unknown_st_on_chinext_pre_reform_is_ineligible():
    gate = DataReadinessGate()
    verdict = gate.evaluate(_snap(
        symbol="300001.SZ",
        st_known=False,
        st_status="unknown",
        trade_date=date(2019, 3, 1),
    ))
    assert verdict.eligibility == "ineligible"
    assert UNKNOWN_ST_STATUS in verdict.reasons


def test_etf_without_st_metadata_is_not_rejected():
    gate = DataReadinessGate()
    verdict = gate.evaluate(_snap(
        symbol="510300.SH",
        asset_type="etf",
        st_known=False,
        st_status="unknown",
    ))
    assert verdict.eligibility == "eligible"
    assert verdict.st_status == "not_applicable"
    assert UNKNOWN_ST_STATUS not in verdict.reasons


def test_kline_gap_does_not_infer_delist():
    instruments = pl.DataFrame({
        "symbol": ["600000.SH"],
        "listing_date": [date(1999, 11, 10)],
    })
    first = {"600000.SH": date(2024, 1, 2)}
    last = {"600000.SH": date(2024, 3, 1)}
    lifetimes = lifetimes_from_instruments(
        instruments, first_bar=first, last_bar=last, asset_type="stock",
    )
    assert len(lifetimes) == 1
    item = lifetimes[0]
    assert item.delist_date is None
    assert item.delist_date_source == "authoritative"
    universe = HistoricalUniverse.from_lifetimes(lifetimes)
    assert universe.contains("600000.SH", date(2024, 1, 2))
    assert universe.contains("600000.SH", date(2024, 2, 15))
    assert universe.contains("600000.SH", date(2024, 3, 1))


def test_evaluate_matrix_keeps_symbol_after_zero_volume_day():
    dates = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
    raw = np.array([[10.0], [10.0], [10.1]], dtype=np.float64)
    volume = np.array([[1000.0], [0.0], [800.0]], dtype=np.float64)
    lifetime = InstrumentLifetime(
        symbol="300001.SZ",
        asset_type="stock",
        list_date=date(2009, 10, 30),
        list_date_source="authoritative",
        delist_date_source="authoritative",
        risk_warnings_known=True,
    )
    universe = HistoricalUniverse.from_lifetimes([lifetime])
    eligible, tradable, report = evaluate_market_matrix(
        symbols=("300001.SZ",),
        dates=dates,
        asset_type="stock",
        raw_open=raw,
        raw_high=raw,
        raw_low=raw,
        raw_close=raw,
        volume=volume,
        universe=universe,
        lifetimes=(lifetime,),
        adjustment="identity",
    )
    assert eligible.tolist() == [[1], [1], [1]]
    assert tradable.tolist() == [[1], [0], [1]]
    assert report.untradable_symbol_days == 1
    assert report.reason_counts[SUSPENDED] == 1

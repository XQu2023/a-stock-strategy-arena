"""Point-in-Time Guard: 未来 OHLCV / 复权 / 名称 / 股票池 / walk-forward 不得泄漏。"""
from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from app.research.pit import CutoffNotSetError, DataView, FutureDataAccessError
from app.research.universe import (
    HistoricalUniverse,
    InstrumentLifetime,
    NameInterval,
    RiskWarningInterval,
    SurvivorshipBiasError,
)


def _ohlcv() -> pl.DataFrame:
    return pl.DataFrame({
        "symbol": ["600000.SH"] * 4,
        "date": [
            date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4), date(2024, 1, 5),
        ],
        "open": [10.0, 10.1, 10.2, 10.3],
        "high": [10.0, 10.1, 10.2, 10.3],
        "low": [10.0, 10.1, 10.2, 10.3],
        "close": [10.0, 10.1, 10.2, 10.3],
        "raw_close": [10.0, 10.1, 10.2, 10.3],
        "volume": [1000.0] * 4,
    })


def _factors() -> pl.DataFrame:
    return pl.DataFrame({
        "symbol": ["600000.SH", "600000.SH"],
        "trade_date": [date(2023, 6, 1), date(2024, 1, 4)],
        "ex_factor": [1.1, 1.2],
    })


def _universe() -> HistoricalUniverse:
    return HistoricalUniverse.from_lifetimes([
        InstrumentLifetime(
            symbol="600000.SH",
            asset_type="stock",
            list_date=date(1999, 11, 10),
            names=(
                NameInterval("浦发银行", date(1999, 11, 10), date(2024, 1, 4)),
                NameInterval("*ST浦发", date(2024, 1, 4)),
            ),
            risk_warnings=(
                RiskWarningInterval("normal", date(1999, 11, 10), date(2024, 1, 4)),
                RiskWarningInterval("*ST", date(2024, 1, 4)),
            ),
            names_known=True,
            risk_warnings_known=True,
        ),
        InstrumentLifetime(
            symbol="000666.SZ",
            asset_type="stock",
            list_date=date(1999, 1, 4),
            delist_date=date(2020, 7, 1),
            names=(NameInterval("已退市", date(1999, 1, 4)),),
            names_known=True,
            risk_warnings_known=True,
            risk_warnings=(RiskWarningInterval("normal", date(1999, 1, 4)),),
        ),
    ])


def test_reading_without_as_of_raises():
    view = DataView.from_frames(_ohlcv())
    with pytest.raises(CutoffNotSetError):
        view.ohlcv()


def test_future_ohlcv_raises_by_default():
    view = DataView.from_frames(_ohlcv()).as_of(date(2024, 1, 3))
    with pytest.raises(FutureDataAccessError, match="2024-01-05"):
        view.ohlcv(end=date(2024, 1, 5))
    clipped = view.ohlcv()
    assert clipped["date"].to_list() == [date(2024, 1, 2), date(2024, 1, 3)]


def test_truncate_policy_returns_strict_prefix():
    view = DataView.from_frames(_ohlcv(), policy="truncate").as_of(date(2024, 1, 3))
    clipped = view.ohlcv(end=date(2024, 1, 5))
    assert clipped["date"].max() == date(2024, 1, 3)


def test_future_adj_factor_is_not_visible():
    view = DataView.from_frames(_ohlcv(), _factors()).as_of(date(2024, 1, 3))
    with pytest.raises(FutureDataAccessError):
        view.adj_factors(end=date(2024, 1, 4))
    visible = view.adj_factors()
    assert visible["trade_date"].to_list() == [date(2023, 6, 1)]


def test_forward_adj_does_not_use_future_ex_factor():
    raw = pl.DataFrame({
        "symbol": ["600000.SH", "600000.SH"],
        "date": [date(2024, 1, 2), date(2024, 1, 5)],
        "open": [11.0, 11.0],
        "high": [11.0, 11.0],
        "low": [11.0, 11.0],
        "close": [11.0, 11.0],
        "raw_close": [11.0, 11.0],
        "volume": [1000.0, 1000.0],
    })
    view = DataView.from_frames(raw, _factors())
    before = view.as_of(date(2024, 1, 3)).adjusted_ohlcv()
    after = view.as_of(date(2024, 1, 5)).adjusted_ohlcv()
    # cutoff=1/3 时尚未发生 1.2 除权、1/2 的价格应按当时因子复权、不能被未来 1.2 改写。
    before_close = before.filter(pl.col("date") == date(2024, 1, 2))["close"][0]
    after_close = after.filter(pl.col("date") == date(2024, 1, 2))["close"][0]
    assert before_close == pytest.approx(11.0)
    assert after_close == pytest.approx(11.0 / 1.2)
    assert before_close != pytest.approx(after_close)


def test_current_st_name_is_not_leaked_into_the_past():
    view = DataView.from_frames(_ohlcv(), universe=_universe()).as_of(date(2024, 1, 3))
    assert view.instrument_name("600000.SH") == "浦发银行"
    record = view.instrument("600000.SH")
    assert record is not None
    assert record.risk_warning_kind == "normal"
    future_view = DataView.from_frames(_ohlcv(), universe=_universe()).as_of(date(2024, 1, 4))
    assert future_view.instrument_name("600000.SH") == "*ST浦发"
    future_record = future_view.instrument("600000.SH")
    assert future_record is not None
    assert future_record.risk_warning_kind == "*ST"


def test_current_snapshot_cannot_be_read_as_historical_instruments():
    snapshot = pl.DataFrame({
        "symbol": ["600000.SH"],
        "name": ["*ST浦发"],
        "listing_date": [date(1999, 11, 10)],
        "as_of": [date(2026, 8, 18)],
    })
    universe = HistoricalUniverse.from_current_snapshot(snapshot)
    view = DataView.from_frames(_ohlcv(), universe=universe).as_of(date(2024, 1, 3))
    with pytest.raises(SurvivorshipBiasError):
        view.instruments()


def test_walkforward_train_view_cannot_read_test_window():
    view = DataView.from_frames(_ohlcv())
    train_end = date(2024, 1, 3)
    test_start = date(2024, 1, 4)
    train = view.for_train(train_end)
    with pytest.raises(FutureDataAccessError):
        train.ohlcv(end=test_start)
    test = view.for_test(date(2024, 1, 5))
    assert test.ohlcv()["date"].max() == date(2024, 1, 5)
    with pytest.raises(FutureDataAccessError):
        train.as_of(test_start)


def test_indicator_window_cannot_span_cutoff():
    view = DataView.from_frames(_ohlcv()).as_of(date(2024, 1, 3))
    view.assert_window([date(2024, 1, 2), date(2024, 1, 3)])
    with pytest.raises(FutureDataAccessError, match="指标窗口"):
        view.assert_window([date(2024, 1, 3), date(2024, 1, 4)])


def test_delisted_stock_visible_only_before_delist_in_data_view():
    view = DataView.from_frames(_ohlcv(), universe=_universe())
    assert view.as_of(date(2019, 6, 1)).instrument("000666.SZ") is not None
    assert view.as_of(date(2020, 7, 1)).instrument("000666.SZ") is None

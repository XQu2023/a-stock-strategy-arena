"""Historical Universe: point-in-time 证券池、禁止用今日幸存者名单重建过去。"""
from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from app.research.universe import (
    HistoricalUniverse,
    InstrumentLifetime,
    NameInterval,
    RiskWarningInterval,
    SurvivorshipBiasError,
)


def _stock(
    symbol: str,
    list_date: date,
    delist_date: date | None = None,
    *,
    names: tuple[NameInterval, ...] = (),
    risk_warnings: tuple[RiskWarningInterval, ...] = (),
) -> InstrumentLifetime:
    return InstrumentLifetime(
        symbol=symbol,
        asset_type="stock",
        list_date=list_date,
        delist_date=delist_date,
        names=names,
        risk_warnings=risk_warnings,
        names_known=bool(names),
        risk_warnings_known=bool(risk_warnings),
    )


def test_as_of_excludes_not_yet_listed_securities():
    universe = HistoricalUniverse.from_lifetimes([
        _stock("600000.SH", date(2021, 1, 4)),
        _stock("688001.SH", date(2022, 6, 1)),
    ])
    symbols = universe.symbols(date(2021, 6, 1))
    assert "600000.SH" in symbols
    assert "688001.SH" not in symbols


def test_as_of_excludes_delisted_after_delist_date():
    universe = HistoricalUniverse.from_lifetimes([
        _stock("000666.SZ", date(1999, 1, 4), date(2020, 7, 1)),
    ])
    assert universe.contains("000666.SZ", date(2020, 6, 30))
    assert not universe.contains("000666.SZ", date(2020, 7, 1))
    assert universe.membership("000666.SZ", date(2020, 7, 1)).reason == "delisted"


def test_delisted_stock_remains_in_historical_universe_while_listed():
    universe = HistoricalUniverse.from_lifetimes([
        _stock("000666.SZ", date(1999, 1, 4), date(2020, 7, 1)),
        _stock("600000.SH", date(1999, 11, 10)),
    ])
    past = {item.symbol for item in universe.as_of(date(2018, 5, 2))}
    assert past == {"000666.SZ", "600000.SH"}
    today = {item.symbol for item in universe.as_of(date(2021, 1, 4))}
    assert today == {"600000.SH"}


def test_etf_and_stock_are_both_supported():
    universe = HistoricalUniverse.from_lifetimes([
        _stock("600000.SH", date(1999, 11, 10)),
        InstrumentLifetime(
            symbol="510300.SH",
            asset_type="etf",
            list_date=date(2012, 5, 28),
        ),
    ])
    as_of = date(2015, 6, 1)
    assert universe.symbols(as_of, asset_types=("stock",)) == ("600000.SH",)
    assert universe.symbols(as_of, asset_types=("etf",)) == ("510300.SH",)
    assert set(universe.symbols(as_of)) == {"600000.SH", "510300.SH"}


def test_missing_list_date_is_fail_closed():
    universe = HistoricalUniverse.from_lifetimes([
        InstrumentLifetime(
            symbol="600001.SH",
            asset_type="stock",
            list_date=None,
            list_date_known=False,
        ),
    ])
    assert universe.as_of(date(2020, 1, 2)) == ()
    membership = universe.membership("600001.SH", date(2020, 1, 2))
    assert not membership.included
    assert membership.reason == "unknown_list_date"
    assert membership.record is not None
    assert membership.record.metadata_completeness == "unknown"
    unknown_only = universe.as_of(date(2020, 1, 2), include_unknown=True)
    assert [item.symbol for item in unknown_only] == ["600001.SH"]


def test_missing_delist_date_is_fail_closed_outside_snapshot():
    universe = HistoricalUniverse.from_lifetimes(
        [
            InstrumentLifetime(
                symbol="600001.SH",
                asset_type="stock",
                list_date=date(2000, 1, 4),
                delist_date=None,
                delist_date_known=False,
            ),
        ],
        includes_delisted=True,
    )
    membership = universe.membership("600001.SH", date(2020, 1, 2))
    assert not membership.included
    assert membership.reason == "unknown_delist_date"


def test_current_snapshot_cannot_rebuild_past_universe():
    snapshot = pl.DataFrame({
        "symbol": ["600000.SH", "300001.SZ"],
        "name": ["浦发银行", "*ST创业"],
        "listing_date": [date(1999, 11, 10), date(2009, 10, 30)],
        "asset_type": ["stock", "stock"],
        "as_of": [date(2026, 8, 18), date(2026, 8, 18)],
    })
    universe = HistoricalUniverse.from_current_snapshot(snapshot)
    with pytest.raises(SurvivorshipBiasError, match="禁止用"):
        universe.as_of(date(2015, 6, 1))


def test_current_snapshot_answers_snapshot_date_only():
    snapshot = pl.DataFrame({
        "symbol": ["600000.SH", "510300.SH"],
        "name": ["浦发银行", "沪深300ETF"],
        "listing_date": [date(1999, 11, 10), date(2012, 5, 28)],
        "asset_type": ["stock", "etf"],
        "as_of": [date(2026, 8, 18), date(2026, 8, 18)],
    })
    universe = HistoricalUniverse.from_current_snapshot(
        snapshot.filter(pl.col("asset_type") == "stock"),
        snapshot.filter(pl.col("asset_type") == "etf"),
    )
    assert universe.survivorship_biased
    assert set(universe.symbols(date(2026, 8, 18))) == {"600000.SH", "510300.SH"}


def test_snapshot_name_and_st_are_not_historical_state():
    snapshot = pl.DataFrame({
        "symbol": ["600001.SH"],
        "name": ["*ST示例"],
        "listing_date": [date(2000, 1, 4)],
        "as_of": [date(2026, 8, 18)],
    })
    universe = HistoricalUniverse.from_current_snapshot(snapshot)
    record = universe.get("600001.SH", date(2026, 8, 18))
    assert record is not None
    assert record.name == "*ST示例"
    assert record.risk_warning_kind == "*ST"
    with pytest.raises(SurvivorshipBiasError):
        universe.get("600001.SH", date(2020, 1, 2))


def test_point_in_time_name_and_st_intervals():
    universe = HistoricalUniverse.from_lifetimes([
        _stock(
            "600001.SH",
            date(2000, 1, 4),
            names=(
                NameInterval("示例股份", date(2000, 1, 4), date(2021, 6, 1)),
                NameInterval("*ST示例", date(2021, 6, 1)),
            ),
            risk_warnings=(
                RiskWarningInterval("normal", date(2000, 1, 4), date(2021, 6, 1)),
                RiskWarningInterval("*ST", date(2021, 6, 1)),
            ),
        ),
    ])
    before = universe.get("600001.SH", date(2021, 5, 31))
    after = universe.get("600001.SH", date(2021, 6, 1))
    assert before is not None and after is not None
    assert before.name == "示例股份"
    assert before.risk_warning_kind == "normal"
    assert after.name == "*ST示例"
    assert after.risk_warning_kind == "*ST"
    assert before.name_known and after.risk_warning_known


def test_etf_name_containing_st_is_not_risk_warning():
    universe = HistoricalUniverse.from_lifetimes([
        InstrumentLifetime(
            symbol="159xxx.SZ",
            asset_type="etf",
            list_date=date(2018, 1, 2),
            names=(NameInterval("某ST主题ETF", date(2018, 1, 2)),),
            risk_warnings=(RiskWarningInterval("ST", date(2018, 1, 2), source="unknown"),),
            names_known=True,
            risk_warnings_known=False,
        ),
    ])
    record = universe.get("159xxx.SZ", date(2020, 1, 2))
    assert record is not None
    assert record.risk_warning_kind == "normal"
    assert record.risk_warning_known


def test_unknown_st_is_exposed_not_inferred_from_missing_history():
    universe = HistoricalUniverse.from_lifetimes([
        InstrumentLifetime(
            symbol="600001.SH",
            asset_type="stock",
            list_date=date(2000, 1, 4),
            names=(),
            risk_warnings=(),
            names_known=False,
            risk_warnings_known=False,
        ),
    ])
    record = universe.get("600001.SH", date(2020, 1, 2))
    assert record is not None
    assert record.name is None
    assert not record.name_known
    assert record.risk_warning_kind == "unknown"
    assert not record.risk_warning_known


def test_duplicate_symbols_are_rejected():
    with pytest.raises(ValueError, match="重复"):
        HistoricalUniverse.from_lifetimes([
            _stock("600000.SH", date(1999, 11, 10)),
            _stock("600000.SH", date(2001, 1, 2)),
        ])


def test_snapshot_without_as_of_fails_closed():
    snapshot = pl.DataFrame({
        "symbol": ["600000.SH"],
        "name": ["浦发银行"],
    })
    with pytest.raises(SurvivorshipBiasError, match="as_of"):
        HistoricalUniverse.from_current_snapshot(snapshot)

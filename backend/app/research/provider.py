"""Universe provider for the canonical research backtest path.

Current instruments parquet is a surviving-name snapshot. Canonical loading
must still include names that have kline in the window but are absent from
today's snapshot (delisted). Missing ST/name history is marked unknown rather
than forged from the current name.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Protocol

import polars as pl
import pyarrow as pa
import pyarrow.dataset as pads

from app.research.universe import HistoricalUniverse, InstrumentLifetime
from app.tickflow.repository import enriched_dirname

_RAW_FIELDS = ("raw_open", "raw_high", "raw_low", "raw_close")


class UniverseProvider(Protocol):
    """Strategy Arena hook: resolve the point-in-time investable set."""

    def historical_universe(self) -> HistoricalUniverse: ...

    def resolve_symbols(
        self,
        requested: list[str] | None,
        start: date,
        end: date,
    ) -> list[str] | None: ...


def parquet_symbols_in_range(root: Path, start: date, end: date) -> list[str]:
    if not root.exists():
        return []
    dataset = pads.dataset(
        str(root),
        format="parquet",
        partitioning=pads.partitioning(
            pa.schema([("date", pa.date32())]),
            flavor="hive",
        ),
    )
    if "symbol" not in dataset.schema.names:
        return []
    expression = (pads.field("date") >= pa.scalar(start)) & (
        pads.field("date") <= pa.scalar(end)
    )
    table = dataset.to_table(columns=["symbol"], filter=expression)
    values = table.column("symbol").to_pylist()
    return sorted({str(symbol) for symbol in values if symbol})


def parquet_numeric_columns(root: Path) -> set[str]:
    if not root.exists():
        return set()
    dataset = pads.dataset(
        str(root),
        format="parquet",
        partitioning=pads.partitioning(
            pa.schema([("date", pa.date32())]),
            flavor="hive",
        ),
    )
    available: set[str] = set()
    for field in dataset.schema:
        if pa.types.is_integer(field.type) or pa.types.is_floating(field.type):
            available.add(field.name)
    return available


def resolve_canonical_symbols(
    repo,
    requested: list[str] | None,
    start: date,
    end: date,
    asset_type: str,
) -> list[str] | None:
    """Union requested names with delisted names that still have kline in range."""
    root = repo.store.data_dir / enriched_dirname(asset_type)
    try:
        kline_symbols = parquet_symbols_in_range(root, start, end)
    except (OSError, ValueError, pa.ArrowException):
        return requested
    instruments = repo.get_instruments_asset(asset_type)
    listed_now: set[str] = set()
    if not instruments.is_empty() and "symbol" in instruments.columns:
        listed_now = {
            str(symbol) for symbol in instruments["symbol"].cast(pl.Utf8).to_list()
        }
    extras = [symbol for symbol in kline_symbols if symbol not in listed_now]
    if requested is None:
        return kline_symbols or None
    return sorted(set(requested) | set(extras))


def load_adj_factors(repo, asset_type: str = "stock") -> pl.DataFrame:
    folder = "adj_factor_etf" if asset_type == "etf" else "adj_factor"
    root = repo.store.data_dir / folder
    pattern = str(root / "**" / "*.parquet")
    try:
        frame = pl.scan_parquet(pattern).collect()
    except Exception:
        return pl.DataFrame()
    if frame.is_empty():
        return frame
    rename = {}
    if "timestamp" in frame.columns and "trade_date" not in frame.columns:
        rename["timestamp"] = "trade_date"
    if "date" in frame.columns and "trade_date" not in frame.columns:
        rename["date"] = "trade_date"
    if "adj_factor" in frame.columns and "ex_factor" not in frame.columns:
        rename["adj_factor"] = "ex_factor"
    if rename:
        frame = frame.rename(rename)
    keep = [name for name in ("symbol", "trade_date", "ex_factor") if name in frame.columns]
    if len(keep) < 3:
        return pl.DataFrame()
    return frame.select(keep)


def lifetimes_from_instruments(
    instruments: pl.DataFrame,
    *,
    first_bar: dict[str, date],
    last_bar: dict[str, date],
    asset_type: str,
) -> list[InstrumentLifetime]:
    """Build lifetimes without copying current names/ST onto history."""
    by_symbol: dict[str, dict] = {}
    if not instruments.is_empty() and "symbol" in instruments.columns:
        for row in instruments.unique(subset=["symbol"]).iter_rows(named=True):
            by_symbol[str(row["symbol"])] = row
    symbols = sorted(set(first_bar) | set(by_symbol))
    lifetimes: list[InstrumentLifetime] = []
    for symbol in symbols:
        row = by_symbol.get(symbol, {})
        listed_now = symbol in by_symbol
        first = first_bar.get(symbol)
        last = last_bar.get(symbol)
        del last
        auth_list = _parse_optional_date(row.get("list_date") or row.get("listing_date"))
        auth_delist = _parse_optional_date(row.get("delist_date") or row.get("delisting_date"))
        if auth_list is not None:
            list_date = auth_list
            list_source = "authoritative"
        elif first is not None:
            list_date = first
            list_source = "inferred"
        else:
            list_date = None
            list_source = "unknown"
        if auth_delist is not None:
            delist_date = auth_delist
            delist_source = "authoritative"
            delist_known = True
        elif listed_now:
            delist_date = None
            delist_source = "authoritative"
            delist_known = True
        else:
            # A kline gap or window end is not a delisting. Leave unknown.
            delist_date = None
            delist_source = "unknown"
            delist_known = False
        raw_type = str(row.get("asset_type") or row.get("type") or asset_type).lower()
        resolved: str = "etf" if raw_type == "etf" else "stock"
        lifetimes.append(InstrumentLifetime(
            symbol=symbol,
            asset_type=resolved,  # type: ignore[arg-type]
            list_date=list_date,
            delist_date=delist_date,
            list_date_known=list_date is not None,
            delist_date_known=delist_known,
            names=(),
            risk_warnings=(),
            names_known=False,
            risk_warnings_known=resolved == "etf",
            list_date_source=list_source,  # type: ignore[arg-type]
            delist_date_source=delist_source,  # type: ignore[arg-type]
        ))
    return lifetimes


def universe_from_market(
    symbols: tuple[str, ...],
    dates: list[date],
    present: object,
    instruments: pl.DataFrame,
    asset_type: str,
) -> HistoricalUniverse:
    import numpy as np

    mask = np.asarray(present, dtype=bool)
    first_bar: dict[str, date] = {}
    last_bar: dict[str, date] = {}
    for asset_id, symbol in enumerate(symbols):
        rows = np.flatnonzero(mask[:, asset_id]) if mask.ndim == 2 else np.array([], dtype=int)
        if rows.size == 0:
            continue
        first_bar[symbol] = dates[int(rows[0])]
        last_bar[symbol] = dates[int(rows[-1])]
    return HistoricalUniverse.from_lifetimes(
        lifetimes_from_instruments(
            instruments,
            first_bar=first_bar,
            last_bar=last_bar,
            asset_type=asset_type,
        )
    )


def available_raw_fields(root: Path) -> set[str]:
    numeric = parquet_numeric_columns(root)
    return {name for name in _RAW_FIELDS if name in numeric}


def _parse_optional_date(value: object) -> date | None:
    from app.research.universe import _parse_date

    return _parse_date(value)

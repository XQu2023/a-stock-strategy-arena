"""Point-in-time 数据视图:策略在日期 T 只能读取当时已可获得的数据。

默认 fail closed:请求 cutoff 之后的数据会抛 :class:`FutureDataAccessError`。
`policy="truncate"` 时返回严格截断后的数据、仍不会静默附带未来行。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

import polars as pl

from app.indicators.pipeline import _apply_adj_factor
from app.research.universe import HistoricalUniverse, InstrumentRecord

AccessPolicy = Literal["raise", "truncate"]


class FutureDataAccessError(ValueError):
    """请求了 cutoff 之后才存在的数据。"""


class CutoffNotSetError(ValueError):
    """DataView 尚未 as_of(cutoff)、禁止读取。"""


def _require_cutoff(cutoff: date | None) -> date:
    if cutoff is None:
        raise CutoffNotSetError("必须先调用 DataView.as_of(cutoff) 再读取数据")
    return cutoff


def _date_series(frame: pl.DataFrame, column: str) -> pl.Expr:
    dtype = frame.schema[column]
    if dtype == pl.Date:
        return pl.col(column)
    if isinstance(dtype, pl.Datetime):
        return pl.col(column).dt.date()
    return pl.col(column).cast(pl.Date, strict=False)


@dataclass(frozen=True)
class DataView:
    """研究层防未来数据入口。"""

    _ohlcv: pl.DataFrame
    _adj_factors: pl.DataFrame
    universe: HistoricalUniverse | None = None
    cutoff: date | None = None
    policy: AccessPolicy = "raise"

    @classmethod
    def from_frames(
        cls,
        ohlcv: pl.DataFrame,
        adj_factors: pl.DataFrame | None = None,
        universe: HistoricalUniverse | None = None,
        *,
        policy: AccessPolicy = "raise",
    ) -> DataView:
        factors = adj_factors if adj_factors is not None else pl.DataFrame()
        return cls(
            _ohlcv=ohlcv,
            _adj_factors=factors,
            universe=universe,
            cutoff=None,
            policy=policy,
        )

    def as_of(self, cutoff: date) -> DataView:
        if self.cutoff is not None and cutoff > self.cutoff:
            raise FutureDataAccessError(
                f"不能把 cutoff 从 {self.cutoff.isoformat()} 放宽到 {cutoff.isoformat()}"
            )
        return DataView(
            _ohlcv=self._ohlcv,
            _adj_factors=self._adj_factors,
            universe=self.universe,
            cutoff=cutoff,
            policy=self.policy,
        )

    def with_policy(self, policy: AccessPolicy) -> DataView:
        return DataView(
            _ohlcv=self._ohlcv,
            _adj_factors=self._adj_factors,
            universe=self.universe,
            cutoff=self.cutoff,
            policy=policy,
        )

    def ohlcv(
        self,
        symbol: str | None = None,
        start: date | None = None,
        end: date | None = None,
    ) -> pl.DataFrame:
        cutoff = _require_cutoff(self.cutoff)
        frame = self._ohlcv
        if frame.is_empty():
            self._check_range(start, end, cutoff)
            return frame
        if "date" not in frame.columns:
            raise ValueError("OHLCV 缺少 date 列")
        end = self._resolve_end(end, cutoff)
        filtered = frame.filter(_date_series(frame, "date") <= pl.lit(cutoff))
        if start is not None:
            filtered = filtered.filter(_date_series(filtered, "date") >= pl.lit(start))
        if end is not None:
            filtered = filtered.filter(_date_series(filtered, "date") <= pl.lit(end))
        if symbol is not None:
            if "symbol" not in filtered.columns:
                raise ValueError("OHLCV 缺少 symbol 列")
            filtered = filtered.filter(pl.col("symbol") == symbol)
        return filtered

    def adj_factors(
        self,
        symbol: str | None = None,
        start: date | None = None,
        end: date | None = None,
    ) -> pl.DataFrame:
        cutoff = _require_cutoff(self.cutoff)
        frame = self._adj_factors
        if frame.is_empty():
            self._check_range(start, end, cutoff)
            return frame
        date_col = "trade_date" if "trade_date" in frame.columns else "date"
        if date_col not in frame.columns:
            raise ValueError("复权因子缺少 trade_date/date 列")
        end = self._resolve_end(end, cutoff)
        filtered = frame.filter(_date_series(frame, date_col) <= pl.lit(cutoff))
        if start is not None:
            filtered = filtered.filter(_date_series(filtered, date_col) >= pl.lit(start))
        if end is not None:
            filtered = filtered.filter(_date_series(filtered, date_col) <= pl.lit(end))
        if symbol is not None and "symbol" in filtered.columns:
            filtered = filtered.filter(pl.col("symbol") == symbol)
        return filtered

    def instruments(self, *, asset_types: Sequence[str] | None = None) -> tuple[InstrumentRecord, ...]:
        cutoff = _require_cutoff(self.cutoff)
        if self.universe is None:
            raise CutoffNotSetError("DataView 未绑定 HistoricalUniverse、不能读取证券元数据")
        types = tuple(asset_types) if asset_types is not None else None
        return self.universe.as_of(cutoff, asset_types=types)  # type: ignore[arg-type]

    def instrument(self, symbol: str) -> InstrumentRecord | None:
        cutoff = _require_cutoff(self.cutoff)
        if self.universe is None:
            raise CutoffNotSetError("DataView 未绑定 HistoricalUniverse、不能读取证券元数据")
        return self.universe.get(symbol, cutoff)

    def instrument_name(self, symbol: str) -> str | None:
        record = self.instrument(symbol)
        if record is None or not record.name_known:
            return None
        return record.name

    def adjusted_ohlcv(
        self,
        symbol: str | None = None,
        start: date | None = None,
        end: date | None = None,
    ) -> pl.DataFrame:
        """用 cutoff 当时已公布的复权因子做前复权、不使用未来除权事件。"""
        raw = self.raw_ohlcv(symbol=symbol, start=start, end=end)
        factors = self.adj_factors(symbol=symbol, start=None, end=self.cutoff)
        if raw.is_empty() or factors.is_empty():
            return raw
        return _apply_adj_factor(raw, factors)

    def raw_ohlcv(
        self,
        symbol: str | None = None,
        start: date | None = None,
        end: date | None = None,
    ) -> pl.DataFrame:
        frame = self.ohlcv(symbol=symbol, start=start, end=end)
        if frame.is_empty():
            return frame
        replacements: list[pl.Expr] = []
        mapping = {
            "raw_open": "open",
            "raw_high": "high",
            "raw_low": "low",
            "raw_close": "close",
        }
        for raw_col, adj_col in mapping.items():
            if raw_col in frame.columns and adj_col in frame.columns:
                replacements.append(
                    pl.coalesce(pl.col(raw_col), pl.col(adj_col)).alias(adj_col)
                )
        if replacements:
            frame = frame.with_columns(replacements)
        return frame

    def assert_window(self, dates: Sequence[date]) -> None:
        cutoff = _require_cutoff(self.cutoff)
        future = [value for value in dates if value > cutoff]
        if future:
            raise FutureDataAccessError(
                f"指标窗口包含 cutoff {cutoff.isoformat()} 之后的日期: "
                f"{future[0].isoformat()}"
            )

    def for_train(self, train_end: date) -> DataView:
        return self.as_of(train_end)

    def for_test(self, test_end: date) -> DataView:
        return self.as_of(test_end)

    def _resolve_end(self, end: date | None, cutoff: date) -> date | None:
        if end is None:
            return cutoff
        if end > cutoff:
            if self.policy == "raise":
                raise FutureDataAccessError(
                    f"请求 {end.isoformat()} 的数据、但 cutoff 为 {cutoff.isoformat()}"
                )
            return cutoff
        return end

    def _check_range(self, start: date | None, end: date | None, cutoff: date) -> None:
        del start
        self._resolve_end(end, cutoff)

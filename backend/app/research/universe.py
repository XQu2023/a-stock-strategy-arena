"""Point-in-time historical universe.

回测日期 T 的股票池只能包含当时真实存在的证券。当前仓库的 instruments
parquet 是“今天仍在市”的快照、缺少退市证券与历史 ST 区间.从该快照重建
过去股票池会被拒绝、而不是静默用幸存者名单代替。
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Literal

import polars as pl

AssetType = Literal["stock", "etf"]
InstrumentStatus = Literal["listed", "delisted", "suspended", "unknown"]
RiskWarningKind = Literal["normal", "ST", "*ST", "risk_warning", "unknown"]
MetadataCompleteness = Literal["complete", "partial", "unknown"]
IntervalSource = Literal["historical", "snapshot", "unknown"]

_VALID_ASSET_TYPES: frozenset[str] = frozenset({"stock", "etf"})


class SurvivorshipBiasError(ValueError):
    """当前仍在市快照被用来重建历史股票池。"""


@dataclass(frozen=True)
class NameInterval:
    """证券名称的生效区间、左闭右开.end=None 表示仍有效。"""

    name: str
    start: date
    end: date | None = None
    source: IntervalSource = "historical"


@dataclass(frozen=True)
class RiskWarningInterval:
    """ST / *ST / 风险警示状态的生效区间、左闭右开.end=None 表示仍有效。"""

    kind: RiskWarningKind
    start: date
    end: date | None = None
    source: IntervalSource = "historical"


@dataclass(frozen=True)
class InstrumentLifetime:
    """一只证券的完整生命周期元数据。缺失字段必须显式标记、禁止用当前状态回填。"""

    symbol: str
    asset_type: AssetType
    list_date: date | None = None
    delist_date: date | None = None
    list_date_known: bool = True
    delist_date_known: bool = True
    names: tuple[NameInterval, ...] = ()
    risk_warnings: tuple[RiskWarningInterval, ...] = ()
    names_known: bool = True
    risk_warnings_known: bool = True
    status: InstrumentStatus = "listed"
    list_date_source: Literal["authoritative", "inferred", "unknown"] = "unknown"
    delist_date_source: Literal["authoritative", "inferred", "unknown"] = "unknown"


@dataclass(frozen=True)
class InstrumentRecord:
    """universe.as_of(T) 返回的单条 point-in-time 记录。"""

    symbol: str
    asset_type: AssetType
    as_of: date
    list_date: date | None
    delist_date: date | None
    status: InstrumentStatus
    name: str | None
    name_known: bool
    risk_warning_kind: RiskWarningKind
    risk_warning_known: bool
    metadata_completeness: MetadataCompleteness


@dataclass(frozen=True)
class Membership:
    included: bool
    reason: str
    record: InstrumentRecord | None = None


def _parse_date(value: object) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "nan"}:
        return None
    if len(text) >= 10 and text[4] == "-" and text[7] == "-":
        return date.fromisoformat(text[:10])
    if len(text) == 8 and text.isdigit():
        return date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    return None


def _in_interval(as_of: date, start: date, end: date | None) -> bool:
    if as_of < start:
        return False
    return end is None or as_of < end


def _kind_from_name(name: str | None) -> RiskWarningKind:
    text = str(name or "").upper().replace("\uff0a", "*")
    if "*ST" in text:
        return "*ST"
    if "ST" in text:
        return "ST"
    return "normal"


def _interval_value(
    as_of: date,
    intervals: Sequence[NameInterval] | Sequence[RiskWarningInterval],
    *,
    known: bool,
) -> tuple[object | None, bool]:
    if not known:
        return None, False
    for item in intervals:
        if _in_interval(as_of, item.start, item.end):
            if isinstance(item, NameInterval):
                return item.name, True
            return item.kind, True
    return None, True


def _completeness(lifetime: InstrumentLifetime, name_known: bool, st_known: bool) -> MetadataCompleteness:
    if (
        lifetime.list_date_known
        and lifetime.list_date is not None
        and lifetime.delist_date_known
        and name_known
        and st_known
    ):
        return "complete"
    if not lifetime.list_date_known or lifetime.list_date is None:
        return "unknown"
    return "partial"


def _status_on(lifetime: InstrumentLifetime, as_of: date) -> InstrumentStatus:
    if lifetime.delist_date_known and lifetime.delist_date is not None and as_of >= lifetime.delist_date:
        return "delisted"
    if lifetime.status == "suspended":
        return "suspended"
    if lifetime.list_date_known and lifetime.list_date is not None and as_of >= lifetime.list_date:
        return "listed"
    return "unknown"


def _column(df: pl.DataFrame, *names: str) -> str | None:
    for name in names:
        if name in df.columns:
            return name
    return None


def _frame_rows(df: pl.DataFrame) -> list[dict]:
    if df.is_empty():
        return []
    return df.to_dicts()


@dataclass(frozen=True)
class HistoricalUniverse:
    """Point-in-time 证券池。

    `from_lifetimes` 用于完整历史元数据(含退市证券)。
    `from_current_snapshot` 只允许查询快照当日.用幸存者名单重建过去会抛
    :class:`SurvivorshipBiasError`。
    """

    _lifetimes: tuple[InstrumentLifetime, ...] = field(repr=False)
    survivorship_biased: bool = False
    snapshot_date: date | None = None
    includes_delisted: bool = True

    @classmethod
    def from_lifetimes(
        cls,
        lifetimes: Iterable[InstrumentLifetime],
        *,
        includes_delisted: bool = True,
    ) -> HistoricalUniverse:
        items = tuple(lifetimes)
        symbols = [item.symbol for item in items]
        if len(symbols) != len(set(symbols)):
            raise ValueError("HistoricalUniverse 不允许重复 symbol")
        return cls(
            _lifetimes=items,
            survivorship_biased=not includes_delisted,
            includes_delisted=includes_delisted,
        )

    @classmethod
    def from_current_snapshot(
        cls,
        stocks: pl.DataFrame | None = None,
        etfs: pl.DataFrame | None = None,
        *,
        snapshot_date: date | None = None,
    ) -> HistoricalUniverse:
        """从现有 instruments 快照适配。历史 ST/名称/退市名单均标记 unknown。"""
        frames: list[tuple[pl.DataFrame, AssetType]] = []
        if stocks is not None and not stocks.is_empty():
            frames.append((stocks, "stock"))
        if etfs is not None and not etfs.is_empty():
            frames.append((etfs, "etf"))

        inferred_as_of: date | None = None
        for df, _default_asset in frames:
            as_of_col = _column(df, "as_of")
            if as_of_col is None:
                continue
            parsed = [_parse_date(value) for value in df[as_of_col].to_list()]
            known = [value for value in parsed if value is not None]
            if known:
                inferred_as_of = max(known) if inferred_as_of is None else max(inferred_as_of, max(known))

        resolved_snapshot = snapshot_date or inferred_as_of
        if resolved_snapshot is None:
            raise SurvivorshipBiasError(
                "当前 instruments 快照缺少 as_of/snapshot_date、"
                "不能当作历史股票池使用"
            )
        lifetimes: list[InstrumentLifetime] = []
        for df, default_asset in frames:
            lifetimes.extend(_lifetimes_from_snapshot_frame(df, default_asset, resolved_snapshot))
        return cls(
            _lifetimes=tuple(lifetimes),
            survivorship_biased=True,
            snapshot_date=resolved_snapshot,
            includes_delisted=False,
        )

    def as_of(
        self,
        as_of: date,
        *,
        asset_types: Sequence[AssetType] | None = None,
        include_unknown: bool = False,
    ) -> tuple[InstrumentRecord, ...]:
        self._reject_survivorship(as_of)
        allowed = set(asset_types) if asset_types is not None else _VALID_ASSET_TYPES
        records: list[InstrumentRecord] = []
        for lifetime in self._lifetimes:
            if lifetime.asset_type not in allowed:
                continue
            membership = self._membership(lifetime, as_of)
            record = membership.record
            if record is None:
                continue
            if membership.included or (
                include_unknown and record.metadata_completeness == "unknown"
            ):
                records.append(record)
        return tuple(records)

    def get(self, symbol: str, as_of: date) -> InstrumentRecord | None:
        self._reject_survivorship(as_of)
        lifetime = self._find(symbol)
        if lifetime is None:
            return None
        membership = self._membership(lifetime, as_of)
        return membership.record if membership.included else None

    def contains(self, symbol: str, as_of: date) -> bool:
        return self.get(symbol, as_of) is not None

    def membership(self, symbol: str, as_of: date) -> Membership:
        self._reject_survivorship(as_of)
        lifetime = self._find(symbol)
        if lifetime is None:
            return Membership(False, "unknown_symbol")
        return self._membership(lifetime, as_of)

    def symbols(self, as_of: date, *, asset_types: Sequence[AssetType] | None = None) -> tuple[str, ...]:
        return tuple(record.symbol for record in self.as_of(as_of, asset_types=asset_types))

    def _find(self, symbol: str) -> InstrumentLifetime | None:
        for lifetime in self._lifetimes:
            if lifetime.symbol == symbol:
                return lifetime
        return None

    def _reject_survivorship(self, as_of: date) -> None:
        if not self.survivorship_biased:
            return
        if self.snapshot_date is None:
            raise SurvivorshipBiasError(
                "幸存者快照缺少 snapshot_date、禁止查询任意历史日期的股票池"
            )
        if as_of != self.snapshot_date:
            raise SurvivorshipBiasError(
                f"禁止用 {self.snapshot_date.isoformat()} 的在市名单重建 "
                f"{as_of.isoformat()} 的历史股票池"
            )

    def _membership(self, lifetime: InstrumentLifetime, as_of: date) -> Membership:
        name, name_known = _interval_value(
            as_of, lifetime.names, known=lifetime.names_known,
        )
        st_kind, st_known = _interval_value(
            as_of, lifetime.risk_warnings, known=lifetime.risk_warnings_known,
        )
        if lifetime.asset_type == "etf":
            st_kind = "normal"
            st_known = True
        elif not st_known:
            st_kind = "unknown"
        elif st_kind is None:
            st_kind = "normal"

        if not name_known:
            name = None

        record = InstrumentRecord(
            symbol=lifetime.symbol,
            asset_type=lifetime.asset_type,
            as_of=as_of,
            list_date=lifetime.list_date if lifetime.list_date_known else None,
            delist_date=lifetime.delist_date if lifetime.delist_date_known else None,
            status=_status_on(lifetime, as_of),
            name=str(name) if name else None,
            name_known=bool(name_known and name),
            risk_warning_kind=st_kind if isinstance(st_kind, str) else "unknown",
            risk_warning_known=bool(st_known) and st_kind != "unknown",
            metadata_completeness=_completeness(
                lifetime, bool(name_known and name), bool(st_known) and st_kind != "unknown",
            ),
        )

        on_snapshot = self.survivorship_biased and self.snapshot_date == as_of
        if not lifetime.list_date_known or lifetime.list_date is None:
            unknown = replace(record, metadata_completeness="unknown")
            if on_snapshot:
                return Membership(True, "listed", unknown)
            return Membership(False, "unknown_list_date", unknown)
        if as_of < lifetime.list_date:
            return Membership(False, "not_yet_listed", record)
        if lifetime.delist_date_known and lifetime.delist_date is not None and as_of >= lifetime.delist_date:
            return Membership(False, "delisted", record)
        if not lifetime.delist_date_known and not on_snapshot:
            unknown = replace(record, metadata_completeness="unknown")
            return Membership(False, "unknown_delist_date", unknown)
        return Membership(True, "listed", record)


def _lifetimes_from_snapshot_frame(
    df: pl.DataFrame,
    default_asset: AssetType,
    snapshot_date: date,
) -> list[InstrumentLifetime]:
    rows = _frame_rows(df)
    lifetimes: list[InstrumentLifetime] = []
    seen: set[str] = set()
    snapshot_end = snapshot_date + timedelta(days=1)
    for row in rows:
        symbol = str(row.get("symbol") or "").strip()
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        raw_type = str(row.get("asset_type") or row.get("type") or default_asset).lower()
        if raw_type == "etf":
            asset_type: AssetType = "etf"
        elif raw_type == "stock":
            asset_type = "stock"
        else:
            asset_type = default_asset
        list_date = _parse_date(row.get("list_date") or row.get("listing_date"))
        delist_date = _parse_date(row.get("delist_date") or row.get("delisting_date"))
        raw_status = str(row.get("status") or "").lower()
        if raw_status in {"d", "delisted", "delist"}:
            status: InstrumentStatus = "delisted"
        elif raw_status in {"s", "suspended", "halt"}:
            status = "suspended"
        elif raw_status:
            status = "listed"
        else:
            status = "unknown"
        name = str(row.get("name") or "").strip() or None
        # 快照名称/ST 只对快照当日有效、禁止当作历史状态。
        names = (
            (NameInterval(name, snapshot_date, snapshot_end, source="snapshot"),)
            if name
            else ()
        )
        if asset_type == "etf":
            risk_warnings: tuple[RiskWarningInterval, ...] = (
                RiskWarningInterval("normal", snapshot_date, snapshot_end, source="snapshot"),
            )
            risk_known = True
        elif name:
            risk_warnings = (
                RiskWarningInterval(
                    _kind_from_name(name), snapshot_date, snapshot_end, source="snapshot",
                ),
            )
            risk_known = True
        else:
            risk_warnings = ()
            risk_known = False
        lifetimes.append(InstrumentLifetime(
            symbol=symbol,
            asset_type=asset_type,
            list_date=list_date,
            delist_date=delist_date,
            list_date_known=list_date is not None,
            delist_date_known=delist_date is not None,
            names=names,
            risk_warnings=risk_warnings,
            names_known=bool(names),
            risk_warnings_known=risk_known,
            status=status,
        ))
    return lifetimes

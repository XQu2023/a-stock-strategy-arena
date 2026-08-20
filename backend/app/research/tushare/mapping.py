"""Map Tushare tables onto Phase 1 research types. No second Gate."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from typing import Literal

import numpy as np
import polars as pl

from app.price_limits import numpy_limit_price, price_limit_pct
from app.research.universe import RiskWarningInterval, RiskWarningKind

# Formal Strategy Arena V1 supported research window (Stage B / Stage C).
# This is a research-boundary decision, not a coverage shortcut.
RESEARCH_START_DATE = date(2017, 1, 1)
SUPPORTED_RESEARCH_WINDOW = "SUPPORTED_RESEARCH_WINDOW"

# 2016 is retained in cache and raw files. Do not delete, fabricate, or fill NORMAL.
UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START = date(2016, 1, 1)
UNSUPPORTED_LIMITED_HISTORICAL_ZONE = "UNSUPPORTED_LIMITED_HISTORICAL_ZONE"

# Tushare documents stock_st daily history as reliable from the formal research start.
STOCK_ST_HISTORY_START = RESEARCH_START_DATE
# Stage B/C study window. Alias of RESEARCH_START_DATE; do not point this at 2016.
STUDY_START = RESEARCH_START_DATE
MIN_FACTOR_CHANGES = 2

DAILY_NUMERIC_FIELDS = ("open", "high", "low", "close", "vol", "amount")
ADJ_NUMERIC_FIELDS = ("adj_factor",)
LIMIT_NUMERIC_FIELDS = ("pre_close", "up_limit", "down_limit")
DAILY_BASIC_NUMERIC_FIELDS = (
    "close",
    "turnover_rate",
    "turnover_rate_f",
    "volume_ratio",
    "pe",
    "pe_ttm",
    "pb",
    "ps",
    "ps_ttm",
    "dv_ratio",
    "dv_ttm",
    "total_share",
    "float_share",
    "free_share",
    "total_mv",
    "circ_mv",
)
DATE_FIELDS = ("list_date", "delist_date", "trade_date", "cal_date")

Board = Literal["main", "chinext", "star", "bj"]
StProvenance = Literal["normal", "st_row", "unknown"]


class NumericFieldError(ValueError):
    """A research-critical numeric field contained a non-numeric value."""


def parse_tushare_date(value: object) -> date | None:
    if value is None:
        return None
    if isinstance(value, date) and not hasattr(value, "hour"):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "nan"}:
        return None
    if len(text) >= 10 and text[4] == "-" and text[7] == "-":
        return date.fromisoformat(text[:10])
    if len(text) == 8 and text.isdigit():
        return date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    return None


def yyyymmdd(value: date) -> str:
    return value.strftime("%Y%m%d")


def board_of(ts_code: str, market: str | None = None) -> Board:
    code = str(ts_code or "")
    label = str(market or "")
    if code.endswith(".BJ") or "北交" in label:
        return "bj"
    if code.startswith(("688", "689")) or "科创" in label:
        return "star"
    if code.startswith(("300", "301")) or "创业" in label:
        return "chinext"
    return "main"


def st_kind_from_row(name: object, type_value: object = None) -> RiskWarningKind:
    text = str(name or "").upper().replace("\uff0a", "*")
    if "*ST" in text:
        return "*ST"
    if "ST" in text:
        return "ST"
    extra = str(type_value or "").upper()
    if extra and extra not in {"", "NONE", "NULL"}:
        return "risk_warning"
    return "ST"


def archive_fetch_start(stage: str, window_start: date) -> date:
    """Reuse 2016-span cache files for B/C. The research denominator stays window_start."""
    if stage in {"B", "C"}:
        return UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START
    return window_start


def research_boundary(*, window_start: date, window_end: date) -> dict[str, object]:
    """Describe the formal window. 2016 remains an unsupported zone, not a deleted year."""
    supported = window_start >= RESEARCH_START_DATE
    zone_end = RESEARCH_START_DATE - timedelta(days=1)
    return {
        "formal_research_start": RESEARCH_START_DATE.isoformat(),
        "window_start": window_start.isoformat(),
        "window_end": window_end.isoformat(),
        "supported_research_window": (
            SUPPORTED_RESEARCH_WINDOW if supported else UNSUPPORTED_LIMITED_HISTORICAL_ZONE
        ),
        "unsupported_limited_historical_zone": UNSUPPORTED_LIMITED_HISTORICAL_ZONE,
        "unsupported_limited_historical_zone_start": (
            UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START.isoformat()
        ),
        "unsupported_limited_historical_zone_end": zone_end.isoformat(),
        "year_2016_is_unsupported_limited_historical_zone": True,
        "year_2016_not_deleted": True,
        "year_2016_not_filled_normal": True,
    }


def stage_audit_stem(stage: str, start: date) -> str:
    """Versioned B/C audit names so legacy stage_B.json is never overwritten."""
    if stage in {"B", "C"}:
        return f"stage_{stage}_{start.year}_boundary"
    return f"stage_{stage}"


def sample_audit_stem(stage: str, start: date) -> str:
    if stage in {"B", "C"}:
        return f"sample_{stage}_{start.year}_boundary"
    return f"sample_{stage}"


def summary_audit_stem(stage: str, start: date | None = None) -> str:
    if stage in {"B", "C"} and start is not None:
        return f"summary_{stage}_{start.year}_boundary"
    if stage == "all":
        return "summary"
    return f"summary_{stage}"


def st_coverage_start(observed_dates: list[date] | None = None) -> date:
    """Proven stock_st coverage. Earlier study days stay UNKNOWN, not NORMAL."""
    start = STOCK_ST_HISTORY_START
    known = [value for value in (observed_dates or []) if value is not None]
    if known and min(known) < start:
        return min(known)
    return start


def resolve_st_status(
    *,
    trade_date: date,
    query_ok: bool,
    coverage_complete: bool,
    coverage_start: date,
    coverage_end: date | None,
    row_kind: RiskWarningKind | None,
) -> tuple[str, bool, StProvenance]:
    """Return (st_status, st_known, provenance).

    A: successful query, symbol absent that day → NORMAL
    B: row present → ST / *ST / risk_warning
    C: request failed / date outside proven coverage / incomplete → UNKNOWN

    Never: missing symbol = UNKNOWN
    Never: interface failure = NORMAL
    """
    if not query_ok or not coverage_complete:
        return "unknown", False, "unknown"
    if trade_date < coverage_start:
        return "unknown", False, "unknown"
    if coverage_end is not None and trade_date > coverage_end:
        return "unknown", False, "unknown"
    if row_kind is not None:
        return row_kind, True, "st_row"
    return "normal", True, "normal"


def cast_numeric_columns(frame: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame:
    """Explicit Float64 for research numerics. Invalid strings fail, not null."""
    if frame.is_empty():
        exprs = []
        for name in columns:
            if name in frame.columns:
                exprs.append(pl.col(name).cast(pl.Float64))
        return frame.with_columns(exprs) if exprs else frame
    out = frame
    for name in columns:
        if name not in out.columns:
            continue
        out = out.with_columns(_float64_or_raise(out[name], name).alias(name))
    return out


def _float64_or_raise(series: pl.Series, field: str) -> pl.Series:
    if series.dtype.is_numeric():
        return series.cast(pl.Float64)
    if series.dtype == pl.Null:
        return series.cast(pl.Float64)
    if series.dtype in (pl.Utf8, pl.String):
        stripped = series.cast(pl.Utf8).str.strip_chars()
        empty = series.is_null() | stripped.is_in(["", "None", "none", "null", "NULL", "nan", "NaN"])
        parsed = stripped.cast(pl.Float64, strict=False)
        invalid = (~empty) & parsed.is_null()
        if bool(invalid.any()):
            sample = series.filter(invalid)[0]
            raise NumericFieldError(f"{field} has non-numeric value {sample!r}")
        return parsed
    # Unexpected dtype: try strict numeric, otherwise flag.
    try:
        return series.cast(pl.Float64, strict=True)
    except (TypeError, ValueError, pl.exceptions.ComputeError, pl.exceptions.InvalidOperationError) as exc:
        raise NumericFieldError(f"{field} has non-numeric dtype {series.dtype}") from exc


def typed_stk_limit_frame(frame: pl.DataFrame) -> pl.DataFrame:
    return cast_numeric_columns(frame, LIMIT_NUMERIC_FIELDS)


def typed_daily_frame(frame: pl.DataFrame) -> pl.DataFrame:
    return cast_numeric_columns(frame, DAILY_NUMERIC_FIELDS)


def typed_adj_factor_frame(frame: pl.DataFrame) -> pl.DataFrame:
    return cast_numeric_columns(frame, ADJ_NUMERIC_FIELDS)


def typed_daily_basic_frame(frame: pl.DataFrame) -> pl.DataFrame:
    return cast_numeric_columns(frame, DAILY_BASIC_NUMERIC_FIELDS)


def _day_kind(
    cursor: date,
    *,
    kind_by_day: dict[date, RiskWarningKind],
    successful_days: set[date] | None,
    open_days: set[date] | None,
) -> RiskWarningKind:
    if successful_days is None:
        return kind_by_day.get(cursor, "normal")
    if open_days is not None and cursor not in open_days:
        return kind_by_day.get(cursor, "normal")
    if cursor in successful_days:
        return kind_by_day.get(cursor, "normal")
    return "unknown"


def risk_intervals_from_stock_st(
    rows: pl.DataFrame,
    *,
    query_ok: bool,
    coverage_complete: bool,
    study_start: date,
    study_end: date,
    observed_dates: list[date] | None = None,
    successful_days: set[date] | None = None,
    open_days: set[date] | None = None,
) -> tuple[tuple[RiskWarningInterval, ...], bool]:
    if successful_days is None and (not query_ok or not coverage_complete):
        return (), False
    coverage_start = st_coverage_start(observed_dates)
    intervals: list[RiskWarningInterval] = []
    if study_start < coverage_start:
        intervals.append(RiskWarningInterval(
            "unknown", study_start, coverage_start, source="historical",
        ))
    kind_by_day: dict[date, RiskWarningKind] = {}
    if not rows.is_empty() and "trade_date" in rows.columns:
        for row in rows.iter_rows(named=True):
            day = parse_tushare_date(row.get("trade_date"))
            if day is None:
                continue
            kind_by_day[day] = st_kind_from_row(row.get("name"), row.get("type"))
    cursor = max(study_start, coverage_start)
    end = study_end + timedelta(days=1)
    while cursor < end:
        kind = _day_kind(
            cursor,
            kind_by_day=kind_by_day,
            successful_days=successful_days,
            open_days=open_days,
        )
        run_end = cursor + timedelta(days=1)
        while run_end < end and _day_kind(
            run_end,
            kind_by_day=kind_by_day,
            successful_days=successful_days,
            open_days=open_days,
        ) == kind:
            run_end += timedelta(days=1)
        intervals.append(RiskWarningInterval(kind, cursor, run_end, source="historical"))
        cursor = run_end
    return tuple(intervals), True


def daily_to_raw_ohlcv(frame: pl.DataFrame) -> pl.DataFrame:
    """Map Tushare daily (unadjusted) onto research raw OHLCV. No qfq/hfq."""
    if frame.is_empty():
        return pl.DataFrame(schema={
            "symbol": pl.Utf8,
            "date": pl.Date,
            "raw_open": pl.Float64,
            "raw_high": pl.Float64,
            "raw_low": pl.Float64,
            "raw_close": pl.Float64,
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
            "amount": pl.Float64,
        })
    typed = typed_daily_frame(frame)
    renamed = typed.rename({
        "ts_code": "symbol",
        "trade_date": "date",
        "open": "raw_open",
        "high": "raw_high",
        "low": "raw_low",
        "close": "raw_close",
        "vol": "volume",
    }, strict=False)
    if "date" in renamed.columns:
        renamed = renamed.with_columns(
            pl.col("date").map_elements(parse_tushare_date, return_dtype=pl.Date)
        )
    for col in ("raw_open", "raw_high", "raw_low", "raw_close", "volume"):
        if col not in renamed.columns:
            renamed = renamed.with_columns(pl.lit(None, dtype=pl.Float64).alias(col))
    amount = (
        pl.col("amount")
        if "amount" in renamed.columns
        else pl.lit(None, dtype=pl.Float64)
    )
    return renamed.select(
        pl.col("symbol").cast(pl.Utf8),
        pl.col("date"),
        pl.col("raw_open"),
        pl.col("raw_high"),
        pl.col("raw_low"),
        pl.col("raw_close"),
        pl.col("raw_open").alias("open"),
        pl.col("raw_high").alias("high"),
        pl.col("raw_low").alias("low"),
        pl.col("raw_close").alias("close"),
        pl.col("volume"),
        amount.alias("amount"),
    )


def adj_factor_events(frame: pl.DataFrame) -> pl.DataFrame:
    """Convert Tushare cumulative adj_factor into per-event ex_factor for DataView."""
    if frame.is_empty():
        return pl.DataFrame(schema={
            "symbol": pl.Utf8, "trade_date": pl.Date, "ex_factor": pl.Float64,
        })
    typed = typed_adj_factor_frame(frame)
    renamed = typed.rename({"ts_code": "symbol"}, strict=False)
    date_col = "trade_date" if "trade_date" in renamed.columns else "date"
    work = renamed.with_columns(
        pl.col("symbol").cast(pl.Utf8),
        pl.col(date_col).map_elements(parse_tushare_date, return_dtype=pl.Date).alias("trade_date"),
        pl.col("adj_factor"),
    ).drop_nulls(["symbol", "trade_date", "adj_factor"]).sort(["symbol", "trade_date"])
    prev = pl.col("adj_factor").shift(1).over("symbol")
    ratio = pl.col("adj_factor") / prev
    events = work.with_columns(ratio.alias("ex_factor")).filter(
        pl.col("ex_factor").is_not_null()
        & pl.col("ex_factor").is_finite()
        & ((pl.col("ex_factor") - 1.0).abs() > 1e-8)
    )
    return events.select("symbol", "trade_date", "ex_factor")


def count_factor_changes(frame: pl.DataFrame) -> dict[str, int]:
    """Count adj_factor changes (factor_t != factor_t-1), not daily row counts."""
    events = adj_factor_events(frame)
    if events.is_empty():
        return {}
    counts = events.group_by("symbol").len()
    return {str(row["symbol"]): int(row["len"]) for row in counts.iter_rows(named=True)}


def derived_limit_prices(
    symbol: str,
    trade_date: date,
    pre_close: float | None,
    *,
    is_risk_warning: bool,
) -> tuple[float | None, float | None]:
    """Theory prices from PIT rules. Invalid pre_close must not become 0-limits."""
    if pre_close is None:
        return None, None
    try:
        previous = float(pre_close)
    except (TypeError, ValueError):
        return None, None
    if not np.isfinite(previous) or previous <= 0:
        return None, None
    pct = price_limit_pct(symbol, trade_date, is_risk_warning=is_risk_warning)
    prev_arr = np.array([previous], dtype=np.float64)
    pct_arr = np.array([pct], dtype=np.float64)
    up = float(numpy_limit_price(prev_arr, pct_arr, up=True)[0])
    down = float(numpy_limit_price(prev_arr, pct_arr, up=False)[0])
    return up, down

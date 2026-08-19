"""Window-aware stratified sample. Report real shortfalls; never fabricate a bucket."""
from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date

import polars as pl

from app.price_limits import BJ_BOARD_START, CHINEXT_BOARD_START, STAR_BOARD_START
from app.research.tushare.mapping import (
    RESEARCH_START_DATE,
    board_of,
    parse_tushare_date,
    st_kind_from_row,
)
from app.research.tushare.normalize import expected_days

CATEGORIES = (
    "A_main_listed",
    "B_hist_st",
    "C_hist_star_st",
    "D_cap_off",
    "E_delisted",
    "F_chinext",
    "G_star",
    "H_bj",
    "I_suspend",
    "J_multi_adj",
    "K_ipo_after_2016",
    "L_old_listed",
)

# Rare in-window buckets first. D before B so cap-off names are not consumed as generic ST.
FILL_ORDER = (
    "E_delisted",
    "C_hist_star_st",
    "D_cap_off",
    "B_hist_st",
    "I_suspend",
    "J_multi_adj",
    "H_bj",
    "G_star",
    "F_chinext",
    "K_ipo_after_2016",
    "L_old_listed",
    "A_main_listed",
)

STAGE_QUOTAS = {
    "A": {
        "E_delisted": 2, "C_hist_star_st": 2, "B_hist_st": 2, "D_cap_off": 1,
        "H_bj": 2, "I_suspend": 1, "J_multi_adj": 2, "G_star": 2, "F_chinext": 2,
        "K_ipo_after_2016": 2, "L_old_listed": 1, "A_main_listed": 1,
    },
    "B": {
        "E_delisted": 10, "C_hist_star_st": 8, "B_hist_st": 8, "D_cap_off": 6,
        "H_bj": 6, "I_suspend": 6, "J_multi_adj": 8, "G_star": 8, "F_chinext": 10,
        "K_ipo_after_2016": 10, "L_old_listed": 10, "A_main_listed": 10,
    },
    "C": {
        "E_delisted": 50, "C_hist_star_st": 45, "B_hist_st": 45, "D_cap_off": 30,
        "H_bj": 25, "I_suspend": 25, "J_multi_adj": 30, "G_star": 40, "F_chinext": 50,
        "K_ipo_after_2016": 45, "L_old_listed": 45, "A_main_listed": 70,
    },
}

NO_OVERLAP_FUTURE_LIST = "NO_LIFECYCLE_OVERLAP_FUTURE_LIST"
NO_OVERLAP_DELISTED_BEFORE = "NO_LIFECYCLE_OVERLAP_DELISTED_BEFORE"
UNKNOWN_LIST_DATE = "UNKNOWN_LIST_DATE"
UNKNOWN_DELIST_DATE = "UNKNOWN_DELIST_DATE"
ZERO_EXPECTED_DAYS = "ZERO_EXPECTED_DAYS"


@dataclass(frozen=True)
class SampleMember:
    symbol: str
    board: str
    list_status: str
    list_date: date | None
    delist_date: date | None
    categories: tuple[str, ...]
    primary: str
    expected_days_in_window: int = 0


@dataclass
class SampleComposition:
    stage: str
    requested: int
    actual: int
    members: tuple[SampleMember, ...]
    available: dict[str, int] = field(default_factory=dict)
    selected: dict[str, int] = field(default_factory=dict)
    shortfalls: dict[str, str] = field(default_factory=dict)
    not_applicable: dict[str, str] = field(default_factory=dict)
    window_eligible_candidates: int = 0
    window_ineligible_candidates: int = 0
    exclusions: tuple[dict[str, str], ...] = ()
    sample_with_expected_days: int = 0
    sample_zero_expected_days: int = 0

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "sample_requested": self.requested,
            "sample_actual": self.actual,
            "requested": self.requested,
            "actual": self.actual,
            "sample_with_expected_days": self.sample_with_expected_days,
            "sample_zero_expected_days": self.sample_zero_expected_days,
            "window_eligible_candidates": self.window_eligible_candidates,
            "window_ineligible_candidates": self.window_ineligible_candidates,
            "available": dict(self.available),
            "selected": dict(self.selected),
            "shortfalls": dict(self.shortfalls),
            "not_applicable": dict(self.not_applicable),
            "exclusions": list(self.exclusions[:200]),
            "members": [
                {
                    "symbol": item.symbol,
                    "board": item.board,
                    "list_status": item.list_status,
                    "list_date": item.list_date.isoformat() if item.list_date else None,
                    "delist_date": item.delist_date.isoformat() if item.delist_date else None,
                    "primary": item.primary,
                    "categories": list(item.categories),
                    "expected_days_in_window": item.expected_days_in_window,
                }
                for item in self.members
            ],
        }


def not_applicable_categories(stage_end: date) -> dict[str, str]:
    """Boards that did not exist yet in this stage window. Not a shortfall."""
    out: dict[str, str] = {}
    board_starts = {
        "F_chinext": ("ChiNext", CHINEXT_BOARD_START),
        "G_star": ("STAR", STAR_BOARD_START),
        "H_bj": ("BJ", BJ_BOARD_START),
    }
    for category, (label, first_day) in board_starts.items():
        if stage_end < first_day:
            out[category] = (
                f"{label} board first listed {first_day.isoformat()}; "
                f"stage_end {stage_end.isoformat()} is NOT_APPLICABLE"
            )
    return out


def window_exclude_reason(
    *,
    list_date: date | None,
    delist_date: date | None,
    list_status: str,
    stage_start: date,
    stage_end: date,
    expected_n: int | None = None,
) -> str | None:
    """Return why a name cannot enter this stage, or None if window-eligible."""
    if list_date is None:
        return UNKNOWN_LIST_DATE
    if list_date > stage_end:
        return NO_OVERLAP_FUTURE_LIST
    if delist_date is not None and delist_date < stage_start:
        return NO_OVERLAP_DELISTED_BEFORE
    if str(list_status).upper() == "D" and delist_date is None:
        return UNKNOWN_DELIST_DATE
    if expected_n is not None and expected_n <= 0:
        return ZERO_EXPECTED_DAYS
    return None


def symbols_from_suspend_d(
    frame: pl.DataFrame | None,
    *,
    stage_start: date,
    stage_end: date,
) -> set[str]:
    """I_suspend candidates come only from suspend_d rows inside the stage window."""
    if frame is None or frame.is_empty():
        return set()
    out: set[str] = set()
    date_col = "trade_date" if "trade_date" in frame.columns else "suspend_date"
    for row in frame.iter_rows(named=True):
        day = parse_tushare_date(row.get(date_col) or row.get("trade_date"))
        if day is None or day < stage_start or day > stage_end:
            continue
        symbol = str(row.get("ts_code") or row.get("symbol") or "")
        if symbol:
            out.add(symbol)
    return out


def st_tags_in_window(
    frame: pl.DataFrame | None,
    *,
    stage_start: date,
    stage_end: date,
    trading_days: list[date],
) -> tuple[set[str], set[str], set[str]]:
    """ST / *ST / 摘帽 tags that actually occur inside the stage window."""
    st_symbols: set[str] = set()
    star_st: set[str] = set()
    cap_off: set[str] = set()
    if frame is None or frame.is_empty():
        return st_symbols, star_st, cap_off
    by_symbol: dict[str, list[tuple[date, str]]] = defaultdict(list)
    for row in frame.iter_rows(named=True):
        day = parse_tushare_date(row.get("trade_date"))
        symbol = str(row.get("ts_code") or "")
        if not symbol or day is None or day < stage_start or day > stage_end:
            continue
        by_symbol[symbol].append((day, st_kind_from_row(row.get("name"), row.get("type"))))
    window_days = [day for day in trading_days if stage_start <= day <= stage_end]
    for symbol, events in by_symbol.items():
        kinds = {kind for _day, kind in events}
        if "ST" in kinds:
            st_symbols.add(symbol)
        if "*ST" in kinds:
            star_st.add(symbol)
            st_symbols.add(symbol)
        last_st = max(day for day, _kind in events)
        if any(day > last_st for day in window_days):
            cap_off.add(symbol)
    return st_symbols, star_st, cap_off


def classify_basics(
    basics: pl.DataFrame,
    *,
    st_symbols: set[str] | None = None,
    star_st_symbols: set[str] | None = None,
    cap_off_symbols: set[str] | None = None,
    suspend_symbols: set[str] | None = None,
    multi_adj_symbols: set[str] | None = None,
    study_start: date = RESEARCH_START_DATE,
    stage_start: date | None = None,
    stage_end: date | None = None,
    trading_days: list[date] | None = None,
    eligible_symbols: set[str] | None = None,
    not_applicable: dict[str, str] | None = None,
) -> dict[str, set[str]]:
    del trading_days
    buckets: dict[str, set[str]] = {name: set() for name in CATEGORIES}
    if basics.is_empty():
        return buckets
    st_symbols = st_symbols or set()
    star_st_symbols = star_st_symbols or set()
    cap_off_symbols = cap_off_symbols or set()
    suspend_symbols = suspend_symbols or set()
    multi_adj_symbols = multi_adj_symbols or set()
    blocked = not_applicable or {}
    for row in basics.iter_rows(named=True):
        symbol = str(row.get("ts_code") or row.get("symbol") or "")
        if not symbol:
            continue
        if eligible_symbols is not None and symbol not in eligible_symbols:
            continue
        status = str(row.get("list_status") or "").upper()
        market = str(row.get("market") or "")
        board = board_of(symbol, market)
        listed_on = parse_tushare_date(row.get("list_date"))
        delisted_on = parse_tushare_date(row.get("delist_date"))
        still_listed = status == "L" and delisted_on is None
        ipo_ok = (
            listed_on is not None
            and listed_on > study_start
            and (stage_end is None or listed_on <= stage_end)
        )
        if board == "main":
            buckets["A_main_listed"].add(symbol)
        if symbol in st_symbols:
            buckets["B_hist_st"].add(symbol)
        if symbol in star_st_symbols:
            buckets["C_hist_star_st"].add(symbol)
        if symbol in cap_off_symbols:
            buckets["D_cap_off"].add(symbol)
        later_delist = delisted_on is not None and (
            stage_start is None or delisted_on >= stage_start
        )
        if later_delist:
            buckets["E_delisted"].add(symbol)
        if board == "chinext":
            buckets["F_chinext"].add(symbol)
        if board == "star" and "G_star" not in blocked:
            buckets["G_star"].add(symbol)
        if board == "bj" and "H_bj" not in blocked:
            buckets["H_bj"].add(symbol)
        if symbol in suspend_symbols:
            buckets["I_suspend"].add(symbol)
        if symbol in multi_adj_symbols:
            buckets["J_multi_adj"].add(symbol)
        if ipo_ok:
            buckets["K_ipo_after_2016"].add(symbol)
        if still_listed and listed_on is not None and listed_on < study_start:
            buckets["L_old_listed"].add(symbol)
    for name in blocked:
        buckets[name] = set()
    return buckets


def partition_window_candidates(
    basics: pl.DataFrame,
    *,
    stage_start: date,
    stage_end: date,
    trading_days: list[date],
) -> tuple[set[str], list[dict[str, str]], dict[str, int]]:
    eligible: set[str] = set()
    exclusions: list[dict[str, str]] = []
    expected_by_symbol: dict[str, int] = {}
    catalog = _catalog_rows(basics)
    for symbol, row in catalog.items():
        days = expected_days(
            trading_days,
            list_date=row["list_date"],
            delist_date=row["delist_date"],
            study_start=stage_start,
            study_end=stage_end,
        )
        expected_by_symbol[symbol] = len(days)
        reason = window_exclude_reason(
            list_date=row["list_date"],
            delist_date=row["delist_date"],
            list_status=row["list_status"],
            stage_start=stage_start,
            stage_end=stage_end,
            expected_n=len(days),
        )
        if reason is None:
            eligible.add(symbol)
        else:
            exclusions.append({"symbol": symbol, "reason": reason})
    return eligible, exclusions, expected_by_symbol


def stratified_sample(
    basics: pl.DataFrame,
    buckets: dict[str, set[str]],
    *,
    stage: str,
    seed: int = 42,
    stage_start: date | None = None,
    stage_end: date | None = None,
    trading_days: list[date] | None = None,
    not_applicable: dict[str, str] | None = None,
    poison_pref: set[str] | None = None,
    must_keep: set[str] | None = None,
) -> SampleComposition:
    na = dict(not_applicable or {})
    if stage_end is not None:
        na.update(not_applicable_categories(stage_end))
    quotas = dict(STAGE_QUOTAS[stage])
    for name in na:
        quotas[name] = 0
    requested = sum(quotas.values())
    catalog = _catalog_rows(basics)
    expected_by_symbol: dict[str, int] = {}
    eligible: set[str] | None = None
    exclusions: list[dict[str, str]] = []
    if stage_start is not None and stage_end is not None and trading_days is not None:
        eligible, exclusions, expected_by_symbol = partition_window_candidates(
            basics,
            stage_start=stage_start,
            stage_end=stage_end,
            trading_days=trading_days,
        )
    available = {
        name: len({sym for sym in symbols if eligible is None or sym in eligible})
        for name, symbols in buckets.items()
        if name not in na
    }
    chosen: dict[str, str] = {}
    selected_counts: dict[str, int] = defaultdict(int)
    shortfalls: dict[str, str] = {}
    rng_order = _stable_order(list(catalog), seed)
    keep = must_keep or set()
    for symbol in rng_order:
        if symbol not in keep:
            continue
        if symbol not in catalog:
            continue
        if eligible is not None and symbol not in eligible:
            continue
        primary = next(
            (
                category for category in FILL_ORDER
                if category not in na and symbol in buckets.get(category, set())
            ),
            "A_main_listed",
        )
        chosen[symbol] = primary
        selected_counts[primary] += 1

    for category in FILL_ORDER:
        quota = quotas.get(category, 0)
        if category in na:
            continue
        candidates = [
            symbol for symbol in rng_order
            if symbol in buckets.get(category, set())
            and symbol not in chosen
            and (eligible is None or symbol in eligible)
        ]
        if category == "E_delisted" and stage_start is not None and stage_end is not None:
            candidates = _prefer_delist_in_or_after_window(
                candidates, catalog, stage_start, stage_end,
            )
        if category == "J_multi_adj" and poison_pref:
            candidates = sorted(
                candidates,
                key=lambda symbol: (0 if symbol in poison_pref else 1, rng_order.index(symbol)),
            )
        need = max(0, quota - int(selected_counts[category]))
        take = candidates[:need]
        for symbol in take:
            chosen[symbol] = category
            selected_counts[category] += 1
        if quota > 0 and int(selected_counts[category]) < quota:
            shortfalls[category] = (
                f"requested {quota}, available unused {len(candidates)}, "
                f"catalog {available.get(category, 0)}"
            )

    members: list[SampleMember] = []
    for symbol, primary in chosen.items():
        row = catalog[symbol]
        tags = tuple(
            name for name in CATEGORIES
            if name not in na and symbol in buckets.get(name, set())
        )
        expected_n = expected_by_symbol.get(symbol, 0)
        members.append(SampleMember(
            symbol=symbol,
            board=row["board"],
            list_status=row["list_status"],
            list_date=row["list_date"],
            delist_date=row["delist_date"],
            categories=tags,
            primary=primary,
            expected_days_in_window=expected_n,
        ))
    members.sort(key=lambda item: (item.primary, item.symbol))
    zero = sum(1 for item in members if item.expected_days_in_window <= 0)
    return SampleComposition(
        stage=stage,
        requested=requested,
        actual=len(members),
        members=tuple(members),
        available=available,
        selected=dict(selected_counts),
        shortfalls=shortfalls,
        not_applicable=na,
        window_eligible_candidates=len(eligible) if eligible is not None else len(catalog),
        window_ineligible_candidates=len(exclusions),
        exclusions=tuple(exclusions),
        sample_with_expected_days=len(members) - zero,
        sample_zero_expected_days=zero,
    )


def _prefer_delist_in_or_after_window(
    candidates: list[str],
    catalog: dict[str, dict],
    stage_start: date,
    stage_end: date,
) -> list[str]:
    def rank(symbol: str) -> tuple[int, str]:
        delisted_on = catalog[symbol]["delist_date"]
        if delisted_on is not None and stage_start <= delisted_on <= stage_end:
            return (0, symbol)
        if delisted_on is not None and delisted_on > stage_end:
            return (1, symbol)
        return (2, symbol)
    return sorted(candidates, key=rank)


def _catalog_rows(basics: pl.DataFrame) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if basics.is_empty():
        return out
    for row in basics.iter_rows(named=True):
        symbol = str(row.get("ts_code") or row.get("symbol") or "")
        if not symbol:
            continue
        out[symbol] = {
            "board": board_of(symbol, str(row.get("market") or "")),
            "list_status": str(row.get("list_status") or ""),
            "list_date": parse_tushare_date(row.get("list_date")),
            "delist_date": parse_tushare_date(row.get("delist_date")),
        }
    return out


def _stable_order(symbols: list[str], seed: int) -> list[str]:
    return sorted(
        symbols,
        key=lambda symbol: hashlib.sha1(f"{seed}:{symbol}".encode()).hexdigest(),
    )

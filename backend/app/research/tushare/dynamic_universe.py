"""PIT dynamic A-share universe. Membership uses list/delist dates and board inception only."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import polars as pl

from app.price_limits import BJ_BOARD_START, CHINEXT_BOARD_START, STAR_BOARD_START
from app.research.tushare.mapping import board_of, parse_tushare_date
from app.research.tushare.normalize import lifetime_from_stock_basic
from app.research.universe import HistoricalUniverse, InstrumentLifetime

# Board inception is a PIT fact. Do not list STAR/BJ members before the board exists.
BOARD_INCEPTION = {
    "main": None,
    "chinext": CHINEXT_BOARD_START,
    "star": STAR_BOARD_START,
    "bj": BJ_BOARD_START,
}


@dataclass(frozen=True)
class UniverseMember:
    symbol: str
    board: str
    list_date: date | None
    delist_date: date | None
    list_status: str
    market: str
    name: str
    lifetime: InstrumentLifetime

    @property
    def later_delisted(self) -> bool:
        return self.delist_date is not None

    def effective_start(self, study_start: date) -> date | None:
        if self.list_date is None:
            return None
        start = max(self.list_date, study_start)
        inception = BOARD_INCEPTION.get(self.board)
        if inception is not None:
            start = max(start, inception)
        return start

    def effective_end(self, study_end: date) -> date | None:
        if self.delist_date is None:
            return study_end
        return min(study_end, self.delist_date)


def members_from_stock_basic(frame: pl.DataFrame) -> list[UniverseMember]:
    """Build members from L+D+P stock_basic. Do not drop delisted rows."""
    out: list[UniverseMember] = []
    if frame is None or frame.is_empty():
        return out
    seen: set[str] = set()
    for row in frame.iter_rows(named=True):
        symbol = str(row.get("ts_code") or "")
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        lifetime = lifetime_from_stock_basic(row)
        out.append(UniverseMember(
            symbol=symbol,
            board=board_of(symbol, str(row.get("market") or "")),
            list_date=parse_tushare_date(row.get("list_date")),
            delist_date=parse_tushare_date(row.get("delist_date")),
            list_status=str(row.get("list_status") or "").upper(),
            market=str(row.get("market") or ""),
            name=str(row.get("name") or ""),
            lifetime=lifetime,
        ))
    return out


def listed_on(member: UniverseMember, day: date, *, study_start: date, study_end: date) -> bool:
    """True iff the name belongs on day D using PIT dates + board inception.

    list_status is ignored. Future delist dates only exclude D >= delist_date.
    """
    del study_end
    if not member.lifetime.list_date_known or member.list_date is None:
        return False
    if not member.lifetime.delist_date_known:
        return False
    start = member.effective_start(study_start)
    if start is None or day < start:
        return False
    return member.delist_date is None or day < member.delist_date


def listed_mask(
    members: list[UniverseMember],
    days: list[date],
    *,
    study_start: date,
    study_end: date,
) -> np.ndarray:
    """Shape (n_days, n_members). Vectorized PIT membership."""
    n_days = len(days)
    n_members = len(members)
    mask = np.zeros((n_days, n_members), dtype=bool)
    if n_days == 0 or n_members == 0:
        return mask
    day_ord = np.array([d.toordinal() for d in days], dtype=np.int32)
    start_ord = np.full(n_members, np.iinfo(np.int32).max, dtype=np.int32)
    end_ord = np.full(n_members, study_end.toordinal() + 1, dtype=np.int32)
    valid = np.zeros(n_members, dtype=bool)
    for j, member in enumerate(members):
        if not member.lifetime.list_date_known or member.list_date is None:
            continue
        if not member.lifetime.delist_date_known:
            continue
        start = member.effective_start(study_start)
        if start is None:
            continue
        start_ord[j] = start.toordinal()
        if member.delist_date is not None:
            end_ord[j] = member.delist_date.toordinal()
        valid[j] = True
    mask[:, valid] = (
        (day_ord[:, None] >= start_ord[None, valid])
        & (day_ord[:, None] < end_ord[None, valid])
    )
    return mask


def board_counts(mask: np.ndarray, members: list[UniverseMember]) -> dict[str, np.ndarray]:
    out = {name: np.zeros(mask.shape[0], dtype=np.int32) for name in ("main", "chinext", "star", "bj")}
    boards = np.array([m.board for m in members])
    for name in out:
        cols = boards == name
        if cols.any():
            out[name] = mask[:, cols].sum(axis=1).astype(np.int32)
    return out


def later_delisted_mask(members: list[UniverseMember]) -> np.ndarray:
    return np.array([m.later_delisted for m in members], dtype=bool)


def historical_universe(members: list[UniverseMember]) -> HistoricalUniverse:
    return HistoricalUniverse.from_lifetimes(
        [m.lifetime for m in members],
        includes_delisted=True,
    )


def current_listed_only(members: list[UniverseMember]) -> list[UniverseMember]:
    """Survivor snapshot: drops later-delisted names. Tests must reject this as history."""
    return [m for m in members if m.list_status == "L" and m.delist_date is None]


def membership_uses_current_status(source: str) -> bool:
    """Look-ahead scan helper: daily membership code must not filter list_status."""
    banned = ("list_status == \"L\"", "list_status=='L'", 'list_status == "L"')
    return any(token in source for token in banned)


def ipo_cohort(list_date: date | None) -> str:
    if list_date is None:
        return "unknown"
    return str(list_date.year)


def pick_red_team_examples(
    members: list[UniverseMember],
    days: list[date],
    *,
    study_start: date,
    study_end: date,
) -> dict[str, Any]:
    by_symbol = {m.symbol: m for m in members}

    def first_listed(pred) -> UniverseMember | None:
        for member in members:
            if pred(member):
                return member
        return None

    delist_2017 = first_listed(
        lambda m: m.list_date is not None and m.list_date <= date(2017, 1, 3)
        and m.delist_date is not None and date(2017, 6, 1) <= m.delist_date <= date(2019, 12, 31)
    )
    delist_2020 = first_listed(
        lambda m: m.delist_date is not None and m.delist_date.year >= 2020
        and m.list_date is not None and m.list_date < date(2020, 1, 1)
    )
    ipo_2017 = first_listed(
        lambda m: m.list_date is not None and m.list_date.year == 2017 and m.board == "main"
    )
    ipo_late = first_listed(
        lambda m: m.list_date is not None and m.list_date.year >= 2025
        and m.list_date <= study_end
    )
    star = first_listed(lambda m: m.board == "star" and m.list_date == STAR_BOARD_START)
    bj = first_listed(lambda m: m.board == "bj")
    st_delist = first_listed(
        lambda m: m.delist_date is not None and ("*ST" in m.name or "ST" in m.name.upper())
    )
    long_halt = first_listed(lambda m: m.list_status == "P" or "停牌" in m.name)
    arrangement = first_listed(
        lambda m: "退市整理" in m.name or "整理" in m.name
    )
    cases = {
        "A_listed_2017_later_delisted": _case(delist_2017, days, study_start, study_end),
        "B_delisted_after_2020": _case(delist_2020, days, study_start, study_end),
        "G_ipo_2017": _case(ipo_2017, days, study_start, study_end),
        "H_ipo_2025_2026": _case(ipo_late, days, study_start, study_end),
        "K_st_name_later_delisted": _case(st_delist, days, study_start, study_end),
        "star_first_lister": _case(star, days, study_start, study_end),
        "bj_member": _case(bj, days, study_start, study_end),
        "L_long_halt_or_paused": _case(long_halt, days, study_start, study_end),
        "M_delist_arrangement_name": _case(arrangement, days, study_start, study_end),
    }
    pre_star = _session_before(days, STAR_BOARD_START)
    pre_bj = _session_before(days, BJ_BOARD_START)
    star_open = _session_on_or_after(days, STAR_BOARD_START)
    bj_open = _session_on_or_after(days, BJ_BOARD_START)
    chinext_pre = _session_before(days, date(2020, 8, 24))
    chinext_post = _session_on_or_after(days, date(2020, 8, 24))
    cases["C_star_before_inception"] = {
        "date": None if pre_star is None else pre_star.isoformat(),
        "rule": "STAR universe count must be 0",
    }
    cases["D_star_after_inception"] = {
        "date": None if star_open is None else star_open.isoformat(),
        "rule": "STAR universe count must be > 0",
    }
    cases["E_chinext_pre_post_reform"] = {
        "pre": None if chinext_pre is None else chinext_pre.isoformat(),
        "post": None if chinext_post is None else chinext_post.isoformat(),
        "rule": "ChiNext exists on both sides of 2020-08-24; not an inception date",
    }
    cases["F_bj_before_after_inception"] = {
        "pre": None if pre_bj is None else pre_bj.isoformat(),
        "post": None if bj_open is None else bj_open.isoformat(),
        "rule": "BJ universe count must be 0 before 2021-11-15",
    }
    del by_symbol
    return cases


def _session_before(days: list[date], bound: date) -> date | None:
    prior = [day for day in days if day < bound]
    return prior[-1] if prior else None


def _session_on_or_after(days: list[date], bound: date) -> date | None:
    later = [day for day in days if day >= bound]
    return later[0] if later else None


def _case(
    member: UniverseMember | None,
    days: list[date],
    study_start: date,
    study_end: date,
) -> dict[str, Any]:
    if member is None:
        return {"symbol": None}
    listed_dates = [day for day in days if listed_on(member, day, study_start=study_start, study_end=study_end)]
    return {
        "symbol": member.symbol,
        "name": member.name,
        "board": member.board,
        "list_date": None if member.list_date is None else member.list_date.isoformat(),
        "delist_date": None if member.delist_date is None else member.delist_date.isoformat(),
        "list_status_snapshot": member.list_status,
        "first_listed_session": None if not listed_dates else listed_dates[0].isoformat(),
        "last_listed_session": None if not listed_dates else listed_dates[-1].isoformat(),
        "listed_before_list_date": (
            False if member.list_date is None else
            any(listed_on(member, day, study_start=study_start, study_end=study_end) and day < member.list_date for day in days[:5])
        ),
    }

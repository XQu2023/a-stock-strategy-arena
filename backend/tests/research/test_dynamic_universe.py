"""Phase 3.2.0 PIT dynamic universe red-team tests. Does not change Gate or Stage C."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from app.price_limits import BJ_BOARD_START, STAR_BOARD_START
from app.research.tushare.dynamic_universe import (
    current_listed_only,
    listed_mask,
    listed_on,
    members_from_stock_basic,
)
from app.research.tushare.dynamic_universe_audit import ranking_features_pit
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.pit_validation import independent_pit_verdict
from app.research.universe import HistoricalUniverse, InstrumentLifetime, RiskWarningInterval


def _frame(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows)


def _row(
    ts_code: str,
    *,
    list_date: str,
    delist_date: str | None = None,
    list_status: str = "L",
    market: str = "主板",
    name: str = "测",
) -> dict:
    return {
        "ts_code": ts_code,
        "symbol": ts_code.split(".")[0],
        "name": name,
        "market": market,
        "exchange": "",
        "list_status": list_status,
        "list_date": list_date,
        "delist_date": delist_date,
    }


def _days(start: date, end: date) -> list[date]:
    out = []
    cur = start
    while cur <= end:
        if cur.weekday() < 5:
            out.append(cur)
        cur += timedelta(days=1)
    return out


def test_current_listed_only_is_survivor_bug():
    members = members_from_stock_basic(_frame([
        _row("600000.SH", list_date="19991110", list_status="L"),
        _row("000666.SZ", list_date="19990104", delist_date="20200701", list_status="D", name="退市测"),
    ]))
    days = [date(2018, 5, 2), date(2021, 1, 4)]
    full = listed_mask(members, days, study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))
    survivors = current_listed_only(members)
    surv = listed_mask(survivors, days, study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))
    assert full[0, 1]  # later-delisted is listed in 2018
    assert "000666.SZ" not in [m.symbol for m in survivors]
    assert surv.shape[1] == 1


def test_later_delisted_membership_before_delist():
    members = members_from_stock_basic(_frame([
        _row("000666.SZ", list_date="19990104", delist_date="20200701", list_status="D"),
    ]))
    m = members[0]
    assert listed_on(m, date(2020, 6, 30), study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))
    assert not listed_on(m, date(2020, 7, 1), study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))


def test_pre_list_exclusion():
    members = members_from_stock_basic(_frame([
        _row("601234.SH", list_date="20180322", list_status="L"),
    ]))
    m = members[0]
    assert not listed_on(m, date(2018, 3, 21), study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))
    assert listed_on(m, date(2018, 3, 22), study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))


def test_post_delist_exclusion():
    members = members_from_stock_basic(_frame([
        _row("600297.SH", list_date="20001116", delist_date="20240828", list_status="D"),
    ]))
    m = members[0]
    assert listed_on(m, date(2024, 8, 27), study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))
    assert not listed_on(m, date(2024, 8, 28), study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))


def test_star_inception_zero_before_board():
    members = members_from_stock_basic(_frame([
        _row("688001.SH", list_date="20190722", list_status="L", market="科创板"),
    ]))
    days = _days(date(2019, 7, 1), date(2019, 7, 31))
    mask = listed_mask(members, days, study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))
    before = [i for i, day in enumerate(days) if day < STAR_BOARD_START]
    after = [i for i, day in enumerate(days) if day >= STAR_BOARD_START]
    assert before and int(mask[before, 0].sum()) == 0
    assert after and bool(mask[after[0], 0])


def test_bj_inception_zero_before_board_even_if_tushare_list_date_earlier():
    members = members_from_stock_basic(_frame([
        _row("830001.BJ", list_date="20200727", list_status="L", market="北交所"),
    ]))
    days = _days(date(2021, 11, 1), date(2021, 11, 30))
    mask = listed_mask(members, days, study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))
    before = [i for i, day in enumerate(days) if day < BJ_BOARD_START]
    after = [i for i, day in enumerate(days) if day >= BJ_BOARD_START]
    assert before and int(mask[before, 0].sum()) == 0
    assert after and bool(mask[after[0], 0])


def test_historical_st_is_pit_not_current_name():
    lifetime = InstrumentLifetime(
        symbol="600001.SH",
        asset_type="stock",
        list_date=date(1999, 1, 4),
        risk_warnings=(
            RiskWarningInterval("ST", date(2018, 1, 2), date(2019, 1, 2), source="historical"),
        ),
        risk_warnings_known=True,
        names_known=True,
    )
    universe = HistoricalUniverse.from_lifetimes([lifetime])
    rec_st = universe.get("600001.SH", date(2018, 6, 1))
    rec_ok = universe.get("600001.SH", date(2019, 6, 1))
    assert rec_st is not None and rec_st.risk_warning_kind == "ST"
    assert rec_ok is not None and rec_ok.risk_warning_kind == "normal"


def test_ipo_date_not_before_list_date():
    members = members_from_stock_basic(_frame([
        _row("301999.SZ", list_date="20250310", list_status="L", market="创业板"),
    ]))
    m = members[0]
    assert not listed_on(members[0], date(2025, 3, 9), study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))
    assert m.list_date == date(2025, 3, 10)


def test_frozen_anomaly_days_are_unknown_not_dropped_from_membership():
    members = members_from_stock_basic(_frame([
        _row("600000.SH", list_date="19991110"),
    ]))
    day = min(FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS)
    assert listed_on(members[0], day, study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))


def test_dynamic_ranking_does_not_use_future_close():
    close = np.array([[10.0, 11.0], [10.5, 11.2], [11.0, 20.0], [12.0, 21.0]])
    ret = ranking_features_pit(close, as_of_index=1, window=1)
    mutated = close.copy()
    mutated[2:] = 999.0
    ret2 = ranking_features_pit(mutated, as_of_index=1, window=1)
    assert np.allclose(ret, ret2, equal_nan=True)


def test_market_cap_requires_same_day_daily_basic_not_share_backfill():
    from app.research.tushare.fetch import TushareFetcher
    from app.research.tushare.full_market_fill import reject_current_share_backfill
    assert hasattr(TushareFetcher, "daily_basic")
    with pytest.raises(ValueError, match="forbids today share"):
        reject_current_share_backfill()


def test_future_list_status_does_not_change_past_membership():
    listed = members_from_stock_basic(_frame([
        _row("000001.SZ", list_date="19910403", list_status="L"),
    ]))
    later_d = members_from_stock_basic(_frame([
        _row("000001.SZ", list_date="19910403", delist_date="20200701", list_status="D"),
    ]))
    day = date(2018, 5, 2)
    assert listed_on(listed[0], day, study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))
    assert listed_on(later_d[0], day, study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))


def test_membership_ignores_list_status_l_filter():
    import inspect

    from app.research.tushare import dynamic_universe as mod
    body = inspect.getsource(mod.listed_on)
    assert "member.list_status" not in body


def test_dynamic_universe_pit_verdict_requires_poison_and_zero_mismatch():
    assert independent_pit_verdict(tested=10, mismatch_count=0, poison_visible=True) == "PASS"
    assert independent_pit_verdict(tested=10, mismatch_count=1, poison_visible=True) == "FAIL"
    assert independent_pit_verdict(tested=10, mismatch_count=0, poison_visible=False) == "FAIL"


def test_sample_membership_is_deterministic():
    rows = [
        _row("600000.SH", list_date="19991110"),
        _row("000001.SZ", list_date="19910403"),
        _row("000001.SZ", list_date="19910403"),
    ]
    a = [m.symbol for m in members_from_stock_basic(_frame(rows))]
    b = [m.symbol for m in members_from_stock_basic(_frame(rows))]
    assert a == b
    assert a.count("000001.SZ") == 1


def test_chinext_exists_before_2020_reform():
    members = members_from_stock_basic(_frame([
        _row("300001.SZ", list_date="20091030", list_status="L", market="创业板"),
    ]))
    m = members[0]
    assert listed_on(m, date(2017, 1, 3), study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))
    assert listed_on(m, date(2020, 8, 21), study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))
    assert listed_on(m, date(2020, 8, 24), study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))


def test_ipo_after_window_end_never_listed_in_window():
    members = members_from_stock_basic(_frame([
        _row("601888.SH", list_date="20260819", list_status="L"),
    ]))
    days = [date(2026, 8, 17), date(2026, 8, 18)]
    mask = listed_mask(members, days, study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))
    assert not mask.any()


def test_listed_mask_matches_listed_on():
    members = members_from_stock_basic(_frame([
        _row("600000.SH", list_date="19991110"),
        _row("688001.SH", list_date="20190722", market="科创板"),
        _row("000666.SZ", list_date="19990104", delist_date="20200701", list_status="D"),
    ]))
    days = [date(2017, 1, 3), date(2019, 7, 19), date(2019, 7, 22), date(2020, 6, 30), date(2020, 7, 1)]
    mask = listed_mask(members, days, study_start=date(2017, 1, 1), study_end=date(2026, 8, 18))
    for i, day in enumerate(days):
        for j, member in enumerate(members):
            assert bool(mask[i, j]) is listed_on(
                member, day, study_start=date(2017, 1, 1), study_end=date(2026, 8, 18)
            )


def test_execution_smoke_module_preserves_stage_c_artifact_names():
    from app.research.tushare.dynamic_universe_audit import PRESERVED_STAGE_C, SAMPLE_C_AUDIT_NAME
    assert SAMPLE_C_AUDIT_NAME in PRESERVED_STAGE_C
    assert "sample_C_2017_boundary" in PRESERVED_STAGE_C

"""Phase 2.1.2: PIT limit regimes, pre_close fail-closed, stk_limit precedence."""
from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from app.price_limits import (
    CHINEXT_REFORM_DATE,
    CHINEXT_REFORM_LAST_LEGACY_DATE,
    numpy_limit_price,
    price_limit_pct,
    resolve_limit_regime,
)
from app.research.tushare.audit import compare_limits
from app.research.tushare.limits import (
    IPO_FIRST_DAYS_SPECIAL,
    MATCH,
    MISSING_PRE_CLOSE,
    ROUNDING_ONLY,
    ROUNDING_TOLERANCE,
    ZERO_PRE_CLOSE,
    canonical_limit_prices,
    canonical_limit_source,
    classify_limit_row,
    infer_limit_pct,
)
from app.research.tushare.mapping import derived_limit_prices


def test_missing_pre_close_never_becomes_zero_expected_limit():
    for raw in (None, "", 0, 0.0, "0", float("nan")):
        up, down = derived_limit_prices(
            "600000.SH", date(2019, 1, 3), raw if raw != float("nan") else float("nan"),
            is_risk_warning=False,
        )
        assert up is None
        assert down is None
    matched, mismatch = compare_limits(
        symbol="600877.SH",
        trade_date=date(2019, 3, 25),
        board="main",
        st_status="ST",
        pre_close=0.0,
        actual_up=6.04,
        actual_down=5.46,
    )
    assert matched is False
    assert mismatch is not None
    assert mismatch.expected_up is None
    assert mismatch.expected_down is None
    assert mismatch.expected_up != 0
    assert mismatch.classification == ZERO_PRE_CLOSE
    missing = classify_limit_row(
        symbol="600000.SH",
        trade_date=date(2019, 1, 3),
        board="main",
        st_status="normal",
        pre_close_raw=None,
        actual_up_raw=11.0,
        actual_down_raw=9.0,
    )
    assert missing.classification == MISSING_PRE_CLOSE
    assert missing.expected_up is None
    assert missing.exclude_from_rule_validation is True


def test_main_normal_10pct():
    assert price_limit_pct("600000.SH", date(2019, 1, 3), is_risk_warning=False) == 0.10
    matched, mismatch = compare_limits(
        symbol="600000.SH",
        trade_date=date(2019, 1, 3),
        board="main",
        st_status="normal",
        pre_close=10.0,
        actual_up=11.0,
        actual_down=9.0,
    )
    assert matched is True
    assert mismatch is None


def test_main_st_5pct_on_applicable_historical_date():
    day = date(2019, 1, 3)
    assert price_limit_pct("600001.SH", day, is_risk_warning=True) == 0.05
    matched, mismatch = compare_limits(
        symbol="600001.SH",
        trade_date=day,
        board="main",
        st_status="ST",
        pre_close=10.0,
        actual_up=10.50,
        actual_down=9.50,
    )
    assert matched is True
    assert mismatch is None


def test_chinext_pre_reform_10pct():
    day = CHINEXT_REFORM_LAST_LEGACY_DATE
    assert price_limit_pct("300001.SZ", day, is_risk_warning=False) == 0.10
    assert resolve_limit_regime("300001.SZ", day).key == "CHINEXT_PRE_2020_REGIME"
    matched, _ = compare_limits(
        symbol="300177.SZ",
        trade_date=date(2019, 1, 3),
        board="chinext",
        st_status="normal",
        pre_close=10.0,
        actual_up=11.0,
        actual_down=9.0,
    )
    assert matched is True


def test_chinext_post_reform_20pct():
    day = CHINEXT_REFORM_DATE
    assert price_limit_pct("300001.SZ", day, is_risk_warning=False) == 0.20
    assert price_limit_pct("300001.SZ", day, is_risk_warning=True) == 0.20
    matched, _ = compare_limits(
        symbol="300001.SZ",
        trade_date=day,
        board="chinext",
        st_status="normal",
        pre_close=10.0,
        actual_up=12.0,
        actual_down=8.0,
    )
    assert matched is True


def test_star_20pct():
    assert price_limit_pct("688001.SH", date(2019, 7, 22), is_risk_warning=True) == 0.20
    matched, _ = compare_limits(
        symbol="688001.SH",
        trade_date=date(2020, 1, 6),
        board="star",
        st_status="normal",
        pre_close=10.0,
        actual_up=12.0,
        actual_down=8.0,
    )
    assert matched is True


def test_bj_30pct():
    assert price_limit_pct("830001.BJ", date(2021, 11, 15), is_risk_warning=False) == 0.30
    matched, _ = compare_limits(
        symbol="830001.BJ",
        trade_date=date(2022, 1, 4),
        board="bj",
        st_status="normal",
        pre_close=10.0,
        actual_up=13.0,
        actual_down=7.0,
    )
    assert matched is True


def test_chinext_reform_boundary_before_and_after():
    assert CHINEXT_REFORM_LAST_LEGACY_DATE < CHINEXT_REFORM_DATE
    before = price_limit_pct("300001.SZ", CHINEXT_REFORM_LAST_LEGACY_DATE)
    after = price_limit_pct("300001.SZ", CHINEXT_REFORM_DATE)
    assert before == 0.10
    assert after == 0.20
    assert resolve_limit_regime("300001.SZ", date(2020, 8, 23)).key == "CHINEXT_PRE_2020_REGIME"


def test_rounding_only_classification():
    check = classify_limit_row(
        symbol="600000.SH",
        trade_date=date(2019, 1, 3),
        board="main",
        st_status="normal",
        pre_close_raw=10.0,
        actual_up_raw=11.01,
        actual_down_raw=8.99,
    )
    assert check.matched is False
    assert check.classification == ROUNDING_ONLY
    assert check.abs_diff_up == pytest.approx(0.01)
    assert check.abs_diff_down == pytest.approx(0.01)
    assert ROUNDING_TOLERANCE == 0.01
    expected_up = float(numpy_limit_price(
        np.array([10.0]),
        np.array([0.10]),
        up=True,
    )[0])
    assert expected_up == pytest.approx(11.0)


def test_actual_limit_rule_inference():
    assert infer_limit_pct(10.0, 10.50, 9.50) == 0.05
    assert infer_limit_pct(10.0, 11.0, 9.0) == 0.10
    assert infer_limit_pct(10.0, 12.0, 8.0) == 0.20
    assert infer_limit_pct(10.0, 13.0, 7.0) == 0.30
    assert infer_limit_pct(10.0, 11.01, 8.99) == 0.10
    assert infer_limit_pct(10.0, 14.40, 5.60) is None
    check = classify_limit_row(
        symbol="300177.SZ",
        trade_date=date(2019, 1, 3),
        board="chinext",
        st_status="normal",
        pre_close_raw=10.0,
        actual_up_raw=11.0,
        actual_down_raw=9.0,
    )
    assert check.pct_rule_inferred_from_actual == 0.10
    assert check.pct_rule_expected == 0.10
    assert check.classification == MATCH


def test_special_listing_day_not_forced_through_normal_rule():
    check = classify_limit_row(
        symbol="600000.SH",
        trade_date=date(2019, 1, 9),
        board="main",
        st_status="normal",
        pre_close_raw=10.0,
        actual_up_raw=14.40,
        actual_down_raw=5.60,
        list_date=date(2019, 1, 9),
    )
    assert check.matched is False
    assert check.classification == IPO_FIRST_DAYS_SPECIAL
    assert check.exclude_from_rule_validation is True
    assert check.canonical_source == "stk_limit"
    unknown = classify_limit_row(
        symbol="600000.SH",
        trade_date=date(2019, 6, 3),
        board="main",
        st_status="normal",
        pre_close_raw=10.0,
        actual_up_raw=14.40,
        actual_down_raw=5.60,
        list_date=date(2010, 1, 4),
    )
    assert unknown.classification == "UNKNOWN_RULE"
    assert unknown.exclude_from_rule_validation is True


def test_actual_stk_limit_precedence_when_present():
    up, down, source = canonical_limit_prices(
        actual_up=11.01,
        actual_down=8.99,
        symbol="600000.SH",
        trade_date=date(2019, 1, 3),
        st_status="ST",
        pre_close=10.0,
    )
    assert source == "stk_limit"
    assert up == 11.01
    assert down == 8.99
    check = classify_limit_row(
        symbol="600000.SH",
        trade_date=date(2019, 1, 3),
        board="main",
        st_status="ST",
        pre_close_raw=10.0,
        actual_up_raw=11.01,
        actual_down_raw=8.99,
    )
    assert check.canonical_source == "stk_limit"
    assert check.pct_rule_expected == 0.05


def test_fallback_only_when_historical_rule_fully_known():
    assert canonical_limit_source(
        actual_up=None,
        actual_down=None,
        symbol="600000.SH",
        trade_date=date(2019, 1, 3),
        st_known=True,
        pre_close=10.0,
    ) == "rule_fallback"
    up, down, source = canonical_limit_prices(
        actual_up=None,
        actual_down=None,
        symbol="600000.SH",
        trade_date=date(2019, 1, 3),
        st_status="normal",
        pre_close=10.0,
    )
    assert source == "rule_fallback"
    assert up == pytest.approx(11.0)
    assert down == pytest.approx(9.0)
    assert canonical_limit_source(
        actual_up=None,
        actual_down=None,
        symbol="600000.SH",
        trade_date=date(2019, 1, 3),
        st_known=False,
        pre_close=10.0,
    ) == "unknown"
    assert canonical_limit_source(
        actual_up=None,
        actual_down=None,
        symbol="300001.SZ",
        trade_date=date(2019, 1, 3),
        st_known=False,
        pre_close=10.0,
    ) == "unknown"
    assert canonical_limit_source(
        actual_up=None,
        actual_down=None,
        symbol="300001.SZ",
        trade_date=date(2021, 1, 4),
        st_known=False,
        pre_close=10.0,
    ) == "rule_fallback"
    assert canonical_limit_source(
        actual_up=None,
        actual_down=None,
        symbol="600000.SH",
        trade_date=date(2019, 1, 3),
        st_known=True,
        pre_close=None,
    ) == "unknown"
    assert canonical_limit_source(
        actual_up=None,
        actual_down=None,
        symbol="688001.SH",
        trade_date=date(2019, 1, 3),
        st_known=True,
        pre_close=10.0,
    ) == "unknown"
    missing_actual = canonical_limit_prices(
        actual_up=None,
        actual_down=None,
        symbol="600000.SH",
        trade_date=date(2019, 1, 3),
        st_status="unknown",
        pre_close=10.0,
    )
    assert missing_actual == (None, None, "unknown")

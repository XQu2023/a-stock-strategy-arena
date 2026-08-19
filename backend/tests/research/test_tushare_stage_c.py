"""Stage C pressure sample and integrity regressions. Does not change Gate or strategy."""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from app.price_limits import limit_depends_on_risk_warning
from app.research import gate as gate_mod
from app.research.gate import BLOCKING_REASONS, UNKNOWN_ST_STATUS
from app.research.tradability import MarketBar, TradabilityContext, TradabilityEngine
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.mapping import RESEARCH_START_DATE
from app.research.tushare.pit_validation import (
    FROZEN_STAGE_B_END,
    FROZEN_STAGE_B_START,
    PIT_AUDIT_NAME,
)
from app.research.tushare.sample import (
    STAGE_QUOTAS,
    classify_basics,
    stratified_sample,
)
from app.research.tushare.stage_c import (
    SAMPLE_C_AUDIT_NAME,
    STAGE_C_AUDIT_NAME,
    STAGE_C_EXTRA,
    extra_pressure_buckets,
)
from app.research.universe import HistoricalUniverse, InstrumentLifetime, RiskWarningInterval

AUDIT_ROOT = Path(__file__).resolve().parents[3] / "data" / "research" / "tushare" / "audit"


def _row(ts_code: str, *, list_date: str, delist_date: str | None = None, list_status: str = "L", market: str = "主板") -> dict:
    return {
        "ts_code": ts_code, "name": "测", "market": market,
        "list_status": list_status, "list_date": list_date, "delist_date": delist_date,
    }


def test_stage_c_sample_is_deterministic():
    basics = pl.DataFrame([
        _row(f"60000{i}.SH", list_date="19990104") for i in range(5)
    ] + [
        _row("000001.SZ", list_date="19910403", delist_date="20200701", list_status="D"),
    ])
    buckets = classify_basics(
        basics,
        st_symbols={"600000.SH"},
        star_st_symbols=set(),
        cap_off_symbols=set(),
        suspend_symbols=set(),
        multi_adj_symbols={"600001.SH"},
        stage_start=date(2017, 1, 1),
        stage_end=date(2026, 8, 18),
        trading_days=[date(2017, 1, 3), date(2020, 7, 1)],
    )
    first = stratified_sample(
        basics, buckets, stage="C", seed=42,
        stage_start=date(2017, 1, 1), stage_end=date(2026, 8, 18),
        trading_days=[date(2017, 1, 3), date(2020, 7, 1)],
        must_keep={"600000.SH"},
    )
    second = stratified_sample(
        basics, buckets, stage="C", seed=42,
        stage_start=date(2017, 1, 1), stage_end=date(2026, 8, 18),
        trading_days=[date(2017, 1, 3), date(2020, 7, 1)],
        must_keep={"600000.SH"},
    )
    assert [item.symbol for item in first.members] == [item.symbol for item in second.members]
    assert "600000.SH" in {item.symbol for item in first.members}


def test_stage_b_must_keep_is_retained():
    basics = pl.DataFrame([_row(f"60000{i}.SH", list_date="19990104") for i in range(8)])
    keep = {"600000.SH", "600001.SH"}
    buckets = classify_basics(
        basics, stage_start=date(2017, 1, 1), stage_end=date(2026, 8, 18),
        trading_days=[date(2017, 1, 3)],
    )
    composition = stratified_sample(
        basics, buckets, stage="A", seed=42,
        stage_start=date(2017, 1, 1), stage_end=date(2026, 8, 18),
        trading_days=[date(2017, 1, 3)],
        must_keep=keep,
    )
    symbols = {item.symbol for item in composition.members}
    assert keep <= symbols


def test_stage_c_bucket_quota_semantics():
    assert sum(STAGE_QUOTAS["C"].values()) == 500
    assert set(STAGE_C_EXTRA) == {
        "M_long_suspend", "N_st_transitions", "O_corp_action", "P_delist_arrange",
        "Q_ipo_special", "R_regime_boundary", "S_data_gaps", "T_stage_b_anomaly",
    }


def test_2017_boundary_unchanged():
    assert date(2017, 1, 1) == RESEARCH_START_DATE
    assert date(2017, 1, 1) == FROZEN_STAGE_B_START
    assert date(2026, 8, 18) == FROZEN_STAGE_B_END


def test_frozen_anomaly_remains_unknown_and_fail_closed():
    assert date(2020, 8, 24) in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
    assert len(FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS) == 20
    lifetime = InstrumentLifetime(
        symbol="600000.SH", asset_type="stock", list_date=date(2010, 1, 1),
        risk_warnings_known=False,
        list_date_known=True, delist_date_known=True,
        list_date_source="authoritative", delist_date_source="authoritative",
    )
    engine = TradabilityEngine(HistoricalUniverse.from_lifetimes([lifetime]))
    bar = MarketBar(
        open=10, high=10, low=10, close=10, volume=1000,
        previous_close=10, raw_open=10, raw_high=10, raw_low=10, raw_close=10,
    )
    decision = engine.can_buy(
        "600000.SH", date(2020, 8, 24),
        TradabilityContext(bar=bar, asset_type="stock", limit_up=11.0, limit_down=9.0),
    )
    assert decision.allowed is False
    assert decision.reason == "unknown_st_status"
    assert limit_depends_on_risk_warning("600000.SH", date(2020, 8, 24))


def test_no_st_forward_backfill_in_stage_c_module():
    source = Path(__file__).resolve().parents[2] / "app" / "research" / "tushare" / "stage_c.py"
    text = source.read_text(encoding="utf-8")
    assert "forward_fill" not in text
    assert "ffill" not in text
    assert "bfill" not in text


def test_provider_failure_unknown_and_canonical_cannot_bypass():
    lifetime = InstrumentLifetime(
        symbol="600000.SH", asset_type="stock", list_date=date(2010, 1, 1),
        risk_warnings=(RiskWarningInterval("unknown", date(2010, 1, 1), None),),
        risk_warnings_known=False,
        list_date_known=True, delist_date_known=True,
        list_date_source="authoritative", delist_date_source="authoritative",
    )
    engine = TradabilityEngine(HistoricalUniverse.from_lifetimes([lifetime]))
    bar = MarketBar(
        open=10.1, high=10.1, low=10.1, close=10.1, volume=1000,
        previous_close=10, raw_close=10.1, raw_open=10.1, raw_high=10.1, raw_low=10.1,
    )
    decision = engine.can_buy(
        "600000.SH", date(2019, 1, 3),
        TradabilityContext(bar=bar, asset_type="stock", limit_up=11.0, limit_down=9.0),
    )
    assert decision.reason == "unknown_st_status"
    assert decision.allowed is False


def test_lifecycle_expected_days_exclude_before_list_and_after_delist():
    from app.research.tushare.normalize import expected_days
    days = expected_days(
        [date(2017, 1, 3), date(2017, 1, 4), date(2018, 1, 3)],
        list_date=date(2017, 1, 4),
        delist_date=date(2018, 1, 3),
        study_start=date(2017, 1, 1),
        study_end=date(2018, 12, 31),
    )
    assert date(2017, 1, 3) not in days
    assert date(2018, 1, 3) not in days
    assert date(2017, 1, 4) in days


def test_sentinel_handling_preserved():
    from app.research.tushare.limits import canonical_limit_prices
    up, _down, source = canonical_limit_prices(
        actual_up=999999.999, actual_down=0.01, symbol="000004.SZ",
        trade_date=date(2026, 6, 23), st_status="normal", pre_close=2.76,
    )
    assert source == "stk_limit"
    assert up == 999999.999


def test_extra_pressure_buckets_tag_regime_and_ipo():
    basics = pl.DataFrame([
        _row("300001.SZ", list_date="20100104", market="创业板"),
        _row("688001.SH", list_date="20200722", market="科创板"),
    ])
    extra = extra_pressure_buckets(
        basics=basics,
        eligible={"300001.SZ", "688001.SH"},
        st_frame=pl.DataFrame(),
        suspend_frame=pl.DataFrame(),
        start=date(2017, 1, 1),
        end=date(2026, 8, 18),
        anomaly_symbols=set(),
        multi_adj=set(),
    )
    assert "300001.SZ" in extra["R_regime_boundary"]
    assert "688001.SH" in extra["Q_ipo_special"]


def test_gate_strategy_pit_names_unchanged():
    assert UNKNOWN_ST_STATUS in BLOCKING_REASONS
    gate_src = Path(gate_mod.__file__).read_text(encoding="utf-8")
    assert "stage_c" not in gate_src
    from app.backtest import strategy as backtest_strategy
    from app.strategy import engine as strategy_engine
    for module in (backtest_strategy, strategy_engine):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "stage_c" not in source
    assert PIT_AUDIT_NAME == "pit_validation_2017_boundary"
    assert SAMPLE_C_AUDIT_NAME != PIT_AUDIT_NAME
    assert STAGE_C_AUDIT_NAME != "stage_B_2017_boundary"
    pit = AUDIT_ROOT / f"{PIT_AUDIT_NAME}.json"
    if pit.exists():
        payload = json.loads(pit.read_text(encoding="utf-8"))
        assert payload.get("verdict") == "PASS"
        assert payload.get("tested") == 261
    sample_b = AUDIT_ROOT / "sample_B_2017_boundary.json"
    if sample_b.exists():
        members = json.loads(sample_b.read_text(encoding="utf-8")).get("members") or []
        assert len(members) == 100
    sample_c = AUDIT_ROOT / f"{SAMPLE_C_AUDIT_NAME}.json"
    if sample_c.exists():
        payload = json.loads(sample_c.read_text(encoding="utf-8"))
        retained = set(payload.get("stage_b_retained") or [])
        symbols = {item["symbol"] for item in payload.get("members") or []}
        assert len(retained) == 100
        assert retained <= symbols


def test_large_sample_pit_names_are_independent():
    from app.research.tushare.pit_validation import PIT_SUMMARY_NAME, select_interior_cutoffs
    from app.research.tushare.stage_c import PIT_C_AUDIT_NAME

    assert PIT_C_AUDIT_NAME != PIT_AUDIT_NAME
    assert PIT_C_AUDIT_NAME != PIT_SUMMARY_NAME
    days = []
    day = date(2017, 1, 3)
    while day <= date(2026, 8, 18):
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    events = pl.DataFrame({
        "symbol": ["600000.SH", "000001.SZ", "300001.SZ"] * 3,
        "trade_date": [
            date(2018, 6, 1), date(2018, 6, 1), date(2018, 6, 1),
            date(2021, 3, 2), date(2021, 3, 2), date(2021, 3, 2),
            date(2024, 5, 6), date(2024, 5, 6), date(2024, 5, 6),
        ],
        "ex_factor": [1.1] * 9,
    })
    choices = select_interior_cutoffs(
        events, days,
        window_start=date(2017, 1, 1),
        window_end=date(2026, 8, 18),
        symbols=["600000.SH", "000001.SZ", "300001.SZ"],
        min_history=10,
        min_future=10,
    )
    assert choices
    assert all(item.poison_symbols for item in choices)


def test_canonical_execution_parity_on_matrix_path():
    from app.research.tushare.stage_c import _run_matrix_execution

    symbol = "600000.SH"
    day1, day2 = date(2019, 1, 2), date(2019, 1, 3)
    lifetime = InstrumentLifetime(
        symbol=symbol, asset_type="stock", list_date=date(2010, 1, 1),
        risk_warnings_known=True,
        list_date_known=True, delist_date_known=True,
        list_date_source="authoritative", delist_date_source="authoritative",
    )
    universe = HistoricalUniverse.from_lifetimes([lifetime])
    panel_rows = []
    for day, close in ((day1, 10.0), (day2, 10.2)):
        panel_rows.append({
            "symbol": symbol, "date": day,
            "open": close, "high": close, "low": close, "close": close, "volume": 1000.0,
            "raw_open": close, "raw_high": close, "raw_low": close, "raw_close": close,
            "score": 0.0, "signal_entry": False, "signal_exit": False,
            "signal_limit_up": False, "signal_limit_down": False,
        })

    def limit_lookup(_symbol: str, _day: date) -> tuple[float | None, float | None, str]:
        return 11.0, 9.0, "stk_limit"

    def eligible_lookup(_symbol: str, _day: date) -> bool:
        return True

    result = _run_matrix_execution(
        panel_rows,
        universe=universe,
        limit_lookup=limit_lookup,
        eligible_lookup=eligible_lookup,
        limits_by_key={
            (symbol, day1): {"up_limit": 11.0, "down_limit": 9.0, "pre_close": 10.0},
            (symbol, day2): {"up_limit": 11.0, "down_limit": 9.0, "pre_close": 10.0},
        },
        st_status_map={(symbol, day1): "normal", (symbol, day2): "normal"},
        window_days=[day1, day2],
        present={(symbol, day1), (symbol, day2)},
        start=day1,
        end=day2,
    )
    assert result["used_matrix_tradability"] is True
    assert result["price_differences"] == 0
    assert result["tradability_differences"] == 0
    assert result["compared_symbol_days"] == 2


def test_unknown_st_cannot_bypass_eligibility_with_stk_limit():
    from app.research.tushare.stage_c import _run_matrix_execution

    symbol = "600000.SH"
    day = date(2020, 8, 24)
    lifetime = InstrumentLifetime(
        symbol=symbol, asset_type="stock", list_date=date(2010, 1, 1),
        risk_warnings=(RiskWarningInterval("unknown", date(2010, 1, 1), None),),
        risk_warnings_known=False,
        list_date_known=True, delist_date_known=True,
        list_date_source="authoritative", delist_date_source="authoritative",
    )
    universe = HistoricalUniverse.from_lifetimes([lifetime])
    close = 10.0
    panel_rows = [{
        "symbol": symbol, "date": day,
        "open": close, "high": close, "low": close, "close": close, "volume": 1000.0,
        "raw_open": close, "raw_high": close, "raw_low": close, "raw_close": close,
        "score": 0.0, "signal_entry": False, "signal_exit": False,
        "signal_limit_up": False, "signal_limit_down": False,
    }]
    result = _run_matrix_execution(
        panel_rows,
        universe=universe,
        limit_lookup=lambda _s, _d: (11.0, 9.0, "stk_limit"),
        eligible_lookup=lambda _s, _d: True,
        limits_by_key={(symbol, day): {"up_limit": 11.0, "down_limit": 9.0, "pre_close": 10.0}},
        st_status_map={(symbol, day): "unknown"},
        window_days=[day],
        present={(symbol, day)},
        start=day,
        end=day,
    )
    assert result["rows"][0]["engine_buy_allowed"] is False
    assert result["rows"][0]["class"] == "UNKNOWN_ST_FAIL_CLOSED"


def test_sentinel_classified_not_auto_error():
    from app.research.tushare.stage_c import _classify_sentinel

    assert _classify_sentinel(
        trade_date=date(2026, 6, 23), up=999999.999, down=0.01,
        list_date=date(1991, 1, 14), delist_date=date(2026, 6, 16),
    ) == "KNOWN_DELISTING_SPECIAL"
    assert _classify_sentinel(
        trade_date=date(2020, 7, 22), up=100000.0, down=0.01,
        list_date=date(2020, 7, 22), delist_date=None,
    ) == "IPO_SPECIAL"
    assert _classify_sentinel(
        trade_date=date(2019, 1, 3), up=100000.0, down=0.01,
        list_date=date(2010, 1, 1), delist_date=None,
    ) == "KNOWN_NO_LIMIT"

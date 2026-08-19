"""Execution vs research-canonical limit audit after Architecture A.

PRICE FACT ≠ ELIGIBILITY FACT. TradabilityEngine consumes canonical_limit_prices;
Gate / universe / ST still decide eligibility. Does not overwrite the Phase 2.1.13
before-audit artifact.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl

from app.market_time import cn_today
from app.price_limits import limit_depends_on_risk_warning, numpy_limit_price, price_limit_pct
from app.research.tradability import (
    MarketBar,
    TradabilityContext,
    TradabilityEngine,
)
from app.research.tushare.cache import ResearchCache
from app.research.tushare.client import TushareClient
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.fetch import TushareFetcher
from app.research.tushare.limit_forensics import FORENSIC_AUDIT_NAME
from app.research.tushare.limits import canonical_limit_prices, parse_limit_price
from app.research.tushare.mapping import (
    RESEARCH_START_DATE,
    UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START,
    board_of,
    daily_to_raw_ohlcv,
    parse_tushare_date,
    risk_intervals_from_stock_st,
)
from app.research.tushare.normalize import (
    attach_st_intervals,
    expected_days,
    lifetime_from_stock_basic,
)
from app.research.tushare.pit_validation import (
    FROZEN_STAGE_B_END,
    FROZEN_STAGE_B_START,
    PIT_AUDIT_NAME,
    SAMPLE_B_AUDIT_NAME,
)
from app.research.universe import HistoricalUniverse, InstrumentLifetime

EXECUTION_AUDIT_NAME = "execution_canonical_2017_boundary"
AFTER_AUDIT_NAME = "execution_canonical_after_integration_2017_boundary"
SENTINEL_UP = 10000.0
_PRICE_EPS = 1e-6
_ONE_PRICE_MIN_SPREAD = 0.01
ComparisonClass = Literal[
    "MATCH",
    "PRICE_DIFFERENCE",
    "TRADABILITY_DIFFERENCE",
    "UNKNOWN_ST_FAIL_CLOSED",
    "SPECIAL_SENTINEL",
    "CANONICAL_MISSING",
    "ENGINE_MISSING",
]
FOCUS_SENTINEL_KEYS = (
    ("300280.SZ", date(2025, 9, 15)),
    ("300379.SZ", date(2025, 12, 30)),
    ("600532.SH", date(2023, 5, 30)),
    ("000004.SZ", date(2026, 6, 23)),
    ("000038.SZ", date(2023, 6, 19)),
)
FOCUS_BOUNDARY = ("600532.SH", date(2023, 6, 1))


def execution_path_trace() -> dict[str, Any]:
    """Lock the live fill path from source. Does not change it."""
    engine_src = (Path(__file__).resolve().parents[2] / "backtest" / "engine.py").read_text(
        encoding="utf-8",
    )
    tradability_src = (Path(__file__).resolve().parents[1] / "tradability.py").read_text(
        encoding="utf-8",
    )
    limits_src = Path(__file__).with_name("limits.py").read_text(encoding="utf-8")
    pipeline_src = (Path(__file__).resolve().parents[2] / "indicators" / "pipeline.py").read_text(
        encoding="utf-8",
    )
    matrix_src = (Path(__file__).resolve().parents[2] / "backtest" / "matrix.py").read_text(
        encoding="utf-8",
    )
    runner_src = Path(__file__).with_name("runner.py").read_text(encoding="utf-8")
    return {
        "canonical_backtest_entry": (
            "BacktestEngine.simulate_portfolio -> build_market_matrix -> "
            "_simulate_portfolio_matrix -> _can_buy/_can_sell -> _matrix_tradability"
        ),
        "fill_engine": "TradabilityEngine.can_buy / can_sell",
        "engine_limit_formula": (
            "canonical_limit_prices: valid same-day stk_limit > derived fallback; "
            "eligibility / UNKNOWN ST fail-closed first"
        ),
        "research_canonical_formula": (
            "canonical_limit_prices: valid same-day stk_limit > derived fallback"
        ),
        "simulate_portfolio_calls_matrix_tradability": "_matrix_tradability(" in engine_src,
        "matrix_tradability_constructs_tradability_engine": "TradabilityEngine(" in engine_src,
        "matrix_tradability_accepts_limit_lookup": "config.limit_lookup" in engine_src,
        "tradability_engine_uses_price_limit_pct": "limit_pct = price_limit_pct(" in tradability_src,
        "tradability_engine_imports_canonical_limit_prices": "canonical_limit_prices" in tradability_src,
        "tradability_engine_imports_stk_limit": "stk_limit" not in tradability_src,
        "canonical_prefers_stk_limit": 'return actual_up, actual_down, "stk_limit"' in limits_src,
        "fallback_requires_known_regime_and_pre_close": (
            "st_ok and pre_close is not None and regime.key != UNKNOWN_RULE" in limits_src
        ),
        "pipeline_uses_instrument_limit_when_as_of_matches": "authoritative_date" in pipeline_src,
        "matrix_limit_lock_uses_name_st_percentage": "numpy_limit_pct_row" in matrix_src,
        "stage_c_runner_does_not_simulate_fills": "simulate_portfolio" not in runner_src,
        "unknown_st_fail_closed_when_regime_depends": "unknown_st_status" in tradability_src,
        "paths": {
            "backtest_engine": "app/backtest/engine.py",
            "tradability_engine": "app/research/tradability.py",
            "canonical_limit_prices": "app/research/tushare/limits.py",
            "pipeline_signals": "app/indicators/pipeline.py",
            "matrix_limit_lock": "app/backtest/matrix.py",
        },
    }


def _price_equal(left: float | None, right: float | None) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return abs(round(left * 100.0) - round(right * 100.0)) <= 0


def _at_limit(price: float, limit_price: float, *, up: bool) -> bool:
    if not np.isfinite(limit_price):
        return False
    if up:
        return price + _PRICE_EPS >= limit_price
    return price - _PRICE_EPS <= limit_price


def _one_price_limit(bar: MarketBar, limit_price: float, *, up: bool) -> bool:
    open_ = bar.trade_open()
    high = bar.trade_high()
    low = bar.trade_low()
    close = bar.trade_close()
    if not all(value is not None and value > 0 for value in (open_, high, low, close)):
        return False
    ohlc = (float(open_), float(high), float(low), float(close))
    spread = max(ohlc) - min(ohlc)
    tolerance = max(abs(ohlc[3]) * 1e-4, _ONE_PRICE_MIN_SPREAD)
    if spread > tolerance:
        return False
    return _at_limit(ohlc[3], limit_price, up=up)


def canonical_side_allowed(
    *,
    bar: MarketBar,
    fill: float | None,
    limit_price: float | None,
    side: str,
    unbounded: bool,
) -> tuple[bool, str]:
    """Apply engine fill/reject rules to canonical prices. Does not call or change the engine."""
    prefix = "buy" if side == "buy" else "sell"
    if unbounded:
        return True, "tradable_unbounded_canonical"
    if limit_price is None:
        return False, "canonical_missing"
    price = fill if fill is not None else bar.trade_close()
    if price is None or not np.isfinite(price) or price <= 0:
        return False, f"{prefix}_invalid_price"
    up = side == "buy"
    at_limit = _at_limit(float(price), float(limit_price), up=up)
    one_word = _one_price_limit(bar, float(limit_price), up=up)
    if one_word or at_limit:
        return False, f"{prefix}_limit_up" if up else f"{prefix}_limit_down"
    return True, "tradable"


def classify_comparison(
    *,
    engine_allowed_buy: bool,
    engine_allowed_sell: bool,
    engine_reason: str,
    engine_up: float | None,
    engine_down: float | None,
    canonical_up: float | None,
    canonical_down: float | None,
    canonical_source: str,
    canonical_buy_allowed: bool,
    canonical_sell_allowed: bool,
) -> tuple[str, bool]:
    """Primary class plus whether a switch to canonical could change fill/reject."""
    sentinel = canonical_up is not None and canonical_up >= SENTINEL_UP
    tradability_diff = (
        engine_allowed_buy != canonical_buy_allowed
        or engine_allowed_sell != canonical_sell_allowed
    )
    if sentinel:
        return "SPECIAL_SENTINEL", tradability_diff
    if engine_reason == "unknown_st_status":
        return "UNKNOWN_ST_FAIL_CLOSED", tradability_diff
    if canonical_source == "unknown" or canonical_up is None or canonical_down is None:
        return "CANONICAL_MISSING", tradability_diff
    if engine_up is None or engine_down is None:
        return "ENGINE_MISSING", tradability_diff
    if tradability_diff:
        return "TRADABILITY_DIFFERENCE", True
    if not _price_equal(engine_up, canonical_up) or not _price_equal(engine_down, canonical_down):
        return "PRICE_DIFFERENCE", False
    return "MATCH", False


def engine_limit_prices(
    symbol: str,
    trade_date: date,
    *,
    is_risk_warning: bool,
    previous_close: float | None,
) -> tuple[float | None, float | None, float | None]:
    if previous_close is None or previous_close <= 0:
        return None, None, None
    pct = price_limit_pct(symbol, trade_date, is_risk_warning=is_risk_warning)
    prev = np.array([float(previous_close)], dtype=np.float64)
    band = np.array([pct], dtype=np.float64)
    up = float(numpy_limit_price(prev, band, up=True)[0])
    down = float(numpy_limit_price(prev, band, up=False)[0])
    return up, down, pct


def run_execution_canonical(
    *,
    client: TushareClient,
    cache: ResearchCache,
) -> dict[str, Any]:
    pit_path = cache.root / "audit" / f"{PIT_AUDIT_NAME}.json"
    pit_before = pit_path.read_bytes() if pit_path.exists() else None
    pit_hash_before = hashlib.sha256(pit_before).hexdigest() if pit_before is not None else None
    sample_path = cache.root / "audit" / f"{SAMPLE_B_AUDIT_NAME}.json"
    forensic_path = cache.root / "audit" / f"{FORENSIC_AUDIT_NAME}.json"
    members = json.loads(sample_path.read_text(encoding="utf-8")).get("members") or []
    if not members:
        raise RuntimeError("frozen Stage B sample is missing")
    forensic = json.loads(forensic_path.read_text(encoding="utf-8")) if forensic_path.exists() else {}
    fetcher = TushareFetcher(client, cache)
    basics = fetcher.stock_basic()
    basic_by_symbol = {str(row["ts_code"]): row for row in basics.iter_rows(named=True)}
    cal = fetcher.trade_cal(UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START, cn_today(), "SSE")
    if not cal:
        cal = fetcher.trade_cal(
            UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START, FROZEN_STAGE_B_END, "SSE",
        )
    start, end = FROZEN_STAGE_B_START, FROZEN_STAGE_B_END
    window_days = [day for day in cal if start <= day <= end]
    if not window_days:
        raise RuntimeError("trade_cal produced no sessions in the frozen Stage B window")
    fetch_start = UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START
    st_result = fetcher.stock_st_range(start, end)
    session_index = {day: i for i, day in enumerate(window_days)}

    lifetimes: list[InstrumentLifetime] = []
    bars: dict[tuple[str, date], dict[str, Any]] = {}
    limits_by_key: dict[tuple[str, date], dict[str, Any]] = {}
    boards: dict[str, str] = {}
    compared: list[dict[str, Any]] = []
    expected_keys: set[tuple[str, date]] = set()

    for member in members:
        symbol = str(member["symbol"])
        row = basic_by_symbol.get(symbol)
        if row is None:
            continue
        lifetime = lifetime_from_stock_basic(row)
        boards[symbol] = board_of(symbol, str(row.get("market") or ""))
        expected = expected_days(
            window_days,
            list_date=lifetime.list_date,
            delist_date=lifetime.delist_date,
            study_start=start,
            study_end=end,
        )
        expected_keys.update((symbol, day) for day in expected)
        daily = fetcher.daily(symbol, fetch_start, end)
        limits = fetcher.stk_limit(symbol, fetch_start, end)
        if st_result.calendar_ok:
            if st_result.frame.is_empty() or "ts_code" not in st_result.frame.columns:
                member_st = st_result.frame
            else:
                member_st = st_result.frame.filter(pl.col("ts_code") == symbol)
            intervals, st_known = risk_intervals_from_stock_st(
                member_st,
                query_ok=True,
                coverage_complete=st_result.transport_complete,
                study_start=start,
                study_end=end,
                successful_days=st_result.content_ok_days(),
                open_days=set(st_result.open_days),
            )
        else:
            intervals, st_known = (), False
        lifetime = attach_st_intervals(lifetime, intervals, known=st_known)
        lifetimes.append(lifetime)
        if daily is None:
            daily = pl.DataFrame()
        if not daily.is_empty():
            for bar in daily_to_raw_ohlcv(daily).iter_rows(named=True):
                day = bar.get("date")
                if day is not None:
                    bars[(symbol, day)] = bar
        if limits is not None and not limits.is_empty():
            for item in limits.iter_rows(named=True):
                day = parse_tushare_date(item.get("trade_date"))
                if day is not None:
                    limits_by_key[(symbol, day)] = item

    universe = HistoricalUniverse.from_lifetimes(lifetimes)
    engine = TradabilityEngine(universe, t_plus_one=True, fill_policy="conservative")

    for (symbol, day), bar_row in bars.items():
        if day < start or day > end:
            continue
        if (symbol, day) not in expected_keys:
            continue
        pos = session_index.get(day)
        previous = None
        if pos is not None and pos > 0:
            prev_bar = bars.get((symbol, window_days[pos - 1]))
            if prev_bar is not None:
                previous = parse_limit_price(prev_bar.get("raw_close"))
        row_limit = limits_by_key.get((symbol, day), {})
        actual_up = parse_limit_price(row_limit.get("up_limit"))
        actual_down = parse_limit_price(row_limit.get("down_limit"))
        pre_close = parse_limit_price(row_limit.get("pre_close"))
        # Fallback pre_close is a price fact. Same-day stk_limit.pre_close is valid
        # when the prior raw_close bar is missing (IPO / halt gap).
        if previous is None:
            previous = pre_close
        volume = bar_row.get("volume")
        try:
            volume_n = float(volume) if volume is not None else None
        except (TypeError, ValueError):
            volume_n = None
        market = MarketBar(
            open=parse_limit_price(bar_row.get("open")),
            high=parse_limit_price(bar_row.get("high")),
            low=parse_limit_price(bar_row.get("low")),
            close=parse_limit_price(bar_row.get("close")),
            volume=volume_n,
            previous_close=previous,
            raw_open=parse_limit_price(bar_row.get("raw_open")),
            raw_high=parse_limit_price(bar_row.get("raw_high")),
            raw_low=parse_limit_price(bar_row.get("raw_low")),
            raw_close=parse_limit_price(bar_row.get("raw_close")),
        )
        fill = market.trade_close()
        instrument = universe.get(symbol, day)
        is_rw = bool(
            instrument is not None
            and instrument.risk_warning_known
            and instrument.risk_warning_kind in {"ST", "*ST", "risk_warning"}
        )
        st_status = (
            "unknown" if instrument is None or not instrument.risk_warning_known
            else str(instrument.risk_warning_kind)
        )
        ctx = TradabilityContext(
            bar=market,
            asset_type="stock",
            fill_price=fill,
            limit_up=actual_up,
            limit_down=actual_down,
            limit_source=(
                "stk_limit" if actual_up is not None and actual_down is not None else "unknown"
            ),
        )
        buy = engine.can_buy(symbol, day, ctx)
        sell = engine.can_sell(symbol, day, ctx)
        old_up, old_down, old_pct = engine_limit_prices(
            symbol, day, is_risk_warning=is_rw, previous_close=previous,
        )
        canon_up, canon_down, canon_source = canonical_limit_prices(
            actual_up=actual_up,
            actual_down=actual_down,
            symbol=symbol,
            trade_date=day,
            st_status=st_status,
            pre_close=pre_close,
        )
        if buy.reason in {"unknown_st_status", "ineligible"}:
            engine_up, engine_down, engine_pct = None, None, None
        elif buy.limit_up is not None and buy.limit_down is not None:
            engine_up, engine_down, engine_pct = buy.limit_up, buy.limit_down, buy.limit_pct
        else:
            engine_up, engine_down, engine_pct = canon_up, canon_down, buy.limit_pct
        unbounded = canon_up is not None and canon_up >= SENTINEL_UP
        canon_buy_ok, canon_buy_reason = canonical_side_allowed(
            bar=market, fill=fill, limit_price=canon_up, side="buy", unbounded=unbounded,
        )
        canon_sell_ok, canon_sell_reason = canonical_side_allowed(
            bar=market, fill=fill, limit_price=canon_down, side="sell", unbounded=unbounded,
        )
        kind, relevant = classify_comparison(
            engine_allowed_buy=buy.allowed,
            engine_allowed_sell=sell.allowed,
            engine_reason=buy.reason,
            engine_up=engine_up,
            engine_down=engine_down,
            canonical_up=canon_up,
            canonical_down=canon_down,
            canonical_source=canon_source,
            canonical_buy_allowed=canon_buy_ok,
            canonical_sell_allowed=canon_sell_ok,
        )
        compared.append({
            "ts_code": symbol,
            "trade_date": day.isoformat(),
            "board": boards.get(symbol, ""),
            "st_status": st_status,
            "on_frozen_empty_anomaly_day": day in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS,
            "engine_buy_allowed": buy.allowed,
            "engine_sell_allowed": sell.allowed,
            "engine_buy_reason": buy.reason,
            "engine_sell_reason": sell.reason,
            "engine_pct": engine_pct,
            "engine_up": engine_up,
            "engine_down": engine_down,
            "engine_limit_source": buy.limit_source,
            "old_engine_up": old_up,
            "old_engine_down": old_down,
            "old_engine_pct": old_pct,
            "canonical_source": canon_source,
            "canonical_up": canon_up,
            "canonical_down": canon_down,
            "canonical_buy_allowed": canon_buy_ok,
            "canonical_sell_allowed": canon_sell_ok,
            "canonical_buy_reason": canon_buy_reason,
            "canonical_sell_reason": canon_sell_reason,
            "fill": fill,
            "previous_close": previous,
            "stk_limit_pre_close": pre_close,
            "class": kind,
            "execution_relevant": relevant,
            "regime_st_depends": limit_depends_on_risk_warning(symbol, day),
            "stk_limit_incomplete_pair": (
                (actual_up is not None and actual_down is None)
                or (actual_up is None and actual_down is not None)
            ),
        })

    counts = Counter(row["class"] for row in compared)
    source_counts = Counter(str(row.get("engine_limit_source") or "unknown") for row in compared)
    relevant_n = sum(1 for row in compared if row["execution_relevant"])
    by_year = Counter(row["trade_date"][:4] for row in compared if row["class"] != "MATCH")
    by_board = Counter(row["board"] for row in compared if row["class"] != "MATCH")
    affected = sorted({
        row["ts_code"] for row in compared
        if row["class"] != "MATCH" or row["execution_relevant"]
    })
    frozen_rows = [
        row for row in compared
        if row["on_frozen_empty_anomaly_day"] and row["st_status"] == "unknown"
    ]
    sentinel_rows = [
        row for row in compared
        if (row["ts_code"], date.fromisoformat(row["trade_date"])) in set(FOCUS_SENTINEL_KEYS)
    ]
    boundary_rows = [
        row for row in compared
        if row["ts_code"] == FOCUS_BOUNDARY[0] and row["trade_date"] == FOCUS_BOUNDARY[1].isoformat()
    ]
    diffs = [row for row in compared if row["class"] != "MATCH"]
    tradability_rows = [row for row in compared if row["class"] == "TRADABILITY_DIFFERENCE"]
    sentinel_all = [row for row in compared if row["class"] == "SPECIAL_SENTINEL"]
    forensic_conflict_keys = {
        (item["ts_code"], item["trade_date"])
        for item in (forensic.get("st_status_conflict_index") or [])
    }
    forensic_conflict_exec = [
        row for row in compared
        if (row["ts_code"], row["trade_date"]) in forensic_conflict_keys
    ]
    forensic_154 = [
        row for row in forensic_conflict_exec
        if row["on_frozen_empty_anomaly_day"]
    ]
    before_path = cache.root / "audit" / f"{EXECUTION_AUDIT_NAME}.json"
    before = json.loads(before_path.read_text(encoding="utf-8")) if before_path.exists() else {}
    new_by_key = {(row["ts_code"], row["trade_date"]): row for row in compared}
    original_59 = _replay_original_divergences(
        before.get("tradability_difference_rows") or [],
        new_by_key,
    )
    payload = {
        "kind": "execution_canonical_after_integration",
        "architecture": "A",
        "price_fact_not_eligibility_fact": True,
        "stage_b_window": {"start": start.isoformat(), "end": end.isoformat(), "unchanged": True},
        "formal_research_start": RESEARCH_START_DATE.isoformat(),
        "execution_path": execution_path_trace(),
        "current_execution_limit_source": (
            "TradabilityEngine: canonical_limit_prices "
            "(valid same-day stk_limit > derived fallback). "
            "Eligibility / UNKNOWN ST fail-closed before prices."
        ),
        "canonical_research_limit_source": (
            "canonical_limit_prices: valid same-day stk_limit > derived fallback "
            "(regime known, ST known if st_depends, pre_close valid)"
        ),
        "execution_hierarchy": [
            "eligibility / fail-closed (Gate / universe / UNKNOWN ST)",
            "canonical_limit_prices: valid same-day stk_limit",
            "strict historical fallback if regime known, ST known when st_depends, valid pre_close",
            "limit lock check",
            "fill / reject",
        ],
        "eligibility_hierarchy": [
            "universe listing / delist",
            "Gate / context.eligible",
            "UNKNOWN ST when regime depends on ST",
            "bar halt / volume / integrity",
        ],
        "valid_stk_limit_requires_previous_raw_close": False,
        "fallback_requires_previous_close": True,
        "sources_consistent": int(counts.get("PRICE_DIFFERENCE", 0)) == 0,
        "compared_symbol_days": len(compared),
        "class_counts": {name: int(counts.get(name, 0)) for name in (
            "MATCH", "PRICE_DIFFERENCE", "TRADABILITY_DIFFERENCE",
            "UNKNOWN_ST_FAIL_CLOSED", "SPECIAL_SENTINEL",
            "CANONICAL_MISSING", "ENGINE_MISSING",
        )},
        "before_class_counts": before.get("class_counts"),
        "exact_price_matches": int(counts.get("MATCH", 0)),
        "price_differences": int(counts.get("PRICE_DIFFERENCE", 0)),
        "before_price_differences": before.get("price_differences"),
        "tradability_differences": int(counts.get("TRADABILITY_DIFFERENCE", 0)),
        "before_tradability_differences": before.get("tradability_differences"),
        "fail_closed_days": int(counts.get("UNKNOWN_ST_FAIL_CLOSED", 0)),
        "sentinel_days": int(counts.get("SPECIAL_SENTINEL", 0)),
        "canonical_missing_days": int(counts.get("CANONICAL_MISSING", 0)),
        "engine_missing_days": int(counts.get("ENGINE_MISSING", 0)),
        "fallback_used_days": int(source_counts.get("rule_fallback", 0)),
        "source_counts": dict(source_counts),
        "incomplete_stk_limit_pairs": sum(
            1 for row in compared if row.get("stk_limit_incomplete_pair")
        ),
        "execution_relevant_differences": relevant_n,
        "validation_only_price_differences": int(counts.get("PRICE_DIFFERENCE", 0)),
        "affected_unique_symbols": affected,
        "affected_unique_symbol_count": len(affected),
        "non_match_by_year": {year: by_year[year] for year in sorted(by_year)},
        "non_match_by_board": dict(sorted(by_board.items())),
        "frozen_empty_anomaly_execution": {
            **{k: v for k, v in _summarize_focus(frozen_rows).items() if k != "rows"},
            "forensic_154": _summarize_focus(forensic_154),
        },
        "boundary_600532_execution": boundary_rows,
        "sentinel_execution": sentinel_rows,
        "sentinel_all_in_sample": sentinel_all,
        "tradability_difference_rows": tradability_rows,
        "tradability_difference_attribution": [
            {
                "ts_code": row["ts_code"],
                "trade_date": row["trade_date"],
                "engine_buy_reason": row["engine_buy_reason"],
                "canonical_buy_reason": row["canonical_buy_reason"],
                "engine_limit_source": row.get("engine_limit_source"),
                "stk_limit_incomplete_pair": row.get("stk_limit_incomplete_pair"),
                "previous_close": row.get("previous_close"),
            }
            for row in tradability_rows
        ],
        "original_59_replay": original_59,
        "forensic_conflict_execution": forensic_conflict_exec,
        "difference_examples": diffs[:200],
        "already_polluted_historical_fills": False,
        "stage_c_entered": False,
        "strategy_action_overlap": "NOT_TESTED",
        "recommended_architecture": None,
        "before_audit_name": EXECUTION_AUDIT_NAME,
        "after_audit_name": AFTER_AUDIT_NAME,
        "before_audit_preserved": before_path.exists(),
        "pit_artifact_untouched": True,
        "pit_sha256": pit_hash_before,
        "forensic_audit_name": FORENSIC_AUDIT_NAME,
        "forensic_totals": {
            "st_status_conflict": forensic.get("st_status_conflict_total"),
            "unknown_rule": forensic.get("unknown_rule_total"),
        },
        "dual_limit_truth_remaining": (
            "Fill path uses canonical_limit_prices. "
            "MarketMatrix.limit_up_locked still uses name-based percentage flags "
            "for production parquet / panel paths without Tushare lookup."
        ),
    }
    payload["recommended_architecture"] = _recommend(payload)
    before_bytes = before_path.read_bytes() if before_path.exists() else None
    written = cache.write_audit(AFTER_AUDIT_NAME, payload)
    payload["audit_path"] = str(written)
    if before_bytes is not None and before_path.read_bytes() != before_bytes:
        raise RuntimeError("after-integration audit overwrote the Phase 2.1.13 before artifact")
    if pit_before is not None and pit_path.read_bytes() != pit_before:
        raise RuntimeError("execution canonical audit overwrote the PIT PASS artifact")
    return payload


def _replay_original_divergences(
    old_rows: list[dict[str, Any]],
    new_by_key: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    replay: list[dict[str, Any]] = []
    unmatched = 0
    still_divergent = 0
    for old in old_rows:
        key = (str(old["ts_code"]), str(old["trade_date"]))
        new = new_by_key.get(key)
        if new is None:
            unmatched += 1
            replay.append({
                "ts_code": key[0],
                "trade_date": key[1],
                "old_engine_buy_allowed": old.get("engine_buy_allowed"),
                "old_engine_buy_reason": old.get("engine_buy_reason"),
                "old_engine_up": old.get("engine_up"),
                "old_engine_down": old.get("engine_down"),
                "canonical_up": old.get("canonical_up"),
                "canonical_down": old.get("canonical_down"),
                "canonical_buy_allowed": old.get("canonical_buy_allowed"),
                "new_missing": True,
                "matches_canonical": False,
                "attribution": "new_audit_missing_symbol_day",
            })
            continue
        matches = (
            bool(new["engine_buy_allowed"]) == bool(old.get("canonical_buy_allowed"))
            and bool(new["engine_sell_allowed"]) == bool(old.get("canonical_sell_allowed"))
            and _price_equal(new.get("engine_up"), old.get("canonical_up"))
            and _price_equal(new.get("engine_down"), old.get("canonical_down"))
        )
        if not matches:
            still_divergent += 1
        attribution = None
        if not matches:
            if new["engine_buy_reason"] in {"unknown_st_status", "ineligible"}:
                attribution = "eligibility_fail_closed"
            elif new["class"] == "SPECIAL_SENTINEL":
                attribution = "sentinel_tradability"
            elif new["class"] == "TRADABILITY_DIFFERENCE":
                attribution = "tradability_still_differs"
            elif new["class"] == "PRICE_DIFFERENCE":
                attribution = "price_still_differs"
            else:
                attribution = f"class={new['class']}; reason={new['engine_buy_reason']}"
        replay.append({
            "ts_code": key[0],
            "trade_date": key[1],
            "old_engine_buy_allowed": old.get("engine_buy_allowed"),
            "old_engine_sell_allowed": old.get("engine_sell_allowed"),
            "old_engine_buy_reason": old.get("engine_buy_reason"),
            "old_engine_up": old.get("engine_up"),
            "old_engine_down": old.get("engine_down"),
            "canonical_up": old.get("canonical_up"),
            "canonical_down": old.get("canonical_down"),
            "canonical_buy_allowed": old.get("canonical_buy_allowed"),
            "canonical_sell_allowed": old.get("canonical_sell_allowed"),
            "canonical_buy_reason": old.get("canonical_buy_reason"),
            "new_engine_buy_allowed": new["engine_buy_allowed"],
            "new_engine_sell_allowed": new["engine_sell_allowed"],
            "new_engine_buy_reason": new["engine_buy_reason"],
            "new_engine_up": new.get("engine_up"),
            "new_engine_down": new.get("engine_down"),
            "new_class": new["class"],
            "new_limit_source": new.get("engine_limit_source"),
            "matches_canonical": matches,
            "attribution": attribution,
        })
    return {
        "count": len(old_rows),
        "replayed": len(replay),
        "unmatched": unmatched,
        "matches_canonical": sum(1 for row in replay if row["matches_canonical"]),
        "still_divergent": still_divergent,
        "rows": replay,
    }


def _summarize_focus(rows: list[dict[str, Any]]) -> dict[str, Any]:
    reasons = Counter(str(row["engine_buy_reason"]) for row in rows)
    classes = Counter(str(row["class"]) for row in rows)
    allowed = sum(1 for row in rows if row["engine_buy_allowed"])
    relevant = sum(1 for row in rows if row["execution_relevant"])
    return {
        "count": len(rows),
        "engine_buy_allowed": allowed,
        "engine_reasons": dict(reasons),
        "classes": dict(classes),
        "execution_relevant": relevant,
        "rows": rows,
    }


def _recommend(payload: dict[str, Any]) -> dict[str, Any]:
    """Post-integration status. Does not enter Stage C."""
    fail_closed = int(payload["fail_closed_days"])
    sentinel = int(payload["sentinel_days"])
    tradability = int(payload["tradability_differences"])
    price_diff = int(payload["price_differences"])
    replay = payload.get("original_59_replay") or {}
    remaining = tradability + price_diff
    return {
        "choice": "A",
        "label": "TradabilityEngine consumes canonical up/down",
        "implemented": True,
        "do_not_implement_this_round": False,
        "stage_c_entered": False,
        "would_change_historical_fills_if_applied": False,
        "notes": {
            "unknown_st_fail_closed_must_remain": fail_closed,
            "sentinel_must_not_use_percentage": sentinel,
            "true_tradability_diffs": tradability,
            "price_differences": price_diff,
            "original_59_matches_canonical": replay.get("matches_canonical"),
            "original_59_still_divergent": replay.get("still_divergent"),
            "remaining_execution_vs_canonical": remaining,
        },
    }


def main() -> int:
    from app.research.tushare.client import TokenMissingError, TushareRequestError, require_token

    cache = ResearchCache.default()
    try:
        require_token()
        client = TushareClient()
    except TokenMissingError:
        def deny(_payload: dict) -> dict:
            raise TushareRequestError("cache-only: live API denied")

        client = TushareClient(transport=deny, min_interval=0, max_attempts=1)
    payload = run_execution_canonical(client=client, cache=cache)
    print(
        payload["compared_symbol_days"],
        payload["class_counts"],
        payload["recommended_architecture"]["choice"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

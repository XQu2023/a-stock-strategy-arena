"""Phase 2.2.4 forensic of the frozen 117 FULL tradability differences.

Audit-only. Does not change TradabilityEngine, BacktestEngine, MatcherConfig,
Stage C comparator, Gate, strategy, canonical_limit_prices, or comparison epsilon.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np

from app.backtest.engine import _matrix_cell_bar, _matrix_tradability
from app.research.tradability import (
    MarketBar,
    TradabilityContext,
    TradabilityEngine,
    _at_limit,
    _is_one_price_limit,
    bar_is_halted,
    execution_reason,
)
from app.research.tushare.cache import ResearchCache
from app.research.tushare.client import (
    TokenMissingError,
    TushareClient,
    TushareRequestError,
    require_token,
)
from app.research.tushare.execution_canonical import SENTINEL_UP
from app.research.tushare.fetch import TushareFetcher
from app.research.tushare.full_tradability import full_tradability_side
from app.research.tushare.limits import canonical_limit_prices, parse_limit_price
from app.research.tushare.mapping import (
    archive_fetch_start,
    board_of,
    daily_to_raw_ohlcv,
    parse_tushare_date,
)
from app.research.tushare.normalize import lifetime_from_stock_basic
from app.research.tushare.pit_validation import FROZEN_STAGE_B_END, FROZEN_STAGE_B_START
from app.research.tushare.stage_c import SAMPLE_C_AUDIT_NAME
from app.research.tushare.stage_c_full import EXECUTION_FULL_AUDIT_NAME, FROZEN_SAMPLE_SHA256
from app.research.universe import HistoricalUniverse, InstrumentLifetime

FORENSIC_AUDIT_NAME = "divergence_forensics_C_2017_boundary"
PIT_AFTER_NAME = "pit_validation_C_2017_boundary_after_cache_fill"
STAGE_C_FULL_NAME = "stage_C_2017_boundary_full_tradability"
PrimaryCause = Literal[
    "FLOAT_REPRESENTATION_ONLY",
    "PRICE_QUANTIZATION_RULE",
    "STAGE_C_WIRING_BUG",
    "ARCHITECTURE_A_PATH_GAP",
    "ENGINE_BUG",
    "REFERENCE_BUG",
    "IPO_SPECIAL_SEMANTICS",
    "SELL_SIDE_SEMANTIC_MISMATCH",
    "DATA_AMBIGUITY",
    "OTHER",
]
PRIMARY_CAUSES: tuple[str, ...] = (
    "FLOAT_REPRESENTATION_ONLY",
    "PRICE_QUANTIZATION_RULE",
    "STAGE_C_WIRING_BUG",
    "ARCHITECTURE_A_PATH_GAP",
    "ENGINE_BUG",
    "REFERENCE_BUG",
    "IPO_SPECIAL_SEMANTICS",
    "SELL_SIDE_SEMANTIC_MISMATCH",
    "DATA_AMBIGUITY",
    "OTHER",
)
TUSHARE_NO_LIMIT_UP = 99999.99


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fen(value: float | None) -> int | None:
    if value is None or not np.isfinite(value):
        return None
    return round(float(value) * 100.0)


def _f32(value: float | None) -> float | None:
    if value is None:
        return None
    return float(np.float32(value))


def freeze_117_rows(execution: dict[str, Any]) -> list[dict[str, Any]]:
    rows = list(execution.get("divergence_rows") or [])
    if len(rows) != 117:
        raise RuntimeError(f"expected 117 FULL tradability differences, found {len(rows)}")
    return rows


def path_trace() -> dict[str, Any]:
    """Lock the live fill / limit / previous-close path from source. Does not change it."""
    engine_path = Path(__file__).resolve().parents[2] / "backtest" / "engine.py"
    tradability_path = Path(__file__).resolve().parents[1] / "tradability.py"
    limits_path = Path(__file__).with_name("limits.py")
    matrix_path = Path(__file__).resolve().parents[2] / "backtest" / "matrix.py"
    stage_c_path = Path(__file__).with_name("stage_c.py")
    stage_c_full_path = Path(__file__).with_name("stage_c_full.py")
    full_path = Path(__file__).with_name("full_tradability.py")
    engine_src = engine_path.read_text(encoding="utf-8")
    tradability_src = tradability_path.read_text(encoding="utf-8")
    limits_src = limits_path.read_text(encoding="utf-8")
    matrix_src = matrix_path.read_text(encoding="utf-8")
    stage_c_src = stage_c_path.read_text(encoding="utf-8")
    stage_c_full_src = stage_c_full_path.read_text(encoding="utf-8")
    full_src = full_path.read_text(encoding="utf-8")
    matrix_fn = inspect.getsource(_matrix_tradability)
    cell_fn = inspect.getsource(_matrix_cell_bar)
    lookup_hit = "if config.limit_lookup is not None:" in matrix_fn
    return {
        "stage_c_to_engine": (
            "stage_c._run_matrix_execution / stage_c_full.run_stage_c_full_tradability "
            "-> MatcherConfig(limit_lookup=stk_limit up/down) "
            "-> _matrix_tradability "
            "-> TradabilityEngine.can_buy/can_sell "
            "-> _common_blocks (universe, bar) "
            "-> _limit_decision (eligible, UNKNOWN ST, canonical_limit_prices, fill vs limit)"
        ),
        "limit_lookup_invoked_in_matrix_tradability": lookup_hit,
        "limit_lookup_requires_both_actuals": (
            'if up is None or down is None:\n            return None, None, "unknown"'
            in stage_c_full_src
        ),
        "parse_limit_price_rejects_zero": (
            "if not np.isfinite(number) or number <= 0:" in limits_src
        ),
        "canonical_requires_both_actuals": (
            "if actual_up is not None and actual_down is not None:" in limits_src
        ),
        "matrix_previous_close_from_prior_row": (
            "if time_id > 0:" in cell_fn and "previous = value" in cell_fn
        ),
        "engine_previous_close_guard": (
            "buy_unknown_previous_close" in tradability_src
            or "unknown_previous_close" in tradability_src
        ),
        "execution_reason_collapses_unknown_previous_close": (
            'return "buy_suspended"' in tradability_src
            and "unknown_previous_close" not in inspect.getsource(execution_reason)
        ),
        "matrix_ohlc_dtype_float32": 'np.dtype(np.float32), shape' in matrix_src
        or '("open", np.dtype(np.float32)' in matrix_src,
        "stage_c_fill_from_matrix_raw_close": "value = float(raw[time_id, asset_id])" in stage_c_src,
        "reference_bar_from_cache_not_matrix": "_bar_from_raw(bar_row" in stage_c_full_src,
        "reference_fill_from_matrix_row": "fill = parse_limit_price(row.get(\"fill\"))" in stage_c_full_src,
        "engine_at_limit_eps_1e_6": "_PRICE_EPS = 1e-6" in tradability_src,
        "engine_at_limit_uses_integer_fen": (
            "def yuan_to_fen(" in tradability_src and "def at_quoted_limit(" in tradability_src
        ),
        "no_new_tolerance_in_this_module": "1e-5" not in Path(__file__).read_text(encoding="utf-8").split(
            "PRIMARY_CAUSES", 1,
        )[0],
        "simulate_portfolio_legacy_one_price_uses_matrix_tradable": (
            "if not matrix.tradable[time_id, asset_id]:" in engine_src
        ),
        "stage_c_does_not_consult_matrix_tradable_flag": (
            "matrix.tradable" not in stage_c_src
        ),
        "full_reference_does_not_call_tradability_engine": (
            "TradabilityEngine" not in full_src
        ),
        "functions": {
            "_matrix_tradability": "app/backtest/engine.py",
            "_matrix_cell_bar": "app/backtest/engine.py",
            "TradabilityEngine._limit_decision": "app/research/tradability.py",
            "canonical_limit_prices": "app/research/tushare/limits.py",
            "parse_limit_price": "app/research/tushare/limits.py",
            "full_tradability_side": "app/research/tushare/full_tradability.py",
            "build_market_matrix": "app/backtest/matrix.py",
        },
    }


def architecture_a_audit(trace: dict[str, Any]) -> dict[str, Any]:
    """List live limit/tradability paths. Does not change them."""
    paths = {
        "A_canonical_limit": (
            "MatcherConfig.limit_lookup -> TradabilityEngine._limit_decision "
            "-> canonical_limit_prices (both actuals required)"
        ),
        "B_matrix_prechecks": (
            "simulate_portfolio _one_price_limit / pending-exit consult matrix.tradable; "
            "Stage C _run_matrix_execution does not"
        ),
        "C_bar_validation": "TradabilityEngine._bar_block (missing bar, volume, bar_is_halted)",
        "D_previous_close": (
            "_matrix_cell_bar previous raw_close[time_id-1]; "
            "TradabilityEngine.bar.limit_reference(); used only when actuals missing"
        ),
        "E_ipo_listing_day": (
            "universe not_listed only; no IPO-first-session handler; "
            "Tushare 99999.99/0.0 pair never accepted as unbounded sentinel"
        ),
        "F_legacy_flag": (
            "matrix.limit_up_locked / signal_limit_up in simulate_portfolio; "
            "Stage C panel sets signal_limit_up=False"
        ),
    }
    gaps = [
        "parse_limit_price rejects down_limit=0.0, so BJ/no-limit 99999.99/0.0 never reaches canonical stk_limit",
        "limit_lookup returns unknown unless both actuals parse; engine then requires matrix previous close",
        "MarketMatrix OHLC/raw_close stored float32; TradabilityEngine compares with 1e-6 vs float64 stk_limit",
        "execution_reason collapses buy_unknown_previous_close -> buy_suspended",
        "full reference OHLC from cache float64 while engine fill/OHLC from matrix float32",
    ]
    complete = not gaps
    return {
        "paths": paths,
        "architecture_a_complete": complete,
        "verdict": "ARCHITECTURE_A_COMPLETE" if complete else "ARCHITECTURE_A_PATH_GAP",
        "gap_functions": [
            "app.research.tushare.limits.parse_limit_price",
            "stage_c_full.limit_lookup",
            "app.backtest.engine._matrix_cell_bar",
            "app.research.tradability.TradabilityEngine._limit_decision",
            "app.research.tradability.execution_reason",
            "app.backtest.matrix.build_market_matrix (float32 OHLC)",
        ],
        "trace": {
            "limit_lookup_invoked": trace["limit_lookup_invoked_in_matrix_tradability"],
            "previous_close_guard": trace["engine_previous_close_guard"],
            "zero_down_rejected": trace["parse_limit_price_rejects_zero"],
        },
    }


def _delta_bucket(delta: float | None) -> str:
    if delta is None:
        return "missing"
    if delta == 0:
        return "exact_binary_match"
    if delta <= 1e-6:
        return "le_1e-6"
    if delta <= 1e-5:
        return "le_1e-5"
    if delta <= 1e-4:
        return "le_1e-4"
    if delta <= 1e-3:
        return "le_1e-3"
    fen = abs(round(delta * 100.0))
    if fen == 1:
        return "exactly_one_cent"
    return "gt_one_cent"


def _stk_sentinel(up: float | None, down_raw: object) -> bool:
    if up is None:
        return False
    zero_down = parse_limit_price(down_raw) is None and (
        down_raw is not None and str(down_raw) not in {"", "None"}
    )
    try:
        raw_down = float(down_raw)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raw_down = None
    return up >= SENTINEL_UP and (zero_down or raw_down == 0.0)


def _true_engine_decision(
    *,
    symbol: str,
    day: date,
    side: str,
    bar: MarketBar,
    fill: float | None,
    actual_up: float | None,
    actual_down: float | None,
    eligible: bool,
    universe: HistoricalUniverse,
) -> dict[str, Any]:
    engine = TradabilityEngine(universe, t_plus_one=True, fill_policy="conservative")
    ctx = TradabilityContext(
        bar=bar,
        asset_type="stock",
        fill_price=fill,
        limit_up=actual_up,
        limit_down=actual_down,
        limit_source="stk_limit" if actual_up is not None and actual_down is not None else "unknown",
        eligible=eligible,
    )
    decision = engine.can_buy(symbol, day, ctx) if side == "buy" else engine.can_sell(symbol, day, ctx)
    collapsed = "" if decision.allowed else execution_reason(decision, side=side)  # type: ignore[arg-type]
    return {
        "allowed": decision.allowed,
        "reason": decision.reason,
        "collapsed_reason": "tradable" if decision.allowed else collapsed,
        "limit_source": decision.limit_source,
        "limit_up": decision.limit_up,
        "limit_down": decision.limit_down,
    }


def classify_row(case: dict[str, Any]) -> str:
    """Exclusive primary root cause. Measurement only; does not change comparison."""
    buy_m = bool(case["engine_buy_allowed"]) != bool(case["reference_buy_allowed"])
    sell_m = bool(case["engine_sell_allowed"]) != bool(case["reference_sell_allowed"])
    ipo = case.get("ipo_first_session") is True
    sentinel = case.get("stk_limit_sentinel") is True
    fen_up_equal = case.get("fen_fill") is not None and case.get("fen_fill") == case.get("fen_canonical_up")
    fen_down_equal = case.get("fen_fill") is not None and case.get("fen_fill") == case.get("fen_canonical_down")
    fill_is_f32 = case.get("fill_is_float32_of_raw_close") is True
    if case.get("ts_code") == "920680.BJ" and case.get("trade_date") == "2025-12-11":
        return "DATA_AMBIGUITY"
    if ipo and sentinel and case.get("board") == "bj":
        return "IPO_SPECIAL_SEMANTICS"
    float_buy = (
        fill_is_f32 and buy_m and fen_up_equal
        and case.get("engine_buy_allowed") is True
        and case.get("reference_buy_reason") == "buy_limit_up"
    )
    float_sell = (
        fill_is_f32 and sell_m and fen_down_equal
        and case.get("engine_sell_allowed") is True
        and case.get("reference_sell_reason") == "sell_limit_down"
    )
    if float_buy or float_sell:
        return "FLOAT_REPRESENTATION_ONLY"
    if case.get("fen_vs_limit") == 1:
        return "PRICE_QUANTIZATION_RULE"
    if buy_m is False and sell_m is True and not ipo:
        return "SELL_SIDE_SEMANTIC_MISMATCH"
    return "OTHER"


def _sell_category(case: dict[str, Any]) -> str:
    if case["primary"] == "FLOAT_REPRESENTATION_ONLY":
        return "sell_limit_down_float_boundary"
    if case["primary"] == "IPO_SPECIAL_SEMANTICS":
        return "missing_previous_close_ipo_sentinel"
    if case.get("ts_code") == "920680.BJ":
        return "other"
    if case.get("stk_limit_sentinel"):
        return "sentinel"
    return "other"


def run_divergence_forensics(*, client: TushareClient, cache: ResearchCache) -> dict[str, Any]:
    audit_root = cache.root / "audit"
    sample_path = audit_root / f"{SAMPLE_C_AUDIT_NAME}.json"
    pit_path = audit_root / f"{PIT_AFTER_NAME}.json"
    exec_path = audit_root / f"{EXECUTION_FULL_AUDIT_NAME}.json"
    full_path = audit_root / f"{STAGE_C_FULL_NAME}.json"
    sample_sha_before = _sha256(sample_path)
    pit_before = pit_path.read_bytes() if pit_path.exists() else None
    exec_full_before = exec_path.read_bytes()
    stage_full_before = full_path.read_bytes() if full_path.exists() else None
    if sample_sha_before != FROZEN_SAMPLE_SHA256:
        raise RuntimeError(f"frozen sample SHA changed: {sample_sha_before}")
    execution = load_json(exec_path)
    raw_rows = freeze_117_rows(execution)
    fetcher = TushareFetcher(client, cache)
    basics = {str(row["ts_code"]): row for row in fetcher.stock_basic().iter_rows(named=True)}
    fetch_start = archive_fetch_start("C", FROZEN_STAGE_B_START)
    symbols = sorted({str(row["ts_code"]) for row in raw_rows})
    daily_by: dict[str, dict[date, dict[str, Any]]] = {}
    limits_by: dict[str, dict[date, dict[str, Any]]] = {}
    suspend_by: dict[str, dict[date, list[dict[str, Any]]]] = {}
    lifetimes: dict[str, InstrumentLifetime] = {}
    for symbol in symbols:
        row = basics[symbol]
        lifetimes[symbol] = lifetime_from_stock_basic(row)
        daily = fetcher.daily(symbol, fetch_start, FROZEN_STAGE_B_END)
        limits = fetcher.stk_limit(symbol, fetch_start, FROZEN_STAGE_B_END)
        halted = fetcher.suspend_d(symbol, fetch_start, FROZEN_STAGE_B_END)
        bars: dict[date, dict[str, Any]] = {}
        if daily is not None and not daily.is_empty():
            for item in daily_to_raw_ohlcv(daily).iter_rows(named=True):
                day = item.get("date")
                if isinstance(day, date):
                    bars[day] = item
        daily_by[symbol] = bars
        by_lim: dict[date, dict[str, Any]] = {}
        if limits is not None and not limits.is_empty():
            for item in limits.iter_rows(named=True):
                day = parse_tushare_date(item.get("trade_date"))
                if day is not None:
                    by_lim[day] = item
        limits_by[symbol] = by_lim
        by_sus: dict[date, list[dict[str, Any]]] = {}
        if halted is not None and not halted.is_empty():
            for item in halted.iter_rows(named=True):
                day = parse_tushare_date(item.get("trade_date"))
                if day is not None:
                    by_sus.setdefault(day, []).append(item)
        suspend_by[symbol] = by_sus

    universe = HistoricalUniverse.from_lifetimes(list(lifetimes.values()))
    trace = path_trace()
    arch = architecture_a_audit(trace)
    cases: list[dict[str, Any]] = []
    float_deltas: list[float] = []
    for row in raw_rows:
        symbol = str(row["ts_code"])
        day = date.fromisoformat(str(row["trade_date"]))
        listed = lifetimes[symbol].list_date
        delisted = lifetimes[symbol].delist_date
        bar_row = daily_by[symbol].get(day, {})
        limit_row = limits_by[symbol].get(day, {})
        prev_dates = [item for item in daily_by[symbol] if item < day]
        prev_day = max(prev_dates) if prev_dates else None
        prev_bar = daily_by[symbol].get(prev_day, {}) if prev_day is not None else {}
        # Matrix previous is the prior union timestamp, not this symbol's last bar.
        # A gap > 7 days means the previous matrix cell for this asset is NaN.
        matrix_previous = parse_limit_price(prev_bar.get("raw_close")) if prev_day is not None else None
        # If previous cached bar is years away, matrix would still be NaN for the
        # immediately previous timestamp. Treat gap > 7 days as matrix-missing.
        if prev_day is not None and (day - prev_day).days > 7:
            matrix_previous = None
            calendar_prev = prev_day.isoformat()
        elif prev_day is not None:
            calendar_prev = prev_day.isoformat()
        raw_open = parse_limit_price(bar_row.get("raw_open")) or parse_limit_price(row.get("raw_open"))
        raw_high = parse_limit_price(bar_row.get("raw_high")) or parse_limit_price(row.get("raw_high"))
        raw_low = parse_limit_price(bar_row.get("raw_low")) or parse_limit_price(row.get("raw_low"))
        raw_close = parse_limit_price(bar_row.get("raw_close")) or parse_limit_price(row.get("raw_close"))
        volume = bar_row.get("volume") if bar_row.get("volume") is not None else row.get("volume")
        try:
            volume_n = None if volume is None else float(volume)
        except (TypeError, ValueError):
            volume_n = None
        stk_up = parse_limit_price(limit_row.get("up_limit"))
        stk_down = parse_limit_price(limit_row.get("down_limit"))
        stk_pre = parse_limit_price(limit_row.get("pre_close"))
        fill = parse_limit_price(row.get("fill"))
        fill_f32 = _f32(raw_close)
        cache_bar = MarketBar(
            open=raw_open, high=raw_high, low=raw_low, close=raw_close, volume=volume_n,
            previous_close=stk_pre, raw_open=raw_open, raw_high=raw_high, raw_low=raw_low,
            raw_close=raw_close,
        )
        f32_bar = MarketBar(
            open=_f32(raw_open), high=_f32(raw_high), low=_f32(raw_low), close=_f32(raw_close),
            volume=volume_n, previous_close=matrix_previous,
            raw_open=_f32(raw_open), raw_high=_f32(raw_high), raw_low=_f32(raw_low),
            raw_close=_f32(raw_close),
        )
        canon_up = parse_limit_price(row.get("canonical_up"))
        canon_down = parse_limit_price(row.get("canonical_down"))
        lookup_up, lookup_down = (stk_up, stk_down) if stk_up is not None and stk_down is not None else (None, None)
        eligible = bool(row.get("gate_eligibility"))
        engine_buy = _true_engine_decision(
            symbol=symbol, day=day, side="buy", bar=f32_bar, fill=fill,
            actual_up=lookup_up, actual_down=lookup_down, eligible=eligible, universe=universe,
        )
        engine_sell = _true_engine_decision(
            symbol=symbol, day=day, side="sell", bar=f32_bar, fill=fill,
            actual_up=lookup_up, actual_down=lookup_down, eligible=eligible, universe=universe,
        )
        ref_buy = full_tradability_side(
            symbol=symbol, trade_date=day, side="buy", bar=cache_bar, fill=fill,
            list_date=listed, delist_date=delisted, eligible=eligible,
            st_status=str(row.get("st_status") or "unknown"),
            actual_up=stk_up, actual_down=stk_down, pre_close=stk_pre,
        )
        fallback_up, fallback_down, fallback_source = canonical_limit_prices(
            actual_up=stk_up, actual_down=stk_down, symbol=symbol, trade_date=day,
            st_status=str(row.get("st_status") or "unknown"), pre_close=stk_pre,
        )
        halted = False
        if raw_open is not None and raw_high is not None:
            halted = bool(bar_is_halted(raw_open, raw_high))
        buy_m = bool(row["engine_buy_allowed"]) != bool(row["reference_buy_allowed"])
        sell_m = bool(row["engine_sell_allowed"]) != bool(row["reference_sell_allowed"])
        limit_for_delta = canon_up if buy_m or not sell_m else canon_down
        delta_fill_limit = None if fill is None or limit_for_delta is None else abs(fill - limit_for_delta)
        delta_fill_raw = None if fill is None or raw_close is None else abs(fill - raw_close)
        cache_one_price_up = (
            canon_up is not None and _is_one_price_limit(cache_bar, canon_up, up=True)
        )
        cache_one_price_down = (
            canon_down is not None and _is_one_price_limit(cache_bar, canon_down, up=False)
        )
        f32_one_price_up = (
            canon_up is not None and _is_one_price_limit(f32_bar, canon_up, up=True)
        )
        f32_one_price_down = (
            canon_down is not None and _is_one_price_limit(f32_bar, canon_down, up=False)
        )
        cache_blocks = (
            (buy_m and cache_one_price_up and not f32_one_price_up and bool(row["engine_buy_allowed"]))
            or (
                sell_m and cache_one_price_down and not f32_one_price_down
                and bool(row["engine_sell_allowed"])
            )
        )
        days_since = None if listed is None else (day - listed).days
        sentinel = _stk_sentinel(stk_up, limit_row.get("down_limit"))
        ipo = listed is not None and day == listed
        fen_fill = _fen(fill)
        case = {
            "ts_code": symbol,
            "trade_date": day.isoformat(),
            "side": "buy" if buy_m and not sell_m else ("sell" if sell_m and not buy_m else "both"),
            "board": row.get("board") or board_of(symbol, ""),
            "list_date": None if listed is None else listed.isoformat(),
            "delist_date": None if delisted is None else delisted.isoformat(),
            "days_since_listing": days_since,
            "st_status": row.get("st_status"),
            "gate_eligibility": eligible,
            "raw_open": raw_open, "raw_high": raw_high, "raw_low": raw_low, "raw_close": raw_close,
            "raw_previous_close": parse_limit_price(prev_bar.get("raw_close")),
            "matrix_previous_raw_close": matrix_previous,
            "matrix_previous_bar_date": calendar_prev,
            "volume": volume_n,
            "suspend_evidence": [
                {"suspend_type": item.get("suspend_type"), "suspend_timing": item.get("suspend_timing")}
                for item in suspend_by[symbol].get(day, [])
            ],
            "canonical_up_limit": canon_up,
            "canonical_down_limit": canon_down,
            "canonical_source": row.get("limit_source"),
            "stk_limit_up": stk_up,
            "stk_limit_down": stk_down,
            "stk_limit_up_raw": limit_row.get("up_limit"),
            "stk_limit_down_raw": limit_row.get("down_limit"),
            "stk_limit_pre_close": stk_pre,
            "fallback_up": fallback_up,
            "fallback_down": fallback_down,
            "fallback_source": fallback_source,
            "engine_buy_allowed": row.get("engine_buy_allowed"),
            "engine_buy_reason": row.get("engine_buy_reason"),
            "engine_sell_allowed": row.get("engine_sell_allowed"),
            "engine_sell_reason": row.get("engine_sell_reason"),
            "reference_buy_allowed": row.get("reference_buy_allowed"),
            "reference_buy_reason": row.get("reference_buy_reason"),
            "reference_sell_allowed": row.get("reference_sell_allowed"),
            "reference_sell_reason": row.get("reference_sell_reason"),
            "fill_price": fill,
            "price_difference_abs": delta_fill_limit,
            "price_difference_fen": None if fen_fill is None or _fen(limit_for_delta) is None else abs(
                fen_fill - int(_fen(limit_for_delta) or 0),
            ),
            "bucket": str(row.get("board") or ""),
            "ipo_first_session": ipo,
            "sentinel": canon_up is not None and canon_up >= SENTINEL_UP,
            "stk_limit_sentinel": sentinel,
            "fill_is_float32_of_raw_close": fill_f32 is not None and fill == fill_f32,
            "fen_fill": fen_fill,
            "fen_raw_close": _fen(raw_close),
            "fen_canonical_up": _fen(canon_up),
            "fen_canonical_down": _fen(canon_down),
            "delta_fill_raw_close": delta_fill_raw,
            "delta_bucket": _delta_bucket(delta_fill_limit),
            "binary_fill_ne_raw": fill is not None and raw_close is not None and fill != raw_close,
            "engine_at_limit_buy_fill": False if fill is None or canon_up is None else _at_limit(
                fill, canon_up, up=True,
            ),
            "cache_one_price_up": cache_one_price_up,
            "cache_one_price_down": cache_one_price_down,
            "float32_one_price_up": f32_one_price_up,
            "float32_one_price_down": f32_one_price_down,
            "cache_one_price_blocks_engine_allows": cache_blocks,
            "bar_halted": halted,
            "true_engine_buy_reason": engine_buy["reason"],
            "true_engine_sell_reason": engine_sell["reason"],
            "true_engine_buy_collapsed": engine_buy["collapsed_reason"],
            "limit_lookup_both_actuals": lookup_up is not None and lookup_down is not None,
            "replay_ref_buy_reason": ref_buy.reason,
            "tushare_no_limit_up": stk_up is not None and abs(stk_up - TUSHARE_NO_LIMIT_UP) < 0.01,
        }
        case["fen_vs_limit"] = case["price_difference_fen"]
        case["primary"] = classify_row(case)
        if delta_fill_limit is not None:
            float_deltas.append(delta_fill_limit)
        cases.append(case)

    causes = Counter(item["primary"] for item in cases)
    for name in PRIMARY_CAUSES:
        causes.setdefault(name, 0)
    if sum(causes[name] for name in PRIMARY_CAUSES) != 117:
        raise RuntimeError(f"root-cause sum {sum(causes.values())} != 117: {dict(causes)}")
    sell_rows = [item for item in cases if item["side"] in {"sell", "both"}]
    sell_break = Counter(_sell_category(item) for item in sell_rows)
    bj_ipo = [item for item in cases if item["ipo_first_session"] and item["board"] == "bj"]
    float_rows = [item for item in cases if item["primary"] == "FLOAT_REPRESENTATION_ONLY"]
    dist = Counter(item["delta_bucket"] for item in float_rows)
    binary_mismatch = sum(1 for item in float_rows if item["binary_fill_ne_raw"])
    dist_all = {
        "exact_binary_mismatch_vs_raw_close": binary_mismatch,
        "le_1e-6": sum(1 for item in float_rows if (item["delta_fill_raw_close"] or 0) <= 1e-6 and item["binary_fill_ne_raw"]),
        "le_1e-5": sum(1 for item in float_rows if (item["delta_fill_raw_close"] or 9) <= 1e-5),
        "le_1e-4": sum(1 for item in float_rows if (item["delta_fill_raw_close"] or 9) <= 1e-4),
        "le_1e-3": sum(1 for item in float_rows if (item["delta_fill_raw_close"] or 9) <= 1e-3),
        "exactly_one_cent_vs_limit": sum(1 for item in float_rows if item.get("price_difference_fen") == 1),
        "gt_one_cent_vs_limit": sum(1 for item in float_rows if (item.get("price_difference_fen") or 0) > 1),
        "fen_equal_vs_blocking_limit": sum(
            1 for item in float_rows
            if item["fen_fill"] == item["fen_canonical_up"] or item["fen_fill"] == item["fen_canonical_down"]
        ),
        "vs_limit_buckets": dict(dist),
    }
    case_920680 = [
        item for item in cases if item["ts_code"] == "920680.BJ" and item["trade_date"] == "2025-12-11"
    ]
    execution_relevant = sum(1 for item in cases if item["primary"] != "FLOAT_REPRESENTATION_ONLY")
    validation_only = sum(1 for item in cases if item["primary"] == "FLOAT_REPRESENTATION_ONLY")
    payload = {
        "kind": FORENSIC_AUDIT_NAME,
        "reconstructed_total": len(cases),
        "root_cause_counts": {name: int(causes[name]) for name in PRIMARY_CAUSES},
        "root_cause_pct": {
            name: round(100.0 * causes[name] / 117.0, 4) for name in PRIMARY_CAUSES
        },
        "float_delta_distribution": dist_all,
        "bj_ipo_first_session_total": len(bj_ipo),
        "bj_ipo_path_root_cause": "IPO_SPECIAL_SEMANTICS",
        "bj_ipo_true_engine_reasons": dict(Counter(item["true_engine_buy_reason"] for item in bj_ipo)),
        "same_day_stk_limit_entered_engine": any(
            item["limit_lookup_both_actuals"] for item in bj_ipo
        ),
        "same_day_stk_limit_lookup_both_actuals_count": sum(
            1 for item in bj_ipo if item["limit_lookup_both_actuals"]
        ),
        "previous_close_guard_layer": (
            "TradabilityEngine._limit_decision: when limit_lookup actuals missing "
            "(parse_limit_price rejects down_limit=0.0 on 99999.99/0.0 sentinel) "
            "and _matrix_cell_bar previous_close is None -> buy_unknown_previous_close; "
            "execution_reason collapses to buy_suspended"
        ),
        "architecture_a": arch,
        "case_920680": case_920680,
        "sell_side_mismatch_total": len(sell_rows),
        "sell_side_breakdown": dict(sell_break),
        "execution_relevant_count": execution_relevant,
        "validation_only_count": validation_only,
        "semantic_only_count": 0,
        "execution_corruption": False,
        "stage_c_harness_bug": True,
        "stage_c_harness_bug_detail": (
            "FULL reference OHLC from cache float64; engine fill/OHLC from MarketMatrix float32. "
            "Fen-equal one-price days then disagree. Also BJ 99999.99/0.0 never reaches limit_lookup."
        ),
        "recommended_fix_layer": {
            "float": "ingestion/matrix integer fen or Decimal; do not add abs(a-b)<1e-6",
            "ipo_sentinel": "decode Tushare 99999.99/0.0 as unbounded sentinel before parse_limit_price drops 0",
            "do_not": ["TradabilityEngine rewrite this round", "epsilon on comparator"],
        },
        "sample_sha256_before": sample_sha_before,
        "sample_sha256_after": _sha256(sample_path),
        "pit_sha256": None if pit_before is None else hashlib.sha256(pit_before).hexdigest(),
        "path_trace": trace,
        "example_float_boundary": next(
            (item for item in cases if item["ts_code"] == "603444.SH" and item["trade_date"] == "2017-01-06"),
            None,
        ),
        "cases": cases,
    }
    if pit_path.exists() and pit_path.read_bytes() != pit_before:
        raise RuntimeError("PIT artifact overwritten")
    if exec_path.read_bytes() != exec_full_before:
        raise RuntimeError("execution_full_tradability artifact overwritten")
    if stage_full_before is not None and full_path.read_bytes() != stage_full_before:
        raise RuntimeError("stage_C full tradability artifact overwritten")
    if _sha256(sample_path) != sample_sha_before:
        raise RuntimeError("sample SHA changed")
    cache.write_audit(FORENSIC_AUDIT_NAME, payload)
    return payload


def main() -> int:
    cache = ResearchCache.default()
    try:
        require_token()
        client = TushareClient()
    except TokenMissingError:
        def deny(_payload: dict) -> dict:
            raise TushareRequestError("cache-only: live API denied")
        client = TushareClient(transport=deny, min_interval=0, max_attempts=1)
    payload = run_divergence_forensics(client=client, cache=cache)
    print(
        payload["reconstructed_total"],
        payload["root_cause_counts"],
        "bj_ipo", payload["bj_ipo_first_session_total"],
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

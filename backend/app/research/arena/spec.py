"""Frozen Round-1 arena specification. Load and validate before any backtest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

SPEC_FILENAME = "strategy_arena_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
ALLOWED_TIERS = (0.20, 0.30, 0.50)
MAX_SINGLE_POSITION = 0.50
MAX_EXPOSURE = 1.0
DRAWDOWN_HARD_LIMIT = 0.30
INITIAL_CAPITAL = 100_000.0
STRATEGY_IDS = ("S1", "S2", "S3", "S4", "S5", "S6")
CONTROL_IDS = ("CONTROL_CASH", "CONTROL_UNIVERSE_EW")

# Domain-chosen Round-1 constants. Not fitted on 2017-2026 results.
FROZEN_SPEC: dict[str, Any] = {
    "arena_id": "strategy_arena_v1",
    "round": 1,
    "parameter_search": "forbidden",
    "research_window": {"start": "2017-01-01", "end": "2026-08-18"},
    "sample": {
        "name": "sample_C_2017_boundary",
        "sha256": "51c6f793f20f897ae2b6fb63ccdac12105453e8710c9fd06efd0a5aa97f85f75",
        "size": 512,
    },
    "capital": {
        "initial_cny": INITIAL_CAPITAL,
        "side": "long_only",
        "max_exposure": MAX_EXPOSURE,
        "max_single_position": MAX_SINGLE_POSITION,
        "allowed_tiers": list(ALLOWED_TIERS),
        "cash_is_valid": True,
        "leverage": False,
        "short_selling": False,
        "borrowing": False,
        "no_tier_upgrade_from_leftover_cash": True,
        "no_partial_tier_fill": True,
        "lot_size_shares": 100,
    },
    "risk": {"max_drawdown_hard_limit": DRAWDOWN_HARD_LIMIT, "primary_rank": "final_nav"},
    "execution": {
        "framework": "TradabilityEngine + MatcherConfig defaults via arena portfolio",
        "entry_fill": "open_t+1",
        "exit_fill": "open_t+1",
        "signal_timing": "close_confirmed_then_next_tradable_open",
        "intraday": False,
        "fees_pct": 0.0002,
        "commission_pct": None,
        "stamp_tax_pct": None,
        "slippage_bps": 5.0,
        "fill_policy": "conservative",
        "t_plus_one": True,
        "notes": [
            "Costs follow existing MatcherConfig defaults: 2 bps commission + 5 bps slippage per side.",
            "Stamp tax unset (0) to match current production default; not changed for arena results.",
            "Limit-up/down, halt, UNKNOWN ST, Gate eligibility, listing/delisting use Stage C lookups.",
            "Fill prices are unadjusted raw OHLC. Indicators use contemporaneous adj_factor (PIT hfq).",
        ],
    },
    "amount_unit": "tushare_thousands_cny",
    "conflict": {
        "sort": "signal_strength_desc_then_symbol",
        "allocate_in_sort_order": True,
        "skip_if_remaining_cash_below_tier": True,
        "skip_if_exposure_would_exceed_100pct": True,
    },
    "controls": {
        "CONTROL_CASH": {
            "id": "CONTROL_CASH",
            "name": "Cash",
            "competes_for_champion": False,
            "description": "100% cash. NAV stays at initial capital.",
        },
        "CONTROL_UNIVERSE_EW": {
            "id": "CONTROL_UNIVERSE_EW",
            "name": "Stage C universe equal-weight",
            "competes_for_champion": False,
            "description": (
                "Equal-weight daily total-return index of present eligible sample names. "
                "CSI300/index bars are not in the research cache. Zero cost. Diagnostic only."
            ),
        },
    },
    "strategies": {
        "S1": {
            "id": "S1",
            "name": "SECOND_IMPULSE",
            "hypothesis": (
                "First abnormal impulse marks attention; the higher-odds entry is a later "
                "orderly consolidation and second breakout, not the first limit-up chase."
            ),
            "regime_filter": "NO",
            "entry_timing": "close_confirmed_next_open",
            "lookbacks": {"impulse": 15, "ma": 20, "atr_fast": 5, "atr_slow": 15, "vol": 20},
            "entry": {
                "impulse_1d_min": 0.07,
                "impulse_10d_min": 0.15,
                "impulse_lookback": 15,
                "atr_fast_vs_slow_max": 0.75,
                "ret_5d_min": -0.08,
                "ret_5d_max": 0.05,
                "breakout_volume_ratio": 1.2,
                "min_amount": 15000,
            },
            "exit": {
                "close_below_ma20": True,
                "stop_loss_pct": 0.08,
                "max_hold_days": 20,
            },
            "tiers": {
                "0.20": "impulse + contraction + second breakout above prior 10d high",
                "0.30": "20% setup and 20d return rank >= 0.70",
                "0.50": "30% setup and 20d return rank >= 0.85 and volume ratio >= 1.5",
            },
            "strength": "20d_return_rank",
        },
        "S2": {
            "id": "S2",
            "name": "RELATIVE_STRENGTH_CONCENTRATION",
            "hypothesis": (
                "A small account can hold only the strongest names and stay in cash when "
                "breadth is weak."
            ),
            "regime_filter": "YES",
            "regime_rule": (
                "No new entries when the sample-universe median 20d return on the signal "
                "bar is < 0. Breadth is PIT at that close. Not an index series."
            ),
            "entry_timing": "ranking_confirmed_next_open",
            "lookbacks": {"rs_fast": 20, "rs_slow": 60, "ma_fast": 20, "ma_slow": 60},
            "entry": {
                "rs20_rank_min": 0.90,
                "rs60_rank_min": 0.80,
                "require_close_above_ma20": True,
                "require_ma20_above_ma60": True,
                "min_amount": 20000,
            },
            "exit": {
                "rs20_rank_below": 0.40,
                "close_below_ma20": True,
                "stop_loss_pct": 0.10,
                "max_hold_days": 40,
            },
            "tiers": {
                "0.20": "rs20 rank >= 0.90 and rs60 rank >= 0.80",
                "0.30": "rs20 rank >= 0.95 and rs60 rank >= 0.85",
                "0.50": "rs20 rank >= 0.97 and rs60 rank >= 0.90",
            },
            "strength": "rs20_rank",
        },
        "S3": {
            "id": "S3",
            "name": "LIMIT_UP_CONTINUATION",
            "hypothesis": (
                "A valid ordinary limit-up can leave short continuation. The locked day itself "
                "is not assumed fillable."
            ),
            "regime_filter": "NO",
            "entry_timing": "close_confirmed_next_open",
            "entry": {
                "event": "prior_bar_ordinary_limit_up",
                "hold_vs_event_close_min": 0.97,
                "signal_bar_must_not_be_ordinary_limit_up": True,
                "min_amount": 20000,
                "ignore_sentinel_as_limit_up": True,
            },
            "exit": {
                "close_below_event_close": True,
                "stop_loss_pct": 0.07,
                "max_hold_days": 8,
            },
            "tiers": {
                "0.20": "hold after ordinary limit-up, not locked on signal bar",
                "0.30": "20% setup and event-day amount >= 50000",
                "0.50": "30% setup and signal close > event high",
            },
            "strength": "event_amount",
        },
        "S4": {
            "id": "S4",
            "name": "STRONG_PULLBACK_RESTART",
            "hypothesis": (
                "An established uptrend that pulls back in an orderly way and then recovers "
                "can offer better odds than chasing the first breakout."
            ),
            "regime_filter": "NO",
            "entry_timing": "recovery_confirmed_next_open",
            "lookbacks": {"trend": 60, "swing": 20},
            "entry": {
                "prior_60d_return_min": 0.20,
                "pullback_from_20d_high_min": 0.08,
                "pullback_from_20d_high_max": 0.20,
                "require_close_above_ma60": True,
                "recovery_close_above_ma20": True,
                "min_amount": 15000,
            },
            "exit": {
                "close_below_ma60": True,
                "stop_loss_pct": 0.08,
                "max_hold_days": 25,
            },
            "tiers": {
                "0.20": "prior strength + 8-20% pullback + MA20 recovery",
                "0.30": "20% setup and 60d return rank >= 0.70",
                "0.50": "30% setup and pullback in 0.10-0.18 and 60d return rank >= 0.85",
            },
            "strength": "rs60_rank",
        },
        "S5": {
            "id": "S5",
            "name": "PANIC_REVERSAL",
            "hypothesis": (
                "A quality name with a short panic decline and then clear demand can mean-revert "
                "quickly. Not buy-the-dip without reversal evidence."
            ),
            "regime_filter": "NO",
            "entry_timing": "reversal_confirmed_next_open",
            "lookbacks": {"prior": 60, "vol": 20},
            "entry": {
                "prior_60d_return_min": 0.0,
                "panic_1d_max": -0.07,
                "panic_3d_max": -0.12,
                "reversal_close_gt_open": True,
                "reversal_close_gt_prev_close": True,
                "reversal_volume_ratio": 1.3,
                "close_vs_ma60_floor": 0.92,
                "min_amount": 15000,
            },
            "exit": {
                "take_profit_pct": 0.08,
                "stop_loss_pct": 0.05,
                "max_hold_days": 8,
                "new_low_vs_panic_low": True,
            },
            "tiers": {
                "0.20": "prior non-negative 60d + panic + reversal bar",
                "0.30": "20% setup and prior 60d return >= 0.10",
                "0.50": "30% setup and reversal amount >= 30000 and close > MA20",
            },
            "strength": "panic_depth",
        },
        "S6": {
            "id": "S6",
            "name": "TREND_ACCELERATION_BREAKOUT",
            "hypothesis": (
                "Large winners more often come from an existing trend that compresses then "
                "accelerates, not from calling a bottom."
            ),
            "regime_filter": "YES",
            "regime_rule": (
                "No new entries when sample-universe median 20d return on the signal bar is < -0.03."
            ),
            "entry_timing": "breakout_confirmed_next_open",
            "lookbacks": {"trend": 60, "base": 10, "breakout": 20},
            "entry": {
                "prior_60d_return_min": 0.10,
                "require_close_above_ma60": True,
                "require_ma20_above_ma60": True,
                "compression_range_pct_max": 0.12,
                "volume_ratio_min": 1.5,
                "min_amount": 20000,
            },
            "exit": {
                "close_below_ma20": True,
                "stop_loss_pct": 0.10,
                "max_hold_days": 60,
                "no_mechanical_3d_exit": True,
            },
            "tiers": {
                "0.20": "trend + compression + 20d high breakout",
                "0.30": "20% setup and 20d return rank >= 0.80",
                "0.50": "30% setup and 20d return rank >= 0.90 and volume ratio >= 2.0",
            },
            "strength": "rs20_rank",
        },
    },
}


def canonical_spec_text(spec: dict[str, Any] | None = None) -> str:
    payload = FROZEN_SPEC if spec is None else spec
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def spec_sha256(spec: dict[str, Any] | None = None) -> str:
    return hashlib.sha256(canonical_spec_text(spec).encode("utf-8")).hexdigest()


def write_frozen_spec(path: Path | None = None) -> Path:
    target = path or SPEC_PATH
    target.write_text(canonical_spec_text(), encoding="utf-8")
    return target


def load_frozen_spec(path: Path | None = None) -> dict[str, Any]:
    target = path or SPEC_PATH
    loaded = json.loads(target.read_text(encoding="utf-8"))
    if loaded != FROZEN_SPEC:
        raise RuntimeError("strategy_arena_v1_spec.json drifted from FROZEN_SPEC")
    if canonical_spec_text(loaded) != target.read_text(encoding="utf-8"):
        raise RuntimeError("strategy_arena_v1_spec.json is not canonical encoding")
    return loaded


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("round") != 1:
        errors.append("round must be 1")
    if spec.get("parameter_search") != "forbidden":
        errors.append("parameter_search must be forbidden")
    window = spec.get("research_window") or {}
    if window.get("start") != "2017-01-01" or window.get("end") != "2026-08-18":
        errors.append("research window mutated")
    sample = spec.get("sample") or {}
    if sample.get("sha256") != FROZEN_SPEC["sample"]["sha256"]:
        errors.append("sample SHA mutated")
    capital = spec.get("capital") or {}
    if capital.get("allowed_tiers") != list(ALLOWED_TIERS):
        errors.append("position tiers mutated")
    if capital.get("max_single_position") != MAX_SINGLE_POSITION:
        errors.append("max single position mutated")
    if capital.get("leverage") or capital.get("short_selling") or capital.get("borrowing"):
        errors.append("leverage/short/borrow enabled")
    if spec.get("risk", {}).get("max_drawdown_hard_limit") != DRAWDOWN_HARD_LIMIT:
        errors.append("drawdown hard limit mutated")
    strategies = spec.get("strategies") or {}
    if tuple(strategies) != STRATEGY_IDS:
        errors.append("strategy set mutated")
    for sid in STRATEGY_IDS:
        item = strategies.get(sid) or {}
        tiers = item.get("tiers") or {}
        if set(tiers) != {"0.20", "0.30", "0.50"}:
            errors.append(f"{sid} tiers incomplete")
        if item.get("entry_timing") not in {
            "close_confirmed_next_open",
            "ranking_confirmed_next_open",
            "recovery_confirmed_next_open",
            "reversal_confirmed_next_open",
            "breakout_confirmed_next_open",
        }:
            errors.append(f"{sid} entry timing invalid")
        if item.get("regime_filter") not in {"YES", "NO"}:
            errors.append(f"{sid} regime_filter invalid")
        if item.get("regime_filter") == "YES" and not item.get("regime_rule"):
            errors.append(f"{sid} regime YES without frozen rule")
    execution = spec.get("execution") or {}
    if execution.get("entry_fill") != "open_t+1":
        errors.append("entry fill is not next-open")
    if execution.get("intraday") is True:
        errors.append("intraday fills are not supported by daily PIT data")
    return errors


def require_valid_spec(spec: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = load_frozen_spec() if spec is None else spec
    errors = validate_spec(payload)
    if errors:
        raise RuntimeError("arena spec invalid: " + "; ".join(errors))
    return payload

"""Phase 2.2.6 integer-fen quoted-price comparison remediation.

Does not overwrite prior Stage C / PIT / sentinel artifacts.
Does not change Gate, strategy, sentinel pair semantics, or research boundary.
"""
from __future__ import annotations

import hashlib
import inspect
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from app.research.tradability import (
    MarketBar,
    TradabilityContext,
    TradabilityEngine,
    at_quoted_limit,
    yuan_to_fen,
)
from app.research.tushare.cache import ResearchCache
from app.research.tushare.client import (
    TokenMissingError,
    TushareClient,
    TushareRequestError,
    require_token,
)
from app.research.tushare.divergence_forensics import FORENSIC_AUDIT_NAME, load_json
from app.research.tushare.full_tradability import full_tradability_side
from app.research.tushare.limits import parse_limit_price
from app.research.tushare.pit_validation import PIT_AUDIT_NAME
from app.research.tushare.sentinel_remediation import (
    EXECUTION_AFTER_SENTINEL_NAME,
    STAGE_AFTER_SENTINEL_NAME,
    architecture_a_sentinel_path,
)
from app.research.tushare.sentinel_remediation import (
    REMEDIATION_AUDIT_NAME as SENTINEL_REMEDIATION_NAME,
)
from app.research.tushare.stage_c import SAMPLE_C_AUDIT_NAME
from app.research.tushare.stage_c_full import (
    EXECUTION_FULL_AUDIT_NAME,
    FROZEN_SAMPLE_SHA256,
    STAGE_C_FULL_AUDIT_NAME,
    run_stage_c_full_tradability,
)
from app.research.universe import HistoricalUniverse, InstrumentLifetime

FLOAT_REMEDIATION_AUDIT_NAME = "float_remediation_C_2017_boundary"
EXECUTION_AFTER_FLOAT_NAME = "execution_full_tradability_after_float_C_2017_boundary"
STAGE_AFTER_FLOAT_NAME = "stage_C_2017_boundary_full_tradability_after_float"
PIT_AFTER_NAME = "pit_validation_C_2017_boundary_after_cache_fill"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _as_float(value: object) -> float | None:
    return parse_limit_price(value)


def _f32(value: object) -> float | None:
    parsed = _as_float(value)
    if parsed is None:
        return None
    return float(np.float32(parsed))


def _bar(row: dict[str, Any], *, use_float32: bool) -> MarketBar:
    convert = _f32 if use_float32 else _as_float
    close = convert(row.get("raw_close")) or convert(row.get("close"))
    open_ = convert(row.get("raw_open")) or convert(row.get("open")) or close
    high = convert(row.get("raw_high")) or convert(row.get("high")) or close
    low = convert(row.get("raw_low")) or convert(row.get("low")) or close
    volume = row.get("volume")
    try:
        volume_n = None if volume is None else float(volume)
    except (TypeError, ValueError):
        volume_n = None
    if volume_n is None:
        volume_n = 1000.0
    return MarketBar(
        open=open_, high=high, low=low, close=close, volume=volume_n,
        previous_close=convert(row.get("raw_previous_close")),
        raw_open=open_, raw_high=high, raw_low=low, raw_close=close,
    )


def _universe(symbol: str, list_date: date | None, delist_date: date | None) -> HistoricalUniverse:
    listed = list_date or date(2010, 1, 1)
    return HistoricalUniverse.from_lifetimes([
        InstrumentLifetime(
            symbol=symbol, asset_type="stock", list_date=listed, delist_date=delist_date,
            list_date_known=True, delist_date_known=True, risk_warnings_known=True,
            list_date_source="authoritative", delist_date_source="authoritative",
        ),
    ])


def replay_float_keys(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Replay frozen FLOAT keys at the comparison boundary. Not a sample filter."""
    rows: list[dict[str, Any]] = []
    resolved = 0
    eligibility_changed = 0
    remaining = 0
    for item in cases:
        symbol = str(item["ts_code"])
        day = date.fromisoformat(str(item["trade_date"]))
        list_date = None if not item.get("list_date") else date.fromisoformat(str(item["list_date"]))
        delist_date = None if not item.get("delist_date") else date.fromisoformat(str(item["delist_date"]))
        fill = item.get("fill_price")
        up = item.get("canonical_up_limit")
        down = item.get("canonical_down_limit")
        bar_exec = _bar(item, use_float32=True)
        bar_ref = _bar(item, use_float32=False)
        eligible = bool(item.get("gate_eligibility"))
        st_status = str(item.get("st_status") or "normal")
        engine = TradabilityEngine(_universe(symbol, list_date, delist_date))
        ctx = TradabilityContext(
            bar=bar_exec, asset_type="stock", fill_price=fill,
            limit_up=up, limit_down=down, limit_source="stk_limit", eligible=eligible,
        )
        buy = engine.can_buy(symbol, day, ctx)
        sell = engine.can_sell(symbol, day, ctx)
        ref_buy = full_tradability_side(
            symbol=symbol, trade_date=day, side="buy", bar=bar_ref, fill=fill,
            list_date=list_date, delist_date=delist_date, eligible=eligible, st_status=st_status,
            actual_up=item.get("stk_limit_up_raw") or item.get("stk_limit_up") or up,
            actual_down=item.get("stk_limit_down_raw") if item.get("stk_limit_down_raw") is not None else (
                item.get("stk_limit_down") or down
            ),
            pre_close=item.get("stk_limit_pre_close"),
        )
        ref_sell = full_tradability_side(
            symbol=symbol, trade_date=day, side="sell", bar=bar_ref, fill=fill,
            list_date=list_date, delist_date=delist_date, eligible=eligible, st_status=st_status,
            actual_up=item.get("stk_limit_up_raw") or item.get("stk_limit_up") or up,
            actual_down=item.get("stk_limit_down_raw") if item.get("stk_limit_down_raw") is not None else (
                item.get("stk_limit_down") or down
            ),
            pre_close=item.get("stk_limit_pre_close"),
        )
        matched = buy.allowed == ref_buy.allowed and sell.allowed == ref_sell.allowed
        if matched:
            resolved += 1
        else:
            remaining += 1
        new_reason = buy.reason if str(item.get("side")) == "buy" else sell.reason
        if new_reason in {"ineligible", "unknown_st_status", "not_listed", "delisted", "buy_suspended"}:
            eligibility_changed += 1
        rows.append({
            "ts_code": symbol,
            "trade_date": day.isoformat(),
            "side": item.get("side"),
            "raw_close": item.get("raw_close"),
            "matrix_fill": fill,
            "canonical_up": up,
            "canonical_down": down,
            "fen_fill": yuan_to_fen(fill),
            "fen_up": yuan_to_fen(up),
            "fen_down": yuan_to_fen(down),
            "fen_equal_to_blocking_limit": (
                yuan_to_fen(fill) == yuan_to_fen(up) or yuan_to_fen(fill) == yuan_to_fen(down)
            ),
            "old_engine_buy_allowed": item.get("engine_buy_allowed"),
            "old_reference_buy_allowed": item.get("reference_buy_allowed"),
            "new_engine_buy_allowed": buy.allowed,
            "new_engine_buy_reason": buy.reason,
            "new_engine_sell_allowed": sell.allowed,
            "new_engine_sell_reason": sell.reason,
            "new_reference_buy_allowed": ref_buy.allowed,
            "new_reference_buy_reason": ref_buy.reason,
            "new_reference_sell_allowed": ref_sell.allowed,
            "new_reference_sell_reason": ref_sell.reason,
            "matched": matched,
        })
    return {
        "replayed": len(cases),
        "resolved": resolved,
        "remaining": remaining,
        "eligibility_changed": eligibility_changed,
        "rows": rows,
    }


def representation_trace() -> dict[str, Any]:
    tradability_src = Path(__file__).resolve().parents[1].joinpath("tradability.py").read_text(
        encoding="utf-8",
    )
    matrix_src = Path(__file__).resolve().parents[2].joinpath("backtest", "matrix.py").read_text(
        encoding="utf-8",
    )
    execution_src = Path(__file__).with_name("execution_canonical.py").read_text(encoding="utf-8")
    at_limit_src = inspect.getsource(at_quoted_limit)
    yuan_src = inspect.getsource(yuan_to_fen)
    return {
        "execution_path": (
            "raw cache float64 -> Stage C panel -> build_market_matrix _float_matrix "
            "cast pl.Float32 -> fill=float(matrix.raw_close) -> TradabilityEngine._limit_decision "
            "-> at_quoted_limit via yuan_to_fen"
        ),
        "reference_path": (
            "raw cache float64 bar + same matrix fill -> full_tradability_side "
            "-> canonical_side_allowed -> at_quoted_limit via yuan_to_fen"
        ),
        "precision_loss": "MarketMatrix OHLC/raw_close stored np.float32",
        "old_comparison": "fill + 1e-6 >= limit (binary, mixed float32/float64)",
        "new_comparison": "integer fen ROUND_HALF_UP on 0.01 yuan",
        "matrix_still_float32": 'dtype=np.float32' in matrix_src and "def _float_matrix(" in matrix_src,
        "matrix_fully_integerized": False,
        "engine_uses_at_quoted_limit": "at_quoted_limit" in tradability_src,
        "reference_uses_at_quoted_limit": "at_quoted_limit" in execution_src,
        "no_epsilon_in_at_quoted_limit": "1e-5" not in at_limit_src and "1e-6" not in at_limit_src,
        "not_int_times_100": "int(price * 100)" not in yuan_src and "int(number * 100)" not in yuan_src,
    }


def run_float_remediation(*, client: TushareClient, cache: ResearchCache) -> dict[str, Any]:
    audit_root = cache.root / "audit"
    sample_path = audit_root / f"{SAMPLE_C_AUDIT_NAME}.json"
    pit_path = audit_root / f"{PIT_AFTER_NAME}.json"
    pit_orig = audit_root / f"{PIT_AUDIT_NAME}.json"
    forensic_path = audit_root / f"{FORENSIC_AUDIT_NAME}.json"
    old_exec_path = audit_root / f"{EXECUTION_FULL_AUDIT_NAME}.json"
    old_stage_path = audit_root / f"{STAGE_C_FULL_AUDIT_NAME}.json"
    sentinel_path = audit_root / f"{SENTINEL_REMEDIATION_NAME}.json"
    sentinel_exec = audit_root / f"{EXECUTION_AFTER_SENTINEL_NAME}.json"
    sentinel_stage = audit_root / f"{STAGE_AFTER_SENTINEL_NAME}.json"
    sample_sha_before = _sha256(sample_path)
    if sample_sha_before != FROZEN_SAMPLE_SHA256:
        raise RuntimeError("frozen sample SHA changed")
    preserved = {
        path: path.read_bytes()
        for path in (
            forensic_path, old_exec_path, old_stage_path, pit_path, pit_orig,
            sentinel_path, sentinel_exec, sentinel_stage, sample_path,
        )
        if path.exists()
    }

    forensic = load_json(forensic_path)
    float_cases = [
        item for item in (forensic.get("cases") or [])
        if item.get("primary") == "FLOAT_REPRESENTATION_ONLY"
    ]
    if len(float_cases) != 94:
        raise RuntimeError(f"expected 94 FLOAT forensic keys, found {len(float_cases)}")

    print("float_remediation replaying 94 FLOAT keys", flush=True)
    replay = replay_float_keys(float_cases)
    if replay["remaining"] != 0 or replay["resolved"] != 94:
        raise RuntimeError(
            f"exact-94 replay failed: resolved={replay['resolved']} remaining={replay['remaining']}",
        )
    if replay["eligibility_changed"]:
        raise RuntimeError("94 replay changed eligibility/rejection class, not price-unit equality")

    print("float_remediation starting full tradability replay", flush=True)
    full_after = run_stage_c_full_tradability(
        client=client,
        cache=cache,
        stage_audit_name=STAGE_AFTER_FLOAT_NAME,
        execution_audit_name=EXECUTION_AFTER_FLOAT_NAME,
        extra_preserved=(
            EXECUTION_FULL_AUDIT_NAME,
            STAGE_C_FULL_AUDIT_NAME,
            FORENSIC_AUDIT_NAME,
            SENTINEL_REMEDIATION_NAME,
            EXECUTION_AFTER_SENTINEL_NAME,
            STAGE_AFTER_SENTINEL_NAME,
        ),
    )
    after_diffs = list(full_after.get("remaining_divergence_rows") or [])
    after_keys = {(item.get("ts_code"), item.get("trade_date")) for item in after_diffs}
    float_keys = {(item.get("ts_code"), item.get("trade_date")) for item in float_cases}
    ipo_keys = {
        (item.get("ts_code"), item.get("trade_date"))
        for item in (forensic.get("cases") or [])
        if item.get("primary") == "IPO_SPECIAL_SEMANTICS"
    }
    key_920680 = ("920680.BJ", "2025-12-11")
    float_remaining = sum(1 for key in after_keys if key in float_keys)
    ipo_remaining = sum(1 for key in after_keys if key in ipo_keys)
    remaining_920680 = int(key_920680 in after_keys)
    unexpected = [
        item for item in after_diffs
        if (item.get("ts_code"), item.get("trade_date")) not in float_keys
        and (item.get("ts_code"), item.get("trade_date")) not in ipo_keys
        and (item.get("ts_code"), item.get("trade_date")) != key_920680
    ]
    full_parity = full_after.get("full_tradability_parity") or {}
    price_parity = full_after.get("price_parity") or {}
    frozen = full_after.get("frozen_anomaly") or {}
    pit = full_after.get("pit") or {}
    lifecycle = full_after.get("lifecycle") or {}
    payload = {
        "kind": FLOAT_REMEDIATION_AUDIT_NAME,
        "yuan_to_fen_rule": (
            "Decimal.from_float(price).quantize(Decimal('0.01'), ROUND_HALF_UP) then *100 as int"
        ),
        "representation_trace": representation_trace(),
        "exact_94_replay": {
            "replayed": replay["replayed"],
            "resolved": replay["resolved"],
            "remaining": replay["remaining"],
            "eligibility_changed": replay["eligibility_changed"],
            "rows": replay["rows"],
        },
        "architecture_a_sentinel": architecture_a_sentinel_path(),
        "full_tradability_before": 94,
        "full_tradability_after": full_parity.get("tradability_differences"),
        "price_differences_after": price_parity.get("price_differences"),
        "float_remaining": float_remaining,
        "ipo_sentinel_remaining": ipo_remaining,
        "data_ambiguity_remaining_in_diffs": remaining_920680,
        "unexpected_count": len(unexpected),
        "unexpected_divergences": unexpected[:20],
        "compared_symbol_days": full_after.get("compared_symbol_days"),
        "frozen_anomaly": frozen,
        "lifecycle_invalid_expected": lifecycle.get("lifecycle_invalid_expected"),
        "sample_sha256_before": sample_sha_before,
        "sample_sha256_after": _sha256(sample_path),
        "pit": pit,
        "verdict": full_after.get("verdict"),
        "verdict_reason": full_after.get("verdict_reason"),
        "gate_changed": False,
        "strategy_changed": False,
        "research_boundary": full_after.get("research_boundary"),
        "epsilon_introduced": False,
        "matrix_fully_integerized": False,
    }
    for path, before in preserved.items():
        if path.read_bytes() != before:
            raise RuntimeError(f"preserved artifact overwritten: {path.name}")
    if _sha256(sample_path) != FROZEN_SAMPLE_SHA256:
        raise RuntimeError("sample SHA changed")
    cache.write_audit(FLOAT_REMEDIATION_AUDIT_NAME, payload)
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
    payload = run_float_remediation(client=client, cache=cache)
    print(
        "after", payload["full_tradability_after"],
        "float", payload["float_remaining"],
        "price", payload["price_differences_after"],
        "94", payload["exact_94_replay"]["resolved"],
        payload["verdict"],
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

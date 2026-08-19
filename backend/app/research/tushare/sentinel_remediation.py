"""Phase 2.2.5 sentinel canonical execution remediation audit.

Does not overwrite Phase 2.1/2.2 forensic artifacts or change Gate/strategy.
"""
from __future__ import annotations

import hashlib
import inspect
from datetime import date
from pathlib import Path
from typing import Any

from app.backtest.engine import _matrix_tradability
from app.research.tradability import (
    MarketBar,
    TradabilityContext,
    TradabilityEngine,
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
from app.research.tushare.divergence_forensics import FORENSIC_AUDIT_NAME, load_json
from app.research.tushare.execution_canonical import FOCUS_SENTINEL_KEYS
from app.research.tushare.fetch import TushareFetcher
from app.research.tushare.full_tradability import full_tradability_side
from app.research.tushare.limits import (
    canonical_limit_prices,
    interpret_limit_pair,
    lookup_stk_limit_pair,
    parse_limit_price,
)
from app.research.tushare.mapping import (
    archive_fetch_start,
    daily_to_raw_ohlcv,
    parse_tushare_date,
)
from app.research.tushare.normalize import lifetime_from_stock_basic
from app.research.tushare.pit_validation import FROZEN_STAGE_B_END, FROZEN_STAGE_B_START
from app.research.tushare.stage_c import SAMPLE_C_AUDIT_NAME
from app.research.tushare.stage_c_full import (
    EXECUTION_FULL_AUDIT_NAME,
    FROZEN_SAMPLE_SHA256,
    STAGE_C_FULL_AUDIT_NAME,
    run_stage_c_full_tradability,
)
from app.research.universe import HistoricalUniverse

REMEDIATION_AUDIT_NAME = "sentinel_remediation_C_2017_boundary"
EXECUTION_AFTER_SENTINEL_NAME = "execution_full_tradability_after_sentinel_C_2017_boundary"
STAGE_AFTER_SENTINEL_NAME = "stage_C_2017_boundary_full_tradability_after_sentinel"
PIT_AFTER_NAME = "pit_validation_C_2017_boundary_after_cache_fill"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bar(row: dict[str, Any], *, previous: float | None) -> MarketBar:
    close = parse_limit_price(row.get("raw_close")) or parse_limit_price(row.get("close"))
    open_ = parse_limit_price(row.get("raw_open")) or parse_limit_price(row.get("open")) or close
    high = parse_limit_price(row.get("raw_high")) or parse_limit_price(row.get("high")) or close
    low = parse_limit_price(row.get("raw_low")) or parse_limit_price(row.get("low")) or close
    volume = row.get("volume")
    try:
        volume_n = None if volume is None else float(volume)
    except (TypeError, ValueError):
        volume_n = None
    return MarketBar(
        open=open_, high=high, low=low, close=close, volume=volume_n,
        previous_close=previous, raw_open=open_, raw_high=high, raw_low=low, raw_close=close,
    )


def architecture_a_sentinel_path() -> dict[str, Any]:
    tradability_src = Path(__file__).resolve().parents[1].joinpath("tradability.py").read_text(
        encoding="utf-8",
    )
    stage_c_src = Path(__file__).with_name("stage_c.py").read_text(encoding="utf-8")
    stage_c_full_src = Path(__file__).with_name("stage_c_full.py").read_text(encoding="utf-8")
    limits_src = Path(__file__).with_name("limits.py").read_text(encoding="utf-8")
    matrix_fn = inspect.getsource(_matrix_tradability)
    complete = (
        "lookup_stk_limit_pair" in stage_c_src
        and "lookup_stk_limit_pair" in stage_c_full_src
        and "research_window_calendar" in stage_c_full_src
        and "interpret_limit_pair" in tradability_src
        and "pair.is_sentinel" in tradability_src
        and "unknown_previous_close" in tradability_src
        and "if pair.is_sentinel:" in tradability_src
        and "TUSHARE_99999_99_X_0" in limits_src
        and "config.limit_lookup" in matrix_fn
    )
    return {
        "lookup_invoked": "config.limit_lookup" in matrix_fn,
        "stage_c_uses_pair_lookup": "lookup_stk_limit_pair" in stage_c_src,
        "stage_c_full_uses_frozen_calendar": "research_window_calendar" in stage_c_full_src,
        "engine_uses_interpret_limit_pair": "interpret_limit_pair" in tradability_src,
        "sentinel_skips_previous_close_guard": (
            "if pair.is_sentinel:" in tradability_src
            and "not pair.is_sentinel" in tradability_src
        ),
        "parse_limit_price_still_rejects_ordinary_zero": (
            "number <= 0" in limits_src and "interpret_limit_pair" in limits_src
        ),
        "verdict": (
            "ARCHITECTURE_A_SENTINEL_PATH_COMPLETE" if complete else "ARCHITECTURE_A_PATH_GAP"
        ),
        "complete": complete,
    }


def run_sentinel_remediation(*, client: TushareClient, cache: ResearchCache) -> dict[str, Any]:
    audit_root = cache.root / "audit"
    sample_path = audit_root / f"{SAMPLE_C_AUDIT_NAME}.json"
    pit_path = audit_root / f"{PIT_AFTER_NAME}.json"
    forensic_path = audit_root / f"{FORENSIC_AUDIT_NAME}.json"
    old_exec_path = audit_root / f"{EXECUTION_FULL_AUDIT_NAME}.json"
    old_stage_path = audit_root / f"{STAGE_C_FULL_AUDIT_NAME}.json"
    sample_sha_before = _sha256(sample_path)
    pit_before = pit_path.read_bytes() if pit_path.exists() else None
    forensic_before = forensic_path.read_bytes()
    old_exec_before = old_exec_path.read_bytes()
    old_stage_before = old_stage_path.read_bytes() if old_stage_path.exists() else None
    if sample_sha_before != FROZEN_SAMPLE_SHA256:
        raise RuntimeError("frozen sample SHA changed")

    forensic = load_json(forensic_path)
    cases = list(forensic.get("cases") or [])
    ipo_old = [
        item for item in cases
        if item.get("primary") == "IPO_SPECIAL_SEMANTICS" and item.get("board") == "bj"
    ]
    if len(ipo_old) != 22:
        raise RuntimeError(f"expected 22 BJ IPO forensic rows, found {len(ipo_old)}")

    fetcher = TushareFetcher(client, cache)
    basics = {str(row["ts_code"]): row for row in fetcher.stock_basic().iter_rows(named=True)}
    fetch_start = archive_fetch_start("C", FROZEN_STAGE_B_START)
    lifetimes = [lifetime_from_stock_basic(basics[symbol]) for symbol in basics]
    universe = HistoricalUniverse.from_lifetimes(lifetimes)
    engine = TradabilityEngine(universe, t_plus_one=True, fill_policy="conservative")

    def replay_symbol_day(symbol: str, day: date, *, eligible: bool, st_status: str) -> dict[str, Any]:
        limits = fetcher.stk_limit(symbol, fetch_start, FROZEN_STAGE_B_END)
        daily = fetcher.daily(symbol, fetch_start, FROZEN_STAGE_B_END)
        limit_row: dict[str, Any] = {}
        if limits is not None and not limits.is_empty():
            for item in limits.iter_rows(named=True):
                if parse_tushare_date(item.get("trade_date")) == day:
                    limit_row = item
                    break
        bar_row: dict[str, Any] = {}
        if daily is not None and not daily.is_empty():
            for item in daily_to_raw_ohlcv(daily).iter_rows(named=True):
                if item.get("date") == day:
                    bar_row = item
                    break
        pair = interpret_limit_pair(limit_row.get("up_limit"), limit_row.get("down_limit"))
        lookup_up, lookup_down, lookup_source = lookup_stk_limit_pair(
            limit_row.get("up_limit"), limit_row.get("down_limit"),
        )
        old_canon = canonical_limit_prices(
            actual_up=parse_limit_price(limit_row.get("up_limit")),
            actual_down=parse_limit_price(limit_row.get("down_limit")),
            symbol=symbol, trade_date=day, st_status=st_status,
            pre_close=parse_limit_price(limit_row.get("pre_close")),
        )
        new_canon = canonical_limit_prices(
            actual_up=lookup_up, actual_down=lookup_down,
            symbol=symbol, trade_date=day, st_status=st_status,
            pre_close=None,
        )
        bar = _bar(bar_row, previous=None)
        fill = parse_limit_price(bar_row.get("raw_close"))
        listed = universe.get(symbol, day)
        ctx = TradabilityContext(
            bar=bar, asset_type="stock", fill_price=fill,
            limit_up=lookup_up, limit_down=lookup_down, limit_source=lookup_source,
            eligible=eligible, instrument=listed,
        )
        buy = engine.can_buy(symbol, day, ctx)
        sell = engine.can_sell(symbol, day, ctx)
        ref_buy = full_tradability_side(
            symbol=symbol, trade_date=day, side="buy", bar=bar, fill=fill,
            list_date=None if listed is None else listed.list_date,
            delist_date=None if listed is None else listed.delist_date,
            eligible=eligible, st_status=st_status,
            actual_up=limit_row.get("up_limit"), actual_down=limit_row.get("down_limit"),
            pre_close=limit_row.get("pre_close"),
        )
        halted = False
        if bar.raw_open is not None and bar.raw_high is not None:
            halted = bool(bar_is_halted(bar.raw_open, bar.raw_high))
        return {
            "ts_code": symbol,
            "trade_date": day.isoformat(),
            "raw_stk_limit_up": limit_row.get("up_limit"),
            "raw_stk_limit_down": limit_row.get("down_limit"),
            "raw_stk_limit_pre_close": limit_row.get("pre_close"),
            "detected_kind": pair.kind,
            "semantic": pair.semantic,
            "lookup_source": lookup_source,
            "old_canonical_source": old_canon[2],
            "new_canonical_source": new_canon[2],
            "new_canonical_up": new_canon[0],
            "new_canonical_down": new_canon[1],
            "previous_close_required": not pair.is_sentinel,
            "new_engine_buy_allowed": buy.allowed,
            "new_engine_buy_reason": buy.reason,
            "new_engine_buy_collapsed": "tradable" if buy.allowed else execution_reason(buy, side="buy"),
            "new_engine_sell_allowed": sell.allowed,
            "new_engine_sell_reason": sell.reason,
            "new_engine_limit_source": buy.limit_source,
            "reference_buy_allowed": ref_buy.allowed,
            "reference_buy_reason": ref_buy.reason,
            "reference_limit_source": ref_buy.limit_source,
            "bar_halted": halted,
            "volume": bar.volume,
        }

    ipo_rows: list[dict[str, Any]] = []
    for item in ipo_old:
        symbol = str(item["ts_code"])
        day = date.fromisoformat(str(item["trade_date"]))
        replayed = replay_symbol_day(
            symbol, day, eligible=bool(item.get("gate_eligibility")),
            st_status=str(item.get("st_status") or "normal"),
        )
        replayed["old_engine_buy_reason"] = item.get("true_engine_buy_reason") or item.get("engine_buy_reason")
        replayed["old_engine_buy_allowed"] = item.get("engine_buy_allowed")
        replayed["old_reference_buy_reason"] = item.get("reference_buy_reason")
        replayed["old_reference_buy_allowed"] = item.get("reference_buy_allowed")
        replayed["old_canonical_source_forensic"] = item.get("canonical_source")
        ipo_rows.append(replayed)

    case_920680_old = next(
        item for item in cases
        if item.get("ts_code") == "920680.BJ" and item.get("trade_date") == "2025-12-11"
    )
    replay_920680 = replay_symbol_day(
        "920680.BJ", date(2025, 12, 11),
        eligible=bool(case_920680_old.get("gate_eligibility")),
        st_status=str(case_920680_old.get("st_status") or "normal"),
    )
    replay_920680["old_engine_buy_reason"] = case_920680_old.get("true_engine_buy_reason")
    replay_920680["old_engine_buy_allowed"] = case_920680_old.get("engine_buy_allowed")
    replay_920680["old_reference_buy_reason"] = case_920680_old.get("reference_buy_reason")
    replay_920680["old_reference_sell_reason"] = case_920680_old.get("reference_sell_reason")
    replay_920680["still_data_ambiguous"] = True
    replay_920680["ambiguity"] = (
        "intraday suspend_d remains audit-only; bar is not halted; "
        "price 2.75 vs stk_limit.pre_close 9.52; sentinel 99999.99/0.0 now used as canonical fact"
    )

    delist_rows: list[dict[str, Any]] = []
    for symbol, day in FOCUS_SENTINEL_KEYS:
        replayed = replay_symbol_day(symbol, day, eligible=True, st_status="normal")
        delist_rows.append(replayed)

    print("sentinel_remediation starting full tradability replay", flush=True)
    full_after = run_stage_c_full_tradability(
        client=client,
        cache=cache,
        stage_audit_name=STAGE_AFTER_SENTINEL_NAME,
        execution_audit_name=EXECUTION_AFTER_SENTINEL_NAME,
        extra_preserved=(
            EXECUTION_FULL_AUDIT_NAME,
            STAGE_C_FULL_AUDIT_NAME,
            FORENSIC_AUDIT_NAME,
        ),
    )
    after_diffs = list(full_after.get("remaining_divergence_rows") or [])
    after_keys = {(item.get("ts_code"), item.get("trade_date")) for item in after_diffs}
    old_float = {
        (item.get("ts_code"), item.get("trade_date"))
        for item in cases if item.get("primary") == "FLOAT_REPRESENTATION_ONLY"
    }
    ipo_keys = {(item.get("ts_code"), item.get("trade_date")) for item in ipo_old}
    key_920680 = ("920680.BJ", "2025-12-11")
    float_remaining = sum(1 for key in after_keys if key in old_float)
    ipo_remaining = sum(1 for key in after_keys if key in ipo_keys)
    remaining_920680 = int(key_920680 in after_keys)
    other_remaining = len(after_keys) - float_remaining - ipo_remaining - remaining_920680
    unexpected = [
        item for item in after_diffs
        if (item.get("ts_code"), item.get("trade_date")) not in old_float
        and (item.get("ts_code"), item.get("trade_date")) not in ipo_keys
        and (item.get("ts_code"), item.get("trade_date")) != key_920680
    ]

    ipo_new_engine = {}
    for item in ipo_rows:
        key = "allowed" if item["new_engine_buy_allowed"] else item["new_engine_buy_reason"]
        ipo_new_engine[key] = ipo_new_engine.get(key, 0) + 1
    ipo_old_engine = {}
    for item in ipo_rows:
        key = str(item.get("old_engine_buy_reason") or "unknown")
        ipo_old_engine[key] = ipo_old_engine.get(key, 0) + 1

    payload = {
        "kind": REMEDIATION_AUDIT_NAME,
        "recognized_sentinel_patterns": [
            "TUSHARE_99999_999_X_0_01",
            "TUSHARE_99999_99_X_0",
            "TUSHARE_100000_X_0_01",
            "TUSHARE_999999_999_X_0_01",
        ],
        "ordinary_zero_still_invalid": parse_limit_price(0.0) is None,
        "previous_close_required_for_sentinel": False,
        "bj_ipo": {
            "total": len(ipo_rows),
            "old_engine_reasons": ipo_old_engine,
            "new_engine_reasons": ipo_new_engine,
            "new_source_stk_limit": sum(1 for item in ipo_rows if item["new_canonical_source"] == "stk_limit"),
            "previous_close_still_required": sum(1 for item in ipo_rows if item["previous_close_required"]),
            "remaining_divergence": ipo_remaining,
            "rows": ipo_rows,
        },
        "case_920680": replay_920680,
        "delisting_sentinel": {
            "total": len(delist_rows),
            "source_stk_limit": sum(1 for item in delist_rows if item["new_canonical_source"] == "stk_limit"),
            "kind_preserved": [item["detected_kind"] for item in delist_rows],
            "not_compressed_to_pct": all(
                item["new_canonical_source"] == "stk_limit" and item["detected_kind"] not in {None, "ordinary"}
                for item in delist_rows
            ),
            "rows": delist_rows,
        },
        "architecture_a": architecture_a_sentinel_path(),
        "full_tradability_before": 117,
        "full_tradability_after": full_after.get("full_tradability_parity", {}).get("tradability_differences")
        if isinstance(full_after.get("full_tradability_parity"), dict)
        else full_after.get("remaining_divergence_total"),
        "float_remaining": float_remaining,
        "ipo_sentinel_remaining": ipo_remaining,
        "data_ambiguity_remaining_in_diffs": remaining_920680,
        "other_remaining": other_remaining,
        "unexpected_divergences": unexpected[:20],
        "unexpected_count": len(unexpected),
        "execution_relevant_differences_remaining": (
            ipo_remaining + remaining_920680 + other_remaining
        ),
        "sample_sha256_before": sample_sha_before,
        "sample_sha256_after": _sha256(sample_path),
        "compared_symbol_days": full_after.get("compared_symbol_days"),
        "execution_after_audit": EXECUTION_AFTER_SENTINEL_NAME,
    }
    if isinstance(full_after.get("full_tradability_parity"), dict):
        payload["full_tradability_after"] = full_after["full_tradability_parity"].get("tradability_differences")
    else:
        payload["full_tradability_after"] = int(full_after.get("remaining_divergence_total") or 0)

    if pit_path.exists() and pit_path.read_bytes() != pit_before:
        raise RuntimeError("PIT artifact overwritten")
    if forensic_path.read_bytes() != forensic_before:
        raise RuntimeError("divergence forensic artifact overwritten")
    if old_exec_path.read_bytes() != old_exec_before:
        raise RuntimeError("old execution_full_tradability overwritten")
    if old_stage_before is not None and old_stage_path.read_bytes() != old_stage_before:
        raise RuntimeError("old stage_C full tradability overwritten")
    if _sha256(sample_path) != sample_sha_before:
        raise RuntimeError("sample SHA changed")
    cache.write_audit(REMEDIATION_AUDIT_NAME, payload)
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
    payload = run_sentinel_remediation(client=client, cache=cache)
    print(
        "after", payload["full_tradability_after"],
        "float", payload["float_remaining"],
        "ipo", payload["ipo_sentinel_remaining"],
        "920680", payload["data_ambiguity_remaining_in_diffs"],
        payload["architecture_a"]["verdict"],
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

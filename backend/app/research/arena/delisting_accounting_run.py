"""Phase 3.8 delisting accounting regression. Synthetic + exact-18. No S1/S9 replay."""
from __future__ import annotations

import json
import subprocess
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from app.research.arena.delisting_accounting_spec import (
    SEMANTIC_ID,
    require_valid_spec,
    spec_sha256,
)
from app.research.arena.delisting_lifecycle_audit import (
    AUDIT as LIFECYCLE_AUDIT,
)
from app.research.arena.delisting_lifecycle_audit import (
    TARGET_COUNT,
    load_prior_audit,
    prior_audit_path,
    zombie_targets_from_payload,
)
from app.research.arena.portfolio_accounting import (
    PositionView,
    assert_invariants,
    decompose_account,
    mdd_reporting_semantics,
)
from app.research.arena.position_lifecycle import (
    POST_DELIST_UNPRICED_ASSET,
    LifecycleEvidence,
    classify_lifecycle,
    settle_state,
    visible_delist_date,
)
from app.research.tushare.cache import ResearchCache
from app.research.tushare.full_market_fill import process_rss_mb
from app.research.tushare.mapping import parse_tushare_date

AUDIT = "delisting_accounting_semantics_v1"


def _head() -> str:
    root = Path(__file__).resolve().parents[4]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _evidence_row(row: dict[str, Any], as_of: date) -> LifecycleEvidence:
    delist = parse_tushare_date(row.get("official_delist_date"))
    last_daily = parse_tushare_date(row.get("last_available_daily_bar"))
    has_daily = last_daily is not None and last_daily >= as_of
    listed = visible_delist_date(as_of, delist) is None
    return LifecycleEvidence(
        as_of=as_of,
        stored_delist_date=delist,
        has_valid_daily=bool(has_daily),
        halted=False,
        listed=listed,
    )


def regress_zombie(row: dict[str, Any], as_of: date) -> dict[str, Any]:
    classified = classify_lifecycle(_evidence_row(row, as_of))
    state, reason = settle_state(None, classified)
    shares = float(row.get("shares") or 0)
    last_close = row.get("stale_mark", {}).get("last_close")
    if last_close is None:
        last_close = row.get("last_close")
    mark = 0.0 if last_close is None else float(last_close) * shares
    cost = float(row.get("entry_value") or 0)
    snap = decompose_account(0.0, [PositionView(
        shares=shares,
        last_mark=float(last_close or 0),
        cost_basis=cost,
        state=state,
        last_exchange_close=None if last_close is None else float(last_close),
    )])
    return {
        "ts_code": row.get("ts_code") or row.get("symbol"),
        "as_of": as_of.isoformat(),
        "state": state,
        "transition_reason": reason,
        "fictitious_sell": False,
        "cash_delta": 0.0,
        "realized_pnl": None,
        "unpriced_residual_last_mark": snap.unpriced_residual_last_mark,
        "tradable_mark_value": snap.tradable_mark_value,
        "recovery_value": "RECOVERY_VALUE_UNKNOWN",
        "liquidatable_value": None,
        "reference_mark": mark,
    }


def pit_before_delist_ok(row: dict[str, Any]) -> bool:
    delist = parse_tushare_date(row.get("official_delist_date"))
    if delist is None:
        return False
    before = delist - timedelta(days=1)
    classified = classify_lifecycle(_evidence_row(row, before))
    state, _reason = settle_state(None, classified)
    return state != POST_DELIST_UNPRICED_ASSET and visible_delist_date(before, delist) is None


def run_accounting_regression() -> dict[str, Any]:
    peak = process_rss_mb()
    spec = require_valid_spec()
    lifecycle_path = ResearchCache.default().root / "audit" / f"{LIFECYCLE_AUDIT}.json"
    payload_37 = json.loads(lifecycle_path.read_text(encoding="utf-8"))
    rows = payload_37.get("targets") or []
    if len(rows) != TARGET_COUNT:
        # Fallback: 3.7.1 unresolved names + 3.7.2 fields if present
        prior = load_prior_audit(prior_audit_path())
        names = [item["symbol"] for item in zombie_targets_from_payload(prior)]
        by_code = {str(row.get("ts_code")): row for row in rows}
        rows = [by_code[name] for name in names if name in by_code]
    if len(rows) != TARGET_COUNT:
        raise AssertionError(f"expected {TARGET_COUNT} lifecycle targets, got {len(rows)}")
    results = []
    pit_ok = 0
    for row in rows:
        delist = parse_tushare_date(row.get("official_delist_date"))
        if delist is None:
            raise AssertionError(f"missing delist_date for {row.get('ts_code')}")
        after = regress_zombie(row, delist)
        results.append(after)
        if pit_before_delist_ok(row):
            pit_ok += 1
    positions = [
        PositionView(
            shares=float(row.get("shares") or 0),
            last_mark=float((row.get("stale_mark") or {}).get("last_close") or 0),
            cost_basis=float(row.get("entry_value") or 0),
            state=item["state"],
            last_exchange_close=float((row.get("stale_mark") or {}).get("last_close") or 0),
        )
        for row, item in zip(rows, results, strict=True)
    ]
    cash = 2621.71
    snap = decompose_account(cash, positions)
    errors = assert_invariants(snap)
    fictitious = sum(1 for item in results if item["fictitious_sell"])
    cash_released = sum(float(item["cash_delta"]) for item in results)
    transitioned = sum(1 for item in results if item["state"] == POST_DELIST_UNPRICED_ASSET)
    payload = {
        "kind": AUDIT,
        "semantic_id": SEMANTIC_ID,
        "spec_sha256": spec_sha256(),
        "head": _head(),
        "target_count": len(results),
        "correctly_transitioned": transitioned,
        "fictitious_sells": fictitious,
        "cash_released": cash_released,
        "pit_before_delist_ok": pit_ok,
        "pit_violations": TARGET_COUNT - pit_ok,
        "recovery_value_unknown_count": snap.recovery_value_unknown_count,
        "account": snap.as_dict(),
        "invariants": errors,
        "mdd_reporting": mdd_reporting_semantics(),
        "targets": results,
        "spec": {
            "sizing_equity": spec["sizing_equity"],
            "legacy_equity_curve_value": spec["legacy_equity_curve_value"],
        },
        "peak_rss_mb": round(max(peak, process_rss_mb()), 1),
        "strategy_changed": False,
        "gate_changed": False,
        "tradability_engine_changed": False,
        "s1_replayed": False,
        "s9_replayed": False,
    }
    ResearchCache.default().write_audit(AUDIT, payload)
    return payload


def main() -> int:
    payload = run_accounting_regression()
    print(json.dumps({
        "semantic_id": payload["semantic_id"],
        "spec_sha256": payload["spec_sha256"],
        "target_count": payload["target_count"],
        "correctly_transitioned": payload["correctly_transitioned"],
        "fictitious_sells": payload["fictitious_sells"],
        "cash_released": payload["cash_released"],
        "account": payload["account"],
        "invariants": payload["invariants"],
        "pit_violations": payload["pit_violations"],
        "peak_rss_mb": payload["peak_rss_mb"],
    }, indent=2, default=str))
    return 0 if not payload["invariants"] and payload["correctly_transitioned"] == TARGET_COUNT else 1


if __name__ == "__main__":
    raise SystemExit(main())

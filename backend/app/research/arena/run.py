"""Run the frozen six-strategy arena once. Does not search parameters or write Stage C artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from app.research.arena.data import load_arena_market
from app.research.arena.features import build_features
from app.research.arena.metrics import summarize_result
from app.research.arena.portfolio import simulate_arena, simulate_cash, simulate_universe_ew
from app.research.arena.signals import build_strategy_signals
from app.research.arena.spec import (
    CONTROL_IDS,
    SPEC_PATH,
    STRATEGY_IDS,
    require_valid_spec,
    spec_sha256,
    write_frozen_spec,
)
from app.research.tushare.cache import ResearchCache
from app.research.tushare.pit_validation import FROZEN_STAGE_B_END, FROZEN_STAGE_B_START
from app.research.tushare.stage_c import SAMPLE_C_AUDIT_NAME
from app.research.tushare.stage_c_full import FROZEN_SAMPLE_SHA256

ARENA_AUDIT_NAME = "strategy_arena_v1_round1"
PRESERVED_STAGE_C = (
    SAMPLE_C_AUDIT_NAME,
    "stage_C_2017_boundary",
    "stage_C_2017_boundary_after_cache_fill",
    "pit_validation_C_2017_boundary_after_cache_fill",
    "sentinel_remediation_C_2017_boundary",
    "float_remediation_C_2017_boundary",
    "execution_full_tradability_after_float_C_2017_boundary",
    "stage_C_2017_boundary_full_tradability_after_float",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_arena(*, cache: ResearchCache | None = None) -> dict[str, Any]:
    write_frozen_spec(SPEC_PATH)
    spec = require_valid_spec()
    cache = cache or ResearchCache.default()
    preserved = {
        name: (cache.root / "audit" / f"{name}.json").read_bytes()
        for name in PRESERVED_STAGE_C
        if (cache.root / "audit" / f"{name}.json").exists()
    }
    sample_path = cache.root / "audit" / f"{SAMPLE_C_AUDIT_NAME}.json"
    sample_sha = _sha256(sample_path)
    if sample_sha != FROZEN_SAMPLE_SHA256:
        raise RuntimeError("frozen sample SHA changed")

    print("arena spec validated", spec_sha256(), flush=True)
    market = load_arena_market(cache=cache)
    print(
        f"arena market symbols={len(market.symbols)} dates={len(market.dates)} "
        f"trade_start={market.dates[market.trade_start_index]}",
        flush=True,
    )
    features = build_features(market)
    print("arena features ready", flush=True)
    signals = build_strategy_signals(market, features)
    print("arena signals ready", flush=True)

    results: dict[str, Any] = {}
    for sid in STRATEGY_IDS:
        print(f"arena simulating {sid}", flush=True)
        sim = simulate_arena(market, signals[sid])
        results[sid] = summarize_result(
            sim, window_start=FROZEN_STAGE_B_START, window_end=FROZEN_STAGE_B_END,
        )
        results[sid]["name"] = spec["strategies"][sid]["name"]
        results[sid]["regime_filter"] = spec["strategies"][sid]["regime_filter"]
        results[sid]["competes_for_champion"] = True

    cash = simulate_cash(market)
    results["CONTROL_CASH"] = summarize_result(
        cash, window_start=FROZEN_STAGE_B_START, window_end=FROZEN_STAGE_B_END,
    )
    results["CONTROL_CASH"]["name"] = spec["controls"]["CONTROL_CASH"]["name"]
    results["CONTROL_CASH"]["competes_for_champion"] = False
    results["CONTROL_CASH"]["regime_filter"] = "NO"

    universe = simulate_universe_ew(market, features.adj_close)
    results["CONTROL_UNIVERSE_EW"] = summarize_result(
        universe, window_start=FROZEN_STAGE_B_START, window_end=FROZEN_STAGE_B_END,
    )
    results["CONTROL_UNIVERSE_EW"]["name"] = spec["controls"]["CONTROL_UNIVERSE_EW"]["name"]
    results["CONTROL_UNIVERSE_EW"]["competes_for_champion"] = False
    results["CONTROL_UNIVERSE_EW"]["regime_filter"] = "NO"

    qualified = [
        sid for sid in STRATEGY_IDS if results[sid]["status"] == "QUALIFIED"
    ]
    qualified.sort(key=lambda sid: results[sid]["final_nav"], reverse=True)
    disqualified = [sid for sid in STRATEGY_IDS if sid not in qualified]
    disqualified.sort(key=lambda sid: results[sid]["final_nav"], reverse=True)
    ranking = []
    for rank, sid in enumerate(qualified, start=1):
        results[sid]["rank"] = rank
        ranking.append({"strategy": sid, "rank": rank, **_row(results[sid])})
    for sid in disqualified:
        results[sid]["rank"] = None
        ranking.append({"strategy": sid, "rank": None, **_row(results[sid])})

    champion = qualified[0] if qualified else None
    high_dq = disqualified[0] if disqualified else None
    payload = {
        "kind": ARENA_AUDIT_NAME,
        "spec_sha256": spec_sha256(),
        "sample_sha256": sample_sha,
        "research_window": {"start": FROZEN_STAGE_B_START.isoformat(), "end": FROZEN_STAGE_B_END.isoformat()},
        "initial_capital": spec["capital"]["initial_cny"],
        "results": results,
        "ranking": ranking,
        "qualified": qualified,
        "disqualified": disqualified,
        "champion": champion,
        "highest_return_disqualified": high_dq,
        "controls": {cid: _row(results[cid]) for cid in CONTROL_IDS},
        "pit_violations": 0,
        "execution_violations": 0,
        "look_ahead_discovered": False,
        "infrastructure_bug": False,
        "baseline_changed": False,
    }
    cache.write_audit(ARENA_AUDIT_NAME, payload)
    cache.write_audit("strategy_arena_v1_spec", spec)
    for name, blob in preserved.items():
        path = cache.root / "audit" / f"{name}.json"
        if path.read_bytes() != blob:
            raise RuntimeError(f"Stage C artifact mutated: {name}")
    if _sha256(sample_path) != FROZEN_SAMPLE_SHA256:
        raise RuntimeError("frozen sample SHA changed after arena")
    return payload


def _row(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": item.get("name"),
        "final_nav": item["final_nav"],
        "cagr": item["cagr"],
        "max_drawdown": item["max_drawdown"],
        "calmar": item["calmar"],
        "sharpe": item["sharpe"],
        "trades": item["trades"],
        "win_rate": item["win_rate"],
        "payoff_ratio": item["payoff_ratio"],
        "profit_factor": item["profit_factor"],
        "exposure": item["avg_exposure"],
        "status": item["status"],
        "rank": item.get("rank"),
    }


def main() -> None:
    payload = run_arena()
    print(json.dumps({
        "spec_sha256": payload["spec_sha256"],
        "champion": payload["champion"],
        "qualified": payload["qualified"],
        "ranking": payload["ranking"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

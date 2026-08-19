"""Independent interior-cutoff PIT validation.

Does not change the Stage B window, Gate, strategy, or research boundary.
Stage B remains NOT_TESTED at end==adj_horizon; this module tests leakage
inside the frozen 2017-01-01 → 2026-08-18 window.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from app.market_time import cn_today
from app.research.pit import DataView
from app.research.tushare.audit import _closes, pit_poison_test
from app.research.tushare.cache import ResearchCache
from app.research.tushare.client import TushareClient
from app.research.tushare.fetch import TushareFetcher
from app.research.tushare.mapping import (
    RESEARCH_START_DATE,
    UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START,
    adj_factor_events,
    daily_to_raw_ohlcv,
    parse_tushare_date,
)

# Frozen Phase 2.1.10 Stage B window. Independent PIT must not move these.
FROZEN_STAGE_B_START = RESEARCH_START_DATE
FROZEN_STAGE_B_END = date(2026, 8, 18)
PIT_AUDIT_NAME = "pit_validation_2017_boundary"
PIT_SUMMARY_NAME = "stage_B_2017_boundary_validation_summary"
STAGE_B_AUDIT_NAME = "stage_B_2017_boundary"
SAMPLE_B_AUDIT_NAME = "sample_B_2017_boundary"
DEFAULT_CUTOFF_COUNT = 3
MIN_HISTORY_SESSIONS = 240
MIN_FUTURE_SESSIONS = 120


@dataclass(frozen=True)
class CutoffChoice:
    cutoff: date
    reason: str
    poison_symbols: tuple[str, ...]
    symbols_searched: int
    history_sessions: int
    future_sessions: int
    tercile: str


def independent_pit_verdict(
    *,
    tested: int,
    mismatch_count: int,
    poison_visible: bool,
) -> str:
    """PASS only when a real future-factor poison case was tested and prices stayed stable."""
    if tested <= 0:
        return "NOT_TESTED"
    if mismatch_count > 0:
        return "FAIL"
    if not poison_visible:
        return "FAIL"
    return "PASS"


def poison_symbols_after(
    events: pl.DataFrame,
    *,
    cutoff: date,
    horizon: date,
    symbols: list[str] | None = None,
) -> list[str]:
    """Symbols with a real adj_factor change strictly after cutoff, on or before horizon."""
    if events is None or events.is_empty() or "trade_date" not in events.columns:
        return []
    wanted = None if symbols is None else set(symbols)
    found: set[str] = set()
    for row in events.iter_rows(named=True):
        symbol = str(row.get("symbol") or "")
        day = parse_tushare_date(row.get("trade_date"))
        if not symbol or day is None:
            continue
        if wanted is not None and symbol not in wanted:
            continue
        if cutoff < day <= horizon:
            found.add(symbol)
    return sorted(found)


def select_interior_cutoffs(
    events: pl.DataFrame,
    trading_days: list[date],
    *,
    window_start: date,
    window_end: date,
    symbols: list[str] | None = None,
    n: int = DEFAULT_CUTOFF_COUNT,
    min_history: int = MIN_HISTORY_SESSIONS,
    min_future: int = MIN_FUTURE_SESSIONS,
) -> list[CutoffChoice]:
    """Pick n interior sessions that actually have future factor changes after them."""
    sessions = [day for day in trading_days if window_start <= day <= window_end]
    if len(sessions) <= min_history + min_future + n:
        interior = sessions[1:-1] if len(sessions) > 2 else sessions
    else:
        interior = sessions[min_history: len(sessions) - min_future]
    scored: list[tuple[int, date, list[str], int, int]] = []
    for cutoff in interior:
        history = sum(1 for day in sessions if day <= cutoff)
        future = sum(1 for day in sessions if day > cutoff)
        poison = poison_symbols_after(
            events, cutoff=cutoff, horizon=window_end, symbols=symbols,
        )
        if not poison:
            continue
        scored.append((len(poison), cutoff, poison, history, future))
    if not scored:
        return []
    scored.sort(key=lambda item: item[1])
    labels = ("early", "mid", "late")
    chosen: list[CutoffChoice] = []
    buckets = _split_terciles(scored, n)
    for index, bucket in enumerate(buckets):
        if not bucket:
            continue
        poison_n, cutoff, poison, history, future = max(
            bucket, key=lambda item: (item[0], item[3]),
        )
        tercile = labels[index] if index < len(labels) else f"bucket_{index + 1}"
        reason = (
            f"{tercile}-window interior session with {poison_n} sample symbols whose "
            f"adj_factor changes after {cutoff.isoformat()} and on or before "
            f"{window_end.isoformat()}; {history} sessions of history before/on cutoff "
            f"and {future} sessions after. Chosen from observed factor events, not a "
            f"fixed calendar year."
        )
        chosen.append(CutoffChoice(
            cutoff=cutoff,
            reason=reason,
            poison_symbols=tuple(poison),
            symbols_searched=len(symbols or []),
            history_sessions=history,
            future_sessions=future,
            tercile=tercile,
        ))
    chosen.sort(key=lambda item: item.cutoff)
    return chosen


def aggregate_cutoff_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine per-cutoff pit_poison_test payloads. One FAIL fails the suite."""
    pairs: list[dict[str, str]] = []
    mismatches: list[dict[str, str]] = []
    poison_visible = False
    any_fail = False
    tested_total = 0
    for item in results:
        cutoff = str(item.get("cutoff") or "")
        tested_total += int(item.get("tested") or 0)
        if item.get("verdict") == "FAIL" or item.get("mismatches"):
            any_fail = True
        if item.get("poison_visible"):
            poison_visible = True
        for symbol in item.get("tested_symbols") or []:
            pairs.append({"symbol": str(symbol), "cutoff": cutoff})
        for symbol in item.get("mismatches") or []:
            mismatches.append({"symbol": str(symbol), "cutoff": cutoff})
    verdict = independent_pit_verdict(
        tested=tested_total,
        mismatch_count=len(mismatches),
        poison_visible=poison_visible,
    )
    if any_fail and verdict == "PASS":
        verdict = "FAIL"
    if tested_total <= 0:
        verdict = "NOT_TESTED"
    return {
        "verdict": verdict,
        "tested": tested_total,
        "tested_symbol_cutoff_pairs": pairs,
        "mismatches": mismatches,
        "poison_visible": poison_visible,
        "pass": verdict == "PASS",
        "cutoff_count": len(results),
    }


def run_independent_pit_validation(
    *,
    client: TushareClient,
    cache: ResearchCache,
    sample_path: Path | None = None,
    stage_b_path: Path | None = None,
    audit_name: str = PIT_AUDIT_NAME,
    summary_name: str | None = PIT_SUMMARY_NAME,
) -> dict[str, Any]:
    """Validate PIT on frozen Stage B data. Never writes stage_B_2017_boundary.json."""
    stage_b_path = stage_b_path or (cache.root / "audit" / f"{STAGE_B_AUDIT_NAME}.json")
    sample_path = sample_path or (cache.root / "audit" / f"{SAMPLE_B_AUDIT_NAME}.json")
    stage_b = _load_json(stage_b_path)
    _assert_frozen_window(stage_b)
    symbols = _sample_symbols(sample_path)
    fetcher = TushareFetcher(client, cache)
    cal = fetcher.trade_cal(
        UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START, cn_today(), "SSE",
    )
    window_days = [day for day in cal if FROZEN_STAGE_B_START <= day <= FROZEN_STAGE_B_END]
    if not window_days:
        raise RuntimeError("trade_cal produced no sessions in the frozen Stage B window")
    ohlcv, events, missing_adj, missing_daily = _load_sample_frames(
        fetcher, symbols, FROZEN_STAGE_B_END,
    )
    choices = select_interior_cutoffs(
        events,
        window_days,
        window_start=FROZEN_STAGE_B_START,
        window_end=FROZEN_STAGE_B_END,
        symbols=symbols,
    )
    cutoff_reports: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    for choice in choices:
        tested_symbols = list(choice.poison_symbols)
        result = pit_poison_test(
            ohlcv,
            events,
            symbols=tested_symbols,
            cutoff=choice.cutoff,
            later=FROZEN_STAGE_B_END,
        )
        result["tested_symbols"] = tested_symbols
        result["symbols_searched"] = choice.symbols_searched or len(symbols)
        result["poison_symbols_found"] = list(choice.poison_symbols)
        result["selection_reason"] = choice.reason
        result["tercile"] = choice.tercile
        result["history_sessions"] = choice.history_sessions
        result["future_sessions"] = choice.future_sessions
        cutoff_reports.append(result)
        if result.get("mismatches"):
            examples.extend(
                _mismatch_examples(
                    ohlcv, events, result["mismatches"], choice.cutoff, FROZEN_STAGE_B_END,
                )
            )
    aggregated = aggregate_cutoff_results(cutoff_reports)
    leakage = aggregated["verdict"] == "FAIL" and bool(aggregated["mismatches"])
    payload = {
        "kind": "independent_interior_cutoff_pit",
        "formal_research_start": FROZEN_STAGE_B_START.isoformat(),
        "stage_b_window": {
            "start": FROZEN_STAGE_B_START.isoformat(),
            "end": FROZEN_STAGE_B_END.isoformat(),
            "unchanged": True,
        },
        "horizon": FROZEN_STAGE_B_END.isoformat(),
        "sample_path": str(sample_path),
        "stage_b_audit_path": str(stage_b_path),
        "pit_audit_name": audit_name,
        "symbols_searched": symbols,
        "symbols_searched_count": len(symbols),
        "missing_adj_factor_symbols": missing_adj,
        "missing_daily_symbols": missing_daily,
        "cutoffs": [item.cutoff.isoformat() for item in choices],
        "cutoff_selection": [
            {
                "cutoff": item.cutoff.isoformat(),
                "tercile": item.tercile,
                "reason": item.reason,
                "poison_symbols": list(item.poison_symbols),
                "poison_count": len(item.poison_symbols),
                "history_sessions": item.history_sessions,
                "future_sessions": item.future_sessions,
            }
            for item in choices
        ],
        "per_cutoff": cutoff_reports,
        "mismatch_examples": examples,
        "future_information_leakage": leakage,
        "stage_b_not_promoted_to_pass": True,
        **aggregated,
    }
    written = cache.write_audit(audit_name, payload)
    if summary_name:
        summary = _validation_summary(stage_b, payload, written)
        cache.write_audit(summary_name, summary)
    if stage_b_path.exists():
        after = json.loads(stage_b_path.read_text(encoding="utf-8"))
        if after.get("start") != "2017-01-01" or after.get("end") != "2026-08-18":
            raise RuntimeError("independent PIT mutated the Stage B window")
    return payload


def _split_terciles(
    scored: list[tuple[int, date, list[str], int, int]],
    n: int,
) -> list[list[tuple[int, date, list[str], int, int]]]:
    if n <= 1 or len(scored) <= n:
        return [[item] for item in scored[:n]] if scored else []
    size = len(scored)
    buckets: list[list[tuple[int, date, list[str], int, int]]] = []
    for index in range(n):
        start = (index * size) // n
        end = ((index + 1) * size) // n
        buckets.append(scored[start:end])
    return buckets


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_frozen_window(stage_b: dict[str, Any]) -> None:
    if not stage_b:
        return
    if stage_b.get("start") != FROZEN_STAGE_B_START.isoformat():
        raise RuntimeError("Stage B start is not the frozen research start")
    if stage_b.get("end") != FROZEN_STAGE_B_END.isoformat():
        raise RuntimeError("Stage B end is not the frozen 2026-08-18 window")


def _sample_symbols(sample_path: Path) -> list[str]:
    payload = _load_json(sample_path)
    members = payload.get("members") or []
    symbols = [str(item["symbol"]) for item in members if item.get("symbol")]
    if not symbols:
        raise RuntimeError(f"Stage B sample missing at {sample_path}")
    return symbols


def _load_sample_frames(
    fetcher: TushareFetcher,
    symbols: list[str],
    end: date,
) -> tuple[pl.DataFrame, pl.DataFrame, list[str], list[str]]:
    fetch_start = UNSUPPORTED_LIMITED_HISTORICAL_ZONE_START
    ohlcv_frames: list[pl.DataFrame] = []
    event_frames: list[pl.DataFrame] = []
    missing_adj: list[str] = []
    missing_daily: list[str] = []
    for symbol in symbols:
        daily = fetcher.daily(symbol, fetch_start, end)
        adj = fetcher.adj_factor(symbol, fetch_start, end)
        if daily is None or daily.is_empty():
            missing_daily.append(symbol)
        else:
            ohlcv_frames.append(daily_to_raw_ohlcv(daily))
        if adj is None or adj.is_empty():
            missing_adj.append(symbol)
            continue
        events = adj_factor_events(adj)
        if not events.is_empty():
            event_frames.append(events)
    ohlcv = pl.concat(ohlcv_frames, how="vertical_relaxed") if ohlcv_frames else pl.DataFrame()
    events = pl.concat(event_frames, how="vertical_relaxed") if event_frames else pl.DataFrame()
    return ohlcv, events, missing_adj, missing_daily


def _mismatch_examples(
    ohlcv: pl.DataFrame,
    events: pl.DataFrame,
    symbols: list[str],
    cutoff: date,
    horizon: date,
    *,
    limit: int = 3,
) -> list[dict[str, Any]]:
    early_view = DataView.from_frames(ohlcv, events).as_of(cutoff)
    late_view = DataView.from_frames(ohlcv, events).as_of(horizon)
    out: list[dict[str, Any]] = []
    for symbol in symbols[:limit]:
        early = _closes(early_view.adjusted_ohlcv(symbol=symbol, end=cutoff))
        late = _closes(late_view.adjusted_ohlcv(symbol=symbol, end=cutoff))
        diffs = [
            {
                "date": day.isoformat(),
                "as_of_close": as_of,
                "full_horizon_close": full,
            }
            for (day, as_of), (_day, full) in zip(early, late, strict=False)
            if as_of != full
        ]
        out.append({
            "symbol": symbol,
            "cutoff": cutoff.isoformat(),
            "diff_count": len(diffs),
            "diffs": diffs[:8],
        })
    return out


def _validation_summary(
    stage_b: dict[str, Any],
    pit: dict[str, Any],
    pit_path: Path,
) -> dict[str, Any]:
    limits = stage_b.get("limit_classification") or {}
    return {
        "kind": "stage_b_validation_summary_not_a_promotion",
        "stage_b_audit": STAGE_B_AUDIT_NAME,
        "stage_b_verdict": stage_b.get("verdict") or "UNKNOWN",
        "stage_b_not_promoted_to_pass": True,
        "independent_pit_verdict": pit.get("verdict"),
        "independent_pit_pass": pit.get("pass"),
        "stage_b_window": {
            "start": stage_b.get("start") or FROZEN_STAGE_B_START.isoformat(),
            "end": stage_b.get("end") or FROZEN_STAGE_B_END.isoformat(),
        },
        "remaining_blockers": [
            {
                "code": "ACTIONABLE_LIMIT_MISMATCH",
                "count": stage_b.get("actionable_rule_mismatch"),
                "detail": limits.get("ST_STATUS_CONFLICT"),
            },
            {
                "code": "UNRESOLVED_LIMIT_MISMATCH",
                "count": stage_b.get("unresolved_limit"),
                "detail": limits.get("UNKNOWN_RULE"),
            },
            {
                "code": "FROZEN_ST_EMPTY_DAY_ANOMALY",
                "count": (stage_b.get("reason_counts") or {}).get("UNKNOWN_ST_STATUS"),
            },
            {
                "code": "MISSING_NOT_IN_SUSPEND",
                "count": (stage_b.get("suspension") or {}).get("missing_not_in_suspend"),
            },
        ],
        "pit_audit_path": str(pit_path),
        "note": (
            "Independent PIT PASS/FAIL does not change the Stage B coverage verdict. "
            "Stage B stays blocked by limits, frozen ST anomalies, and missing bars."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    del argv
    from app.research.tushare.client import TokenMissingError, TushareRequestError, require_token

    cache = ResearchCache.default()
    try:
        require_token()
        client = TushareClient()
    except TokenMissingError:
        def deny(_payload: dict) -> dict:
            raise TushareRequestError("cache-only: live API denied")

        client = TushareClient(transport=deny, min_interval=0, max_attempts=1)
    payload = run_independent_pit_validation(client=client, cache=cache)
    print(payload.get("verdict"), payload.get("tested"), payload.get("cutoffs"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

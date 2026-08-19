"""Limit-blocker forensics for Stage B. Does not change rules, Gate, or canonical prices."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from app.market_time import cn_today
from app.price_limits import resolve_limit_regime
from app.research.tushare.cache import ResearchCache
from app.research.tushare.client import TushareClient
from app.research.tushare.empty_days import FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
from app.research.tushare.fetch import TushareFetcher
from app.research.tushare.limits import (
    ST_STATUS_CONFLICT,
    UNKNOWN_RULE,
    classify_limit_row,
    infer_limit_pct,
    parse_limit_price,
)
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
    build_snapshots,
    expected_days,
    lifetime_from_stock_basic,
    listed_vs_delisted,
)
from app.research.tushare.pit_validation import (
    FROZEN_STAGE_B_END,
    FROZEN_STAGE_B_START,
    PIT_AUDIT_NAME,
    SAMPLE_B_AUDIT_NAME,
    STAGE_B_AUDIT_NAME,
)

FORENSIC_AUDIT_NAME = "limit_forensics_2017_boundary"
BLOCKER_CLASSES = frozenset({ST_STATUS_CONFLICT, UNKNOWN_RULE})
ROOT_CAUSES = (
    "STOCK_ST_VS_LIMIT_CONFLICT",
    "ST_EFFECTIVE_DATE_BOUNDARY",
    "BOARD_REGIME_INTERACTION",
    "PRICE_LIMIT_INFERENCE_AMBIGUOUS",
    "TUSHARE_SOURCE_INCONSISTENCY",
    "OUR_RULE_OR_MAPPING_BUG",
    "OTHER",
)


def load_blocker_rows_from_audit(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = payload.get("limit_mismatches") or []
    return [
        row for row in rows
        if str(row.get("classification") or "") in BLOCKER_CLASSES
    ]


def _status_family(status: str) -> str:
    if status in {"ST", "*ST", "risk_warning"}:
        return "RW"
    if status in {"unknown", "not_in_expected", ""}:
        return status or "unknown"
    return "normal"


def attribute_st_conflict(
    *,
    st_status: str,
    inferred: float | None,
    regime_st_depends: bool,
    st_known: bool,
    canonical_source: str,
    status_transition_nearby: bool,
    inferred_unique: bool,
    frozen_empty_anomaly_day: bool = False,
    neighbor_risk_warning: bool = False,
) -> tuple[str, str, list[str]]:
    """Primary root cause plus supporting labels. Does not reclassify the mismatch."""
    supporting = ["STOCK_ST_VS_LIMIT_CONFLICT"]
    if not inferred_unique:
        return (
            "PRICE_LIMIT_INFERENCE_AMBIGUOUS",
            "actual band is not uniquely 5/10/20/30% within inference tolerance",
            [*supporting, "PRICE_LIMIT_INFERENCE_AMBIGUOUS"],
        )
    if not regime_st_depends:
        return (
            "BOARD_REGIME_INTERACTION",
            "board regime does not distinguish ST vs normal percentages on this date",
            [*supporting, "BOARD_REGIME_INTERACTION"],
        )
    if st_status == "unknown" and inferred == 0.05 and neighbor_risk_warning:
        if frozen_empty_anomaly_day:
            return (
                "OTHER",
                (
                    "frozen stock_st empty-day anomaly: PIT ST is UNKNOWN by design, "
                    "neighbors are still ST/*ST, and stk_limit is a 5% band; "
                    "limit validation treats unknown as non-ST 10%"
                ),
                [*supporting, "TUSHARE_SOURCE_INCONSISTENCY", "OTHER"],
            )
        return (
            "TUSHARE_SOURCE_INCONSISTENCY",
            "stock_st is UNKNOWN on D while neighbors are ST and stk_limit looks like 5%",
            [*supporting, "TUSHARE_SOURCE_INCONSISTENCY"],
        )
    if status_transition_nearby:
        return (
            "ST_EFFECTIVE_DATE_BOUNDARY",
            "risk-warning vs normal family changes within D-2..D+2 trading days",
            [*supporting, "ST_EFFECTIVE_DATE_BOUNDARY"],
        )
    if st_known and canonical_source == "stk_limit" and inferred is not None:
        direction = (
            "stock_st=ST but stk_limit looks like normal 10%"
            if st_status in {"ST", "*ST", "risk_warning"}
            else "stock_st=normal but stk_limit looks like ST 5%"
        )
        return (
            "TUSHARE_SOURCE_INCONSISTENCY",
            f"both stock_st and stk_limit are complete PIT facts and disagree: {direction}",
            [*supporting, "TUSHARE_SOURCE_INCONSISTENCY"],
        )
    return (
        "STOCK_ST_VS_LIMIT_CONFLICT",
        "ST status used by the rule and the actual stk_limit band disagree",
        supporting,
    )


def classify_unknown_rule_kind(
    *,
    inferred: float | None,
    actual_up: float | None,
    actual_down: float | None,
    pre_close: float | None,
    near_ipo: bool,
    suspend_nearby: bool,
) -> tuple[str, str]:
    if actual_up is not None and actual_up >= 1000:
        return (
            "special_treatment",
            f"stk_limit sentinel up_limit={actual_up} is not a traded 5/10/20/30% band "
            "(delisting/last-session no-limit convention)",
        )
    if near_ipo:
        return "ipo_listing_special_rule", "within IPO calendar window but classified UNKNOWN_RULE"
    if suspend_nearby:
        return "relisting_resumption", "suspend_d nearby; actual band is not a known 5/10/20/30%"
    if actual_up is None or actual_down is None or pre_close is None or pre_close <= 0:
        return "bad_upstream_data", "stk_limit/pre_close incomplete so % cannot be inferred"
    if inferred is None:
        raw_up = actual_up / pre_close - 1.0
        return (
            "genuinely_unresolved",
            f"inferred band is not in {{5,10,20,30}}%; actual_up/pre_close-1={raw_up:.6f}",
        )
    return "genuinely_unresolved", "classified UNKNOWN_RULE with a known inferred band"


def session_neighbors(sessions: list[date], day: date, span: int = 2) -> dict[str, date | None]:
    """Trading-day D-2..D+2. Does not fill missing sessions or forward-fill ST."""
    out: dict[str, date | None] = {}
    if day not in sessions:
        for offset in range(-span, span + 1):
            key = "d+0" if offset == 0 else f"d{offset:+d}"
            out[key] = day if offset == 0 else None
        return out
    index = sessions.index(day)
    for offset in range(-span, span + 1):
        key = "d+0" if offset == 0 else f"d{offset:+d}"
        pos = index + offset
        out[key] = sessions[pos] if 0 <= pos < len(sessions) else None
    return out


def cluster_conflicts(days: list[date], sessions: list[date]) -> str:
    """Longest consecutive conflict run for a symbol. Does not forward-fill ST."""
    ordered = sorted(day for day in days if day in sessions)
    if len(ordered) <= 1:
        return "isolated"
    indexes = [sessions.index(day) for day in ordered]
    longest = 1
    run = 1
    for i in range(1, len(indexes)):
        prev, cur = indexes[i - 1], indexes[i]
        if cur == prev + 1:
            run += 1
            longest = max(longest, run)
        else:
            run = 1
    if longest >= 3:
        return "multi-day_cluster"
    if longest == 2:
        return "2-day_cluster"
    return "isolated"


def cluster_kind_for_day(day: date, conflict_days: list[date], sessions: list[date]) -> str:
    """Per-row cluster: isolated / 2-day / multi-day around this conflict day."""
    session_index = {session: i for i, session in enumerate(sessions)}
    conflict_indexes = {
        session_index[item] for item in conflict_days if item in session_index
    }
    if day not in session_index or session_index[day] not in conflict_indexes:
        return "isolated"
    idx = session_index[day]
    left = idx
    while left - 1 in conflict_indexes:
        left -= 1
    right = idx
    while right + 1 in conflict_indexes:
        right += 1
    length = right - left + 1
    if length >= 3:
        return "multi-day_cluster"
    if length == 2:
        return "2-day_cluster"
    return "isolated"


def canonical_hierarchy_proof() -> dict[str, Any]:
    """Prove validation vs execution paths from source. Does not change either path."""
    limits_src = Path(__file__).with_name("limits.py").read_text(encoding="utf-8")
    tradability_src = (Path(__file__).resolve().parents[1] / "tradability.py").read_text(
        encoding="utf-8",
    )
    runner_src = Path(__file__).with_name("runner.py").read_text(encoding="utf-8")
    engine_src = (Path(__file__).resolve().parents[2] / "backtest" / "engine.py").read_text(
        encoding="utf-8",
    )
    prefers_stk_limit = (
        'return pair.up, pair.down, "stk_limit"' in limits_src
        or 'if pair.source == "stk_limit"' in limits_src
    )
    tradability_uses_canonical = "canonical_limit_prices(" in tradability_src
    tradability_uses_rule_as_primary = (
        "limit_pct = price_limit_pct(" in tradability_src
        and "canonical_limit_prices" not in tradability_src
    )
    return {
        "validation_hierarchy": "valid same-day stk_limit > historical rule fallback",
        "canonical_limit_prices_prefers_stk_limit": prefers_stk_limit,
        "canonical_limit_prices_called_by_tradability_engine": tradability_uses_canonical,
        "tradability_engine_uses_price_limit_pct_from_st": tradability_uses_rule_as_primary,
        "stage_b_runner_calls_tradability_engine": "TradabilityEngine" in runner_src,
        "backtest_engine_imports_canonical_limit_prices": "canonical_limit_prices" in engine_src,
        "backtest_engine_constructs_tradability_engine": "TradabilityEngine(" in engine_src,
        "validation_conflict_changes_canonical_prices": False,
        "paths": {
            "canonical_limit_prices": "app/research/tushare/limits.py",
            "tradability_engine": "app/research/tradability.py",
            "backtest_engine": "app/backtest/engine.py",
        },
    }


def run_limit_forensics(
    *,
    client: TushareClient,
    cache: ResearchCache,
) -> dict[str, Any]:
    pit_path = cache.root / "audit" / f"{PIT_AUDIT_NAME}.json"
    pit_before = pit_path.read_bytes() if pit_path.exists() else None
    pit_hash_before = hashlib.sha256(pit_before).hexdigest() if pit_before is not None else None
    stage_b_path = cache.root / "audit" / f"{STAGE_B_AUDIT_NAME}.json"
    sample_path = cache.root / "audit" / f"{SAMPLE_B_AUDIT_NAME}.json"
    stage_b = json.loads(stage_b_path.read_text(encoding="utf-8")) if stage_b_path.exists() else {}
    members = json.loads(sample_path.read_text(encoding="utf-8")).get("members") or []
    if not members:
        raise RuntimeError("frozen Stage B sample is missing")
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
    sessions = list(window_days)

    conflict_rows: list[dict[str, Any]] = []
    unknown_rows: list[dict[str, Any]] = []
    all_classified: Counter[str] = Counter()
    status_by_key: dict[tuple[str, date], str] = {}
    name_by_key: dict[tuple[str, date], str] = {}
    present: set[tuple[str, date]] = set()
    suspend_keys: set[tuple[str, date]] = set()
    limit_by_key: dict[tuple[str, date], dict[str, Any]] = {}
    primary_by_symbol = {
        str(item["symbol"]): str(item.get("primary") or "") for item in members
    }
    buckets_by_symbol = {
        str(item["symbol"]): tuple(item.get("categories") or ()) for item in members
    }
    listing_by_symbol: dict[str, str] = {}

    for member in members:
        symbol = str(member["symbol"])
        row = basic_by_symbol.get(symbol)
        if row is None:
            continue
        lifetime = lifetime_from_stock_basic(row)
        listing_by_symbol[symbol] = listed_vs_delisted(lifetime)
        board = board_of(symbol, str(row.get("market") or ""))
        expected = expected_days(
            window_days,
            list_date=lifetime.list_date,
            delist_date=lifetime.delist_date,
            study_start=start,
            study_end=end,
        )
        daily = fetcher.daily(symbol, fetch_start, end)
        limits = fetcher.stk_limit(symbol, fetch_start, end)
        halted = fetcher.suspend_d(symbol, fetch_start, end)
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
            member_st = st_result.frame
            intervals, st_known = (), False
        lifetime = attach_st_intervals(lifetime, intervals, known=st_known)
        if daily is None:
            daily = pl.DataFrame()
        if not daily.is_empty():
            for bar in daily_to_raw_ohlcv(daily).iter_rows(named=True):
                if bar.get("date") is not None:
                    present.add((symbol, bar["date"]))
        if halted is not None and not halted.is_empty():
            for item in halted.iter_rows(named=True):
                day = parse_tushare_date(item.get("trade_date"))
                if day is not None:
                    suspend_keys.add((symbol, day))
        limit_map: dict[date, dict] = {}
        if limits is not None and not limits.is_empty():
            for item in limits.iter_rows(named=True):
                day = parse_tushare_date(item.get("trade_date"))
                if day is None:
                    continue
                limit_map[day] = item
                limit_by_key[(symbol, day)] = item
        name_by_day: dict[date, str] = {}
        if member_st is not None and not member_st.is_empty() and "trade_date" in member_st.columns:
            for item in member_st.iter_rows(named=True):
                day = parse_tushare_date(item.get("trade_date"))
                if day is None:
                    continue
                name_by_day[day] = str(item.get("name") or "")
                name_by_key[(symbol, day)] = name_by_day[day]
        snaps = build_snapshots(
            symbol=symbol,
            lifetime=lifetime,
            expected=expected,
            daily=daily,
            st_rows=member_st,
            st_query_ok=st_result.calendar_ok,
            st_coverage_complete=st_result.transport_complete,
            study_end=end,
            adj_by_date={},
            st_complete_days=st_result.content_ok_days() if st_result.calendar_ok else None,
        )
        for snap in snaps:
            status_by_key[(symbol, snap.trade_date)] = snap.st_status
            row_limit = limit_map.get(snap.trade_date)
            if row_limit is None:
                continue
            if (
                parse_limit_price(row_limit.get("up_limit")) is None
                or parse_limit_price(row_limit.get("down_limit")) is None
            ):
                continue
            check = classify_limit_row(
                symbol=snap.symbol,
                trade_date=snap.trade_date,
                board=board,
                st_status=snap.st_status,
                pre_close_raw=row_limit.get("pre_close"),
                actual_up_raw=row_limit.get("up_limit"),
                actual_down_raw=row_limit.get("down_limit"),
                list_date=snap.list_date,
            )
            all_classified[check.classification] += 1
            if check.classification not in BLOCKER_CLASSES:
                continue
            record = {
                "ts_code": symbol,
                "trade_date": snap.trade_date.isoformat(),
                "name": name_by_day.get(snap.trade_date) or str(row.get("name") or ""),
                "name_source": "stock_st" if snap.trade_date in name_by_day else "stock_basic",
                "board": board,
                "listing_status": listing_by_symbol[symbol],
                "list_date": lifetime.list_date.isoformat() if lifetime.list_date else None,
                "delist_date": lifetime.delist_date.isoformat() if lifetime.delist_date else None,
                "st_status": snap.st_status,
                "st_known": snap.st_known,
                "st_source": (
                    "stock_st_row"
                    if snap.st_status in {"ST", "*ST", "risk_warning"} and snap.st_known
                    else "stock_st_absent_as_normal" if snap.st_known else "unknown"
                ),
                "pre_close": check.pre_close,
                "actual_up_limit": check.actual_up,
                "actual_down_limit": check.actual_down,
                "expected_up_limit": check.expected_up,
                "expected_down_limit": check.expected_down,
                "inferred_actual_limit_pct": check.pct_rule_inferred_from_actual,
                "expected_rule_pct": check.pct_rule_expected,
                "classification": check.classification,
                "canonical_source": check.canonical_source,
                "regime_key": check.regime_key,
                "sample_bucket": primary_by_symbol.get(symbol) or "",
                "sample_categories": list(buckets_by_symbol.get(symbol) or ()),
                "has_daily_bar": (symbol, snap.trade_date) in present,
                "in_suspend_d": (symbol, snap.trade_date) in suspend_keys,
                "listing_day_offset": (
                    (snap.trade_date - lifetime.list_date).days if lifetime.list_date else None
                ),
                "on_frozen_empty_anomaly_day": snap.trade_date in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS,
            }
            if check.classification == ST_STATUS_CONFLICT:
                conflict_rows.append(record)
            else:
                unknown_rows.append(record)

    _annotate_neighborhood(
        conflict_rows,
        sessions=sessions,
        status_by_key=status_by_key,
        name_by_key=name_by_key,
        present=present,
        suspend_keys=suspend_keys,
        limit_by_key=limit_by_key,
    )
    _annotate_unknown_rule(
        unknown_rows,
        sessions=sessions,
        suspend_keys=suspend_keys,
        limit_by_key=limit_by_key,
        present=present,
        status_by_key=status_by_key,
        name_by_key=name_by_key,
    )

    cause_counts = Counter(str(row["primary_reason"]) for row in conflict_rows)
    total_conflict = len(conflict_rows)
    blocker_rows = conflict_rows + unknown_rows
    by_year = Counter(row["trade_date"][:4] for row in blocker_rows)
    by_board = Counter(row["board"] for row in blocker_rows)
    symbols = sorted({row["ts_code"] for row in blocker_rows})
    buckets = Counter(row["sample_bucket"] for row in blocker_rows)
    cluster_counts = Counter(str(row["cluster_kind"]) for row in conflict_rows)
    transition_n = sum(1 for row in conflict_rows if row.get("status_transition_nearby"))
    unique_days = sorted({row["trade_date"] for row in blocker_rows})
    frozen_n = sum(1 for row in conflict_rows if row.get("on_frozen_empty_anomaly_day"))
    supporting_inconsistency = any(
        "TUSHARE_SOURCE_INCONSISTENCY" in (row.get("supporting_reasons") or [])
        or row.get("primary_reason") == "TUSHARE_SOURCE_INCONSISTENCY"
        for row in conflict_rows
    )
    unknown_conflict_n = sum(1 for row in conflict_rows if row.get("st_status") == "unknown")
    latent_n = (total_conflict - unknown_conflict_n) + len(unknown_rows)
    proof = canonical_hierarchy_proof()
    proof["sample_blockers_with_stk_limit_canonical"] = sum(
        1 for row in conflict_rows + unknown_rows if row.get("canonical_source") == "stk_limit"
    )
    proof["execution_pollution"] = {
        "stage_b_ran_fill_simulation": False,
        "stage_c_entered": False,
        "tradability_engine_would_use_st_rule_not_stk_limit": True,
        "tradability_engine_fail_closes_unknown_st": True,
        "already_polluted_historical_fills": False,
        "classification": "VALIDATION_BLOCKER",
        "fail_closed_unknown_st_conflict_days": unknown_conflict_n,
        "latent_tradability_mismatch_symbol_days": latent_n,
        "execution_corruption_if_later_traded_via_tradability_engine": latent_n > 0,
        "affected_symbol_days_if_so": latent_n,
        "canonical_actual_entered_fill_engine": False,
        "strategy_action_overlap": "NOT_TESTED",
    }
    stage_conflict = int((stage_b.get("limit_classification") or {}).get("ST_STATUS_CONFLICT") or -1)
    stage_unknown = int((stage_b.get("limit_classification") or {}).get("UNKNOWN_RULE") or -1)
    payload = {
        "kind": "limit_blocker_forensics",
        "stage_b_window": {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "unchanged": True,
        },
        "formal_research_start": RESEARCH_START_DATE.isoformat(),
        "st_status_conflict_total": total_conflict,
        "unknown_rule_total": len(unknown_rows),
        "blocker_total": total_conflict + len(unknown_rows),
        "stage_b_classification_counts": {
            "ST_STATUS_CONFLICT": stage_conflict if stage_conflict >= 0 else None,
            "UNKNOWN_RULE": stage_unknown if stage_unknown >= 0 else None,
        },
        "reconstructed_classification_counts": dict(all_classified),
        "reconciliation": {
            "conflict_matches_stage_b": total_conflict == stage_conflict,
            "unknown_matches_stage_b": len(unknown_rows) == stage_unknown,
            "sum_root_causes": sum(cause_counts.values()),
            "sum_root_causes_equals_conflict_total": sum(cause_counts.values()) == total_conflict,
        },
        "root_cause_counts": {name: int(cause_counts.get(name, 0)) for name in ROOT_CAUSES},
        "root_cause_pct": {
            name: round(100.0 * cause_counts.get(name, 0) / total_conflict, 4) if total_conflict else 0.0
            for name in ROOT_CAUSES
        },
        "status_transition_proximity_count": transition_n,
        "status_transition_proximity_pct": (
            round(100.0 * transition_n / total_conflict, 4) if total_conflict else 0.0
        ),
        "frozen_empty_anomaly_conflict_count": frozen_n,
        "cluster_counts": {
            "isolated": int(cluster_counts.get("isolated", 0)),
            "2-day_cluster": int(cluster_counts.get("2-day_cluster", 0)),
            "multi-day_cluster": int(cluster_counts.get("multi-day_cluster", 0)),
        },
        "by_year": {year: by_year[year] for year in sorted(by_year)},
        "by_board": dict(sorted(by_board.items())),
        "affected_unique_symbols": symbols,
        "affected_unique_symbol_count": len(symbols),
        "affected_unique_trading_day_count": len(unique_days),
        "affected_unique_symbol_days": len({(row["ts_code"], row["trade_date"]) for row in blocker_rows}),
        "affected_sample_buckets": dict(buckets),
        "st_status_conflict_index": [
            {
                "ts_code": row["ts_code"],
                "trade_date": row["trade_date"],
                "name": row["name"],
                "board": row["board"],
                "listing_status": row["listing_status"],
                "st_status": row["st_status"],
                "st_source": row["st_source"],
                "pre_close": row["pre_close"],
                "actual_up_limit": row["actual_up_limit"],
                "actual_down_limit": row["actual_down_limit"],
                "expected_up_limit": row["expected_up_limit"],
                "expected_down_limit": row["expected_down_limit"],
                "inferred_actual_limit_pct": row["inferred_actual_limit_pct"],
                "expected_rule_pct": row["expected_rule_pct"],
                "classification": row["classification"],
                "primary_reason": row["primary_reason"],
                "sample_bucket": row["sample_bucket"],
                "cluster_kind": row["cluster_kind"],
                "status_transition_nearby": row["status_transition_nearby"],
                "on_frozen_empty_anomaly_day": row["on_frozen_empty_anomaly_day"],
            }
            for row in conflict_rows
        ],
        "st_status_conflict_rows": conflict_rows,
        "unknown_rule_rows": unknown_rows,
        "canonical_hierarchy": proof,
        "strategy_action_overlap": "NOT_TESTED",
        "found_our_rule_or_mapping_bug": cause_counts.get("OUR_RULE_OR_MAPPING_BUG", 0) > 0,
        "found_tushare_source_inconsistency": (
            cause_counts.get("TUSHARE_SOURCE_INCONSISTENCY", 0) > 0 or supporting_inconsistency
        ),
        "frozen_anomaly_days_unchanged": sorted(
            day.isoformat() for day in FROZEN_STOCK_ST_EMPTY_ANOMALY_DAYS
        ),
        "pit_artifact_untouched": True,
        "forensic_audit_name": FORENSIC_AUDIT_NAME,
        "forensic_audit_path": str(cache.root / "audit" / f"{FORENSIC_AUDIT_NAME}.json"),
        "pit_sha256": pit_hash_before,
    }
    written = cache.write_audit(FORENSIC_AUDIT_NAME, payload)
    payload["forensic_audit_path"] = str(written)
    if pit_before is not None and pit_path.read_bytes() != pit_before:
        raise RuntimeError("limit forensics overwrote the PIT PASS artifact")
    return payload


def _annotate_neighborhood(
    rows: list[dict[str, Any]],
    *,
    sessions: list[date],
    status_by_key: dict[tuple[str, date], str],
    name_by_key: dict[tuple[str, date], str],
    present: set[tuple[str, date]],
    suspend_keys: set[tuple[str, date]],
    limit_by_key: dict[tuple[str, date], dict[str, Any]],
) -> None:
    by_symbol: dict[str, list[date]] = defaultdict(list)
    for row in rows:
        by_symbol[row["ts_code"]].append(date.fromisoformat(row["trade_date"]))
    for row in rows:
        symbol = row["ts_code"]
        day = date.fromisoformat(row["trade_date"])
        neighbors = session_neighbors(sessions, day)
        neighborhood = []
        for key, neighbor in neighbors.items():
            if neighbor is None:
                neighborhood.append({"offset": key, "trade_date": None})
                continue
            lim = limit_by_key.get((symbol, neighbor), {})
            pre = parse_limit_price(lim.get("pre_close"))
            up = parse_limit_price(lim.get("up_limit"))
            down = parse_limit_price(lim.get("down_limit"))
            status = status_by_key.get((symbol, neighbor), "not_in_expected")
            neighborhood.append({
                "offset": key,
                "trade_date": neighbor.isoformat(),
                "st_status": status,
                "st_name": name_by_key.get((symbol, neighbor)),
                "inferred_pct": infer_limit_pct(pre, up, down),
                "pre_close": pre,
                "actual_up_limit": up,
                "actual_down_limit": down,
                "has_daily_bar": (symbol, neighbor) in present,
                "in_suspend_d": (symbol, neighbor) in suspend_keys,
            })
        nearby_status = [
            item["st_status"] for item in neighborhood
            if item.get("trade_date") and item.get("offset") != "d+0"
        ]
        neighbor_families = [_status_family(str(status)) for status in nearby_status]
        neighbor_risk_warning = any(family == "RW" for family in neighbor_families)
        families = {_status_family(str(row["st_status"])), *neighbor_families}
        transition = "RW" in families and "normal" in families
        regime = resolve_limit_regime(symbol, day)
        primary, explanation, supporting = attribute_st_conflict(
            st_status=str(row["st_status"]),
            inferred=row["inferred_actual_limit_pct"],
            regime_st_depends=regime.st_depends,
            st_known=bool(row["st_known"]),
            canonical_source=str(row["canonical_source"]),
            status_transition_nearby=transition,
            inferred_unique=row["inferred_actual_limit_pct"] in {0.05, 0.10, 0.20, 0.30},
            frozen_empty_anomaly_day=bool(row.get("on_frozen_empty_anomaly_day")),
            neighbor_risk_warning=neighbor_risk_warning,
        )
        row["neighborhood"] = neighborhood
        row["status_transition_nearby"] = transition
        row["cluster_kind"] = cluster_kind_for_day(day, by_symbol[symbol], sessions)
        row["symbol_longest_cluster"] = cluster_conflicts(by_symbol[symbol], sessions)
        row["primary_reason"] = primary
        row["primary_reason_explanation"] = explanation
        row["supporting_reasons"] = supporting


def _annotate_unknown_rule(
    rows: list[dict[str, Any]],
    *,
    sessions: list[date],
    suspend_keys: set[tuple[str, date]],
    limit_by_key: dict[tuple[str, date], dict[str, Any]],
    present: set[tuple[str, date]],
    status_by_key: dict[tuple[str, date], str],
    name_by_key: dict[tuple[str, date], str],
) -> None:
    for row in rows:
        symbol = row["ts_code"]
        day = date.fromisoformat(row["trade_date"])
        neighbors = session_neighbors(sessions, day)
        neighborhood = []
        for key, neighbor in neighbors.items():
            if neighbor is None:
                neighborhood.append({"offset": key, "trade_date": None})
                continue
            lim = limit_by_key.get((symbol, neighbor), {})
            pre = parse_limit_price(lim.get("pre_close"))
            up = parse_limit_price(lim.get("up_limit"))
            down = parse_limit_price(lim.get("down_limit"))
            neighborhood.append({
                "offset": key,
                "trade_date": neighbor.isoformat(),
                "st_status": status_by_key.get((symbol, neighbor), "not_in_expected"),
                "st_name": name_by_key.get((symbol, neighbor)),
                "inferred_pct": infer_limit_pct(pre, up, down),
                "pre_close": pre,
                "actual_up_limit": up,
                "actual_down_limit": down,
                "has_daily_bar": (symbol, neighbor) in present,
                "in_suspend_d": (symbol, neighbor) in suspend_keys,
            })
        suspend_nearby = any(
            neighbor is not None and (symbol, neighbor) in suspend_keys
            for neighbor in neighbors.values()
        )
        offset = row.get("listing_day_offset")
        near_ipo = isinstance(offset, int) and 0 <= offset <= 14
        kind, why = classify_unknown_rule_kind(
            inferred=row["inferred_actual_limit_pct"],
            actual_up=row["actual_up_limit"],
            actual_down=row["actual_down_limit"],
            pre_close=row["pre_close"],
            near_ipo=near_ipo,
            suspend_nearby=suspend_nearby,
        )
        row["unknown_rule_kind"] = kind
        row["unknown_rule_class"] = {
            "missing_historical_regime": 1,
            "special_treatment": 2,
            "ipo_listing_special_rule": 3,
            "relisting_resumption": 4,
            "exchange_specific_exception": 5,
            "bad_upstream_data": 6,
            "our_bug": 7,
            "genuinely_unresolved": 8,
        }.get(kind, 8)
        row["unknown_rule_why"] = why
        row["suspend_nearby"] = suspend_nearby
        row["neighborhood"] = neighborhood
        row["neighbors"] = {
            key: value.isoformat() if value else None for key, value in neighbors.items()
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
    payload = run_limit_forensics(client=client, cache=cache)
    print(
        payload["st_status_conflict_total"],
        payload["unknown_rule_total"],
        payload["root_cause_counts"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Repo-owned Prospective incremental invoke. Frozen score/hysteresis only."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from app.research.arena.s9_forward_oos_cache_update import cross_section_params
from app.research.double_stock_continuous_discovery_v1.constants import (
    HYSTERESIS_ENTRY,
    HYSTERESIS_RESET,
    MIN_HISTORY_SESSIONS,
    PROSPECTIVE_REL,
    PROSPECTIVE_START_SESSION,
)
from app.research.double_stock_continuous_discovery_v1.phase1 import feature_matrix_from_tape
from app.research.double_stock_continuous_discovery_v1.phase4 import score_past_only, strength_band
from app.research.double_stock_continuous_discovery_v1.phase5 import build_events
from app.research.double_stock_continuous_discovery_v1.prospective import (
    _assert_prospective_write,
    _write_json,
    assert_no_prestart_events,
    inspect_session_completeness,
    ledger_row_count,
)
from app.research.double_stock_continuous_discovery_v1.recent_month_screen import (
    _attach_basic,
    _iso,
    load_history_features,
    materialize_unlabeled_tail,
    verify_protocol,
)
from app.research.double_stock_continuous_discovery_v1.run import (
    board_of,
    build_symbol_tape,
    index_symbol_cache,
    load_masters,
)
from app.research.duji_daily_pipeline.calendar_resolve import load_calendar
from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.duji_local_daily_entry_v1.constants import EXPECTED_DOUBLE_PROSPECTIVE_PROTOCOL_SHA256
from app.research.tushare.cache import cache_key
from app.research.tushare.fetch import ADJ_FIELDS, DAILY_BASIC_FIELDS, DAILY_FIELDS


def _previous_open(repo: Path, session: date) -> date:
    prior = load_calendar(repo).offset(session, -1)
    if prior is None:
        raise PipelineStop("PROSPECTIVE_PRIOR_MISSING", f"no prior OPEN before {session.isoformat()}")
    return prior


def _already_has_session(repo: Path, session: date) -> list[dict[str, Any]]:
    path = repo / PROSPECTIVE_REL / "forward_ledger.jsonl"
    if not path.is_file():
        return []
    day = session.isoformat()
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and str(json.loads(line).get("signal_session")) == day
    ]


def run_frozen_prospective_incremental(
    *,
    repo: Path,
    session: date,
    persist: bool,
) -> dict[str, Any]:
    proto_sha = verify_protocol(repo)
    if proto_sha != EXPECTED_DOUBLE_PROSPECTIVE_PROTOCOL_SHA256:
        raise PipelineStop("PROTOCOL_SHA_DRIFT", f"protocol.json sha {proto_sha}")
    if not persist:
        return {"status": "DRY_RUN", "protocol_sha256": proto_sha, "wrote": False}
    existing_today = _already_has_session(repo, session)
    if existing_today:
        return {
            "status": "SKIP_VERIFIED",
            "session": session.isoformat(),
            "protocol_sha256": proto_sha,
            "NEW_EVENTS": 0,
            "wrote": False,
            "fe_action": "SKIP_VERIFIED",
        }
    gate = inspect_session_completeness(repo, session)
    if not gate.get("complete"):
        raise PipelineStop(
            "BLOCKED_INCOMPLETE_MARKET_DATA",
            f"prospective completeness blocked for {session.isoformat()}",
        )
    assert_no_prestart_events(repo)
    prior = _previous_open(repo, session)
    before = ledger_row_count(repo)
    existing_path = repo / PROSPECTIVE_REL / "forward_ledger.jsonl"
    existing = [
        json.loads(line)
        for line in existing_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    history = load_history_features(repo)
    tail = materialize_unlabeled_tail(repo)
    post = _materialize_post_asof_features(repo, session)
    panel = pl.concat([history, tail, post], how="vertical_relaxed").unique(
        ["ts_code", "trade_date"], keep="last"
    ).sort(["trade_date", "ts_code"])
    scored, pit = score_past_only(panel)
    if pit > 0:
        raise PipelineStop("PIT_VIOLATION", f"PIT_VIOLATIONS:{pit}")
    prior_map = {
        row["ts_code"]: float(row["DOUBLE_DISCOVERY_SCORE"])
        for row in scored.filter(
            (pl.col("trade_date") == prior.isoformat()) & pl.col("DOUBLE_DISCOVERY_SCORE").is_finite()
        ).to_dicts()
    }
    events = build_events(scored)
    names = load_masters(repo)["names"]
    rows = []
    for ev in events:
        if ev["signal_session"] != session.isoformat():
            continue
        if prior_map.get(ev["ts_code"]) is None:
            continue
        code = ev["ts_code"]
        rows.append(
            {
                "event_id": ev.get("event_id") or f"{session.isoformat()}_{code}",
                "signal_session": session.isoformat(),
                "ts_code": code,
                "name": names.get(code, ""),
                "board": ev.get("board") or board_of(code),
                "score": ev["score"],
                "strength_band": ev.get("strength_band") or strength_band(ev["score"]),
                "turnover_rate": ev.get("turnover_rate"),
                "turnover_percentile": ev.get("turnover_percentile"),
                "rvol_20": ev.get("rvol_20"),
                "rvol20_percentile": ev.get("rvol20_percentile"),
                "rvol_60": ev.get("rvol_60"),
                "rvol60_percentile": ev.get("rvol60_percentile"),
                "volatility_family": ev.get("volatility_family"),
                "turnover_family": ev.get("turnover_family"),
                "previous_session_score": ev.get("previous_session_score"),
                "FIRST_EVER_HIGH": ev.get("FIRST_EVER_HIGH"),
                "prior_event_count": ev.get("prior_event_count"),
                "eligibility_snapshot": f"COMPLETE_UNIVERSE_{session.isoformat()}",
                "THIS_IS_TRADING_STRATEGY": False,
            }
        )
    _assert_prospective_write(existing_path, repo)
    existing_ids = {str(item.get("event_id")) for item in existing}
    appended = [row for row in rows if row["event_id"] not in existing_ids]
    with existing_path.open("a", encoding="utf-8") as handle:
        for row in appended:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    assert_no_prestart_events(repo)
    after = ledger_row_count(repo)
    if after < before:
        raise PipelineStop("LEDGER_SHRINK_FORBIDDEN", "prospective ledger shrank")
    rewritten = [
        json.loads(line)
        for line in existing_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][:before]
    if rewritten != existing:
        raise PipelineStop("ACCEPTED_LEDGER_REWRITTEN", "accepted prospective rows changed")
    return {
        "status": "VALID_EVENTS" if appended else "VALID_ZERO_AFTER_COMPLETE_SCAN",
        "session": session.isoformat(),
        "protocol_sha256": proto_sha,
        "NEW_EVENTS": len(appended),
        "ENTRY": HYSTERESIS_ENTRY,
        "RESET": HYSTERESIS_RESET,
        "wrote": True,
        "prior_session": prior.isoformat(),
    }


def _materialize_post_asof_features(repo: Path, session: date) -> pl.DataFrame:
    from collections import defaultdict

    indexed = index_symbol_cache()
    masters = load_masters(repo)
    extension = _load_extension_through(repo, session)
    basic_ext = _load_basic_through(repo, session)
    want_days: list[date] = []
    cursor = PROSPECTIVE_START_SESSION
    while cursor <= session:
        want_days.append(cursor)
        cursor = cursor + timedelta(days=1)
    want_ymd = [day.strftime("%Y%m%d") for day in want_days]
    want_iso = {day.strftime("%Y%m%d"): day.isoformat() for day in want_days}
    parts: list[pl.DataFrame] = []
    symbols = sorted(set(indexed) | set(extension) | set(basic_ext))
    for symbol in symbols:
        tape = build_symbol_tape(
            symbol,
            indexed.get(symbol) or {},
            extension,
            masters["listings"].get(symbol),
        )
        if tape is None or tape.is_empty():
            continue
        tape = _attach_basic(tape, basic_ext.get(symbol))
        bars = []
        for ymd in want_ymd:
            bar = _session_bar(extension, basic_ext, symbol, ymd)
            if bar is not None:
                bars.append(bar)
        if not bars:
            continue
        keep = [c for c in bars[0].columns if c in tape.columns]
        extra = pl.concat([bar.select(keep) for bar in bars], how="vertical_relaxed")
        tape = pl.concat([tape.select(keep), extra], how="vertical_relaxed").unique(
            ["trade_date"], keep="last"
        ).sort("trade_date")
        ymd = session.strftime("%Y%m%d")
        tape = tape.filter((pl.col("trade_date") <= ymd) & (pl.col("trade_date") >= "20160101"))
        if tape.height <= MIN_HISTORY_SESSIONS:
            continue
        dates = [_iso(v) for v in tape["trade_date"].to_list()]
        feats = feature_matrix_from_tape(
            tape["adj_close"].to_numpy(),
            tape["vol"].to_numpy(),
            tape["amount"].to_numpy(),
            tape["turnover_rate"].to_numpy(),
        )
        for ymd in want_ymd:
            iso = want_iso[ymd]
            if iso not in dates:
                continue
            i = dates.index(iso)
            to, r20, r60 = feats["turnover_rate"][i], feats["rvol_20"][i], feats["rvol_60"][i]
            if not (np.isfinite(to) and np.isfinite(r20) and np.isfinite(r60)):
                continue
            parts.append(
                pl.DataFrame(
                    {
                        "ts_code": [symbol],
                        "trade_date": [iso],
                        "year": [int(iso[:4])],
                        "board": [board_of(symbol)],
                        "turnover_rate": [float(to)],
                        "rvol_20": [float(r20)],
                        "rvol_60": [float(r60)],
                    }
                )
            )
    if not parts:
        return pl.DataFrame(
            schema={
                "ts_code": pl.Utf8,
                "trade_date": pl.Utf8,
                "year": pl.Int64,
                "board": pl.Utf8,
                "turnover_rate": pl.Float64,
                "rvol_20": pl.Float64,
                "rvol_60": pl.Float64,
            }
        )
    return pl.concat(parts, how="vertical_relaxed").unique(["ts_code", "trade_date"], keep="last")


def _load_extension_through(repo: Path, as_of: date) -> dict[str, dict[str, pl.DataFrame]]:
    from collections import defaultdict

    frames: dict[str, dict[str, list[pl.DataFrame]]] = defaultdict(lambda: defaultdict(list))
    from app.research.duji_runtime_roots_v1 import tushare_raw

    cache = tushare_raw(repo)
    fe = repo / "data/forward_evidence/raw"
    cursor = date(2026, 8, 19)
    while cursor <= as_of:
        for api, fields in (("daily", DAILY_FIELDS), ("adj_factor", ADJ_FIELDS)):
            research = cache / (cache_key(api, cross_section_params(cursor), fields) + ".parquet")
            raw = fe / f"{api}_{cursor.strftime('%Y%m%d')}.parquet"
            path = research if research.is_file() else raw if raw.is_file() else None
            if path is None:
                continue
            frame = pl.read_parquet(path)
            if "ts_code" not in frame.columns:
                continue
            for symbol, part in frame.partition_by("ts_code", as_dict=True).items():
                frames[str(symbol[0] if isinstance(symbol, tuple) else symbol)][api].append(part)
        cursor = date.fromordinal(cursor.toordinal() + 1)
    out: dict[str, dict[str, pl.DataFrame]] = {}
    for symbol, apis in frames.items():
        out[symbol] = {
            api: pl.concat(parts, how="vertical_relaxed") if parts else pl.DataFrame()
            for api, parts in apis.items()
        }
    return out


def _load_basic_through(repo: Path, as_of: date) -> dict[str, pl.DataFrame]:
    from app.research.duji_runtime_roots_v1 import tushare_raw

    frames: dict[str, list[pl.DataFrame]] = {}
    fe = repo / "data/forward_evidence/raw"
    cursor = date(2026, 8, 19)
    while cursor <= as_of:
        research = tushare_raw(repo) / (
            cache_key("daily_basic", cross_section_params(cursor), DAILY_BASIC_FIELDS) + ".parquet"
        )
        raw = fe / f"daily_basic_{cursor.strftime('%Y%m%d')}.parquet"
        path = research if research.is_file() else raw if raw.is_file() else None
        if path is not None:
            frame = pl.read_parquet(path)
            if "ts_code" in frame.columns and "turnover_rate" in frame.columns:
                keep = frame.select(
                    [
                        pl.col("ts_code").cast(pl.Utf8),
                        pl.col("trade_date").cast(pl.Utf8).str.replace_all("-", ""),
                        pl.col("turnover_rate").cast(pl.Float64),
                    ]
                )
                for symbol, part in keep.partition_by("ts_code", as_dict=True).items():
                    code = str(symbol[0] if isinstance(symbol, tuple) else symbol)
                    frames.setdefault(code, []).append(part.drop("ts_code"))
        cursor = date.fromordinal(cursor.toordinal() + 1)
    return {
        code: pl.concat(parts, how="vertical_relaxed").unique(["trade_date"], keep="last")
        for code, parts in frames.items()
    }


def _session_bar(extension, basic_ext, symbol: str, ymd: str) -> pl.DataFrame | None:
    daily = extension.get(symbol, {}).get("daily")
    adj = extension.get(symbol, {}).get("adj_factor")
    if daily is None or adj is None or daily.is_empty() or adj.is_empty():
        return None
    day = daily.with_columns(pl.col("trade_date").cast(pl.Utf8).str.replace_all("-", "")).filter(pl.col("trade_date") == ymd)
    af = adj.with_columns(pl.col("trade_date").cast(pl.Utf8).str.replace_all("-", "")).filter(pl.col("trade_date") == ymd)
    if day.height == 0 or af.height == 0:
        return None
    row = day.join(af.select(["trade_date", "adj_factor"]), on="trade_date", how="inner")
    extra = basic_ext.get(symbol)
    if extra is not None and not extra.is_empty():
        ext = extra.with_columns(pl.col("trade_date").cast(pl.Utf8).str.replace_all("-", ""))
        row = row.join(ext, on="trade_date", how="left")
    if "turnover_rate" not in row.columns:
        row = row.with_columns(pl.lit(None).cast(pl.Float64).alias("turnover_rate"))
    if row.height == 0:
        return None
    close = float(row["close"][0])
    factor = float(row["adj_factor"][0])
    high = float(row["high"][0])
    if not (np.isfinite(close) and close > 0 and np.isfinite(factor) and factor > 0 and np.isfinite(high) and high > 0):
        return None
    return pl.DataFrame(
        {
            "trade_date": [ymd],
            "close": [close],
            "high": [high],
            "adj_factor": [factor],
            "adj_close": [close * factor],
            "adj_high": [high * factor],
            "vol": [float(row["vol"][0])],
            "amount": [float(row["amount"][0])],
            "turnover_rate": [None if row["turnover_rate"][0] is None else float(row["turnover_rate"][0])],
        }
    )

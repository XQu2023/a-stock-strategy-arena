"""Live fetch into Forward Evidence raw/. Never writes research caches."""
from __future__ import annotations

import io
import json
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from app.research.forward_evidence.atomic import atomic_write_bytes
from app.research.forward_evidence.constants import (
    SOURCE_COMPLETE,
    SOURCE_FAILED,
    SOURCE_PARTIAL,
    STOCK_ST_ROW_CAP,
)
from app.research.forward_evidence.data_provider import SourceSnapshot
from app.research.forward_evidence.isolation import assert_forward_evidence_write
from app.research.forward_evidence.paths import production_vault_root
from app.research.tushare.client import TushareClient
from app.research.tushare.fetch import (
    ADJ_FIELDS,
    CAL_FIELDS,
    DAILY_BASIC_FIELDS,
    DAILY_FIELDS,
    ST_FIELDS,
    STOCK_BASIC_FIELDS,
    SUSPEND_D_ROW_CAP,
    SUSPEND_FIELDS,
)
from app.research.tushare.mapping import yyyymmdd

CROSS_SECTION_APIS = (
    ("daily", DAILY_FIELDS),
    ("adj_factor", ADJ_FIELDS),
    ("daily_basic", ",".join(DAILY_BASIC_FIELDS) if isinstance(DAILY_BASIC_FIELDS, tuple) else DAILY_BASIC_FIELDS),
    ("stock_st", ST_FIELDS),
    ("suspend_d", SUSPEND_FIELDS),
)


def _fields(value: str | tuple[str, ...]) -> str:
    return value if isinstance(value, str) else ",".join(value)


def raw_dir(*, repo: Path | None = None) -> Path:
    dest = production_vault_root(repo=repo) / "raw"
    dest.mkdir(parents=True, exist_ok=True)
    return dest


def _write_frame(path: Path, frame: pl.DataFrame, *, vault_root: Path, repo: Path | None) -> None:
    assert_forward_evidence_write(path, vault_root, repo=repo)
    buf = io.BytesIO()
    frame.write_parquet(buf)
    atomic_write_bytes(path, buf.getvalue(), overwrite=True)


def _write_meta(path: Path, payload: dict[str, Any], *, vault_root: Path, repo: Path | None) -> None:
    assert_forward_evidence_write(path, vault_root, repo=repo)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    atomic_write_bytes(path, text.encode("utf-8"), overwrite=True)


def fetch_to_forward_raw(
    session_date: date,
    *,
    extra_days: list[date],
    client: TushareClient | None = None,
    repo: Path | None = None,
) -> dict[str, Any]:
    client = client or TushareClient()
    vault = production_vault_root(repo=repo)
    vault.mkdir(parents=True, exist_ok=True)
    dest = raw_dir(repo=repo)
    calls: list[dict[str, Any]] = []
    failures: list[str] = []
    frames: dict[str, pl.DataFrame] = {}

    def record(api: str, params: dict[str, str], ok: bool, rows: int, error: str | None = None) -> None:
        item = {"api": api, "params": params, "ok": ok, "rows": rows, "root": "data/forward_evidence/raw"}
        if error:
            item["error"] = error
            failures.append(f"{api}:{error}")
        calls.append(item)

    def pull(api: str, params: dict[str, str], fields: str) -> pl.DataFrame | None:
        try:
            if api in {"daily", "adj_factor", "daily_basic"}:
                frame = client.query(api, params, fields)
                if frame.height >= 5000:
                    frame = client.query_paginated(api, params, fields, limit=4000, max_pages=8)
            else:
                frame = client.query(api, params, fields)
        except Exception as exc:
            record(api, params, False, 0, str(exc))
            return None
        record(api, params, True, int(frame.height))
        return frame

    cal = pull(
        "trade_cal",
        {"exchange": "SSE", "start_date": "20160101", "end_date": yyyymmdd(session_date)},
        CAL_FIELDS,
    )
    if cal is not None:
        frames["trade_cal"] = cal
        _write_frame(dest / "trade_cal.parquet", cal, vault_root=vault, repo=repo)

    basic_parts: list[pl.DataFrame] = []
    for status in ("L", "D", "P"):
        part = pull("stock_basic", {"list_status": status, "exchange": ""}, STOCK_BASIC_FIELDS)
        if part is not None and not part.is_empty():
            basic_parts.append(part)
    if basic_parts:
        basic = pl.concat(basic_parts, how="vertical_relaxed").unique("ts_code")
        frames["stock_basic"] = basic
        _write_frame(dest / "stock_basic.parquet", basic, vault_root=vault, repo=repo)

    days = sorted(set(extra_days + [session_date]))
    day_frames: dict[tuple[str, date], pl.DataFrame] = {}
    for day in days:
        ymd = yyyymmdd(day)
        existing_ok = all((dest / f"{api}_{ymd}.parquet").is_file() for api, _fields_spec in CROSS_SECTION_APIS)
        if existing_ok:
            for api, _fields_spec in CROSS_SECTION_APIS:
                frame = pl.read_parquet(dest / f"{api}_{ymd}.parquet")
                day_frames[(api, day)] = frame
                record(api, {"trade_date": ymd, "source": "existing_forward_raw"}, True, int(frame.height))
            continue
        for api, fields in CROSS_SECTION_APIS:
            field_str = _fields(fields)
            frame = pull(api, {"trade_date": ymd}, field_str)
            if frame is None:
                continue
            day_frames[(api, day)] = frame
            _write_frame(dest / f"{api}_{ymd}.parquet", frame, vault_root=vault, repo=repo)

    _write_meta(
        dest / "fetch_meta.json",
        {"session_date": session_date.isoformat(), "calls": calls, "failures": failures},
        vault_root=vault,
        repo=repo,
    )
    return {
        "calls": calls,
        "failures": failures,
        "frames": frames,
        "day_frames": day_frames,
        "wrote_research_cache": False,
    }


def load_existing_forward_raw(
    session_date: date,
    *,
    extra_days: list[date],
    repo: Path | None = None,
) -> dict[str, Any] | None:
    dest = production_vault_root(repo=repo) / "raw"
    days = sorted(set(list(extra_days) + [session_date]))
    needed = [dest / "trade_cal.parquet", dest / "stock_basic.parquet"]
    for day in days:
        ymd = yyyymmdd(day)
        for api, _fields_spec in CROSS_SECTION_APIS:
            needed.append(dest / f"{api}_{ymd}.parquet")
    if any(not path.is_file() for path in needed):
        return None
    frames = {
        "trade_cal": pl.read_parquet(dest / "trade_cal.parquet"),
        "stock_basic": pl.read_parquet(dest / "stock_basic.parquet"),
    }
    day_frames: dict[tuple[str, date], pl.DataFrame] = {}
    for day in days:
        ymd = yyyymmdd(day)
        for api, _fields_spec in CROSS_SECTION_APIS:
            day_frames[(api, day)] = pl.read_parquet(dest / f"{api}_{ymd}.parquet")
    failures: list[str] = []
    meta_path = dest / "fetch_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        failures = list(meta.get("failures") or [])
    return {
        "calls": [],
        "failures": failures,
        "frames": frames,
        "day_frames": day_frames,
        "wrote_research_cache": False,
        "from_existing_raw": True,
    }


def snapshots_from_fetch(
    session_date: date,
    payload: dict[str, Any],
    *,
    calendar_days: list[date],
) -> dict[tuple[str, date], SourceSnapshot]:
    frames: dict[str, pl.DataFrame] = payload["frames"]
    day_frames: dict[tuple[str, date], pl.DataFrame] = payload["day_frames"]
    cal_rows = frames["trade_cal"].to_dicts() if "trade_cal" in frames else []
    basic_rows = frames["stock_basic"].to_dicts() if "stock_basic" in frames else []
    snaps: dict[tuple[str, date], SourceSnapshot] = {}
    for day in calendar_days:
        snaps[("trade_cal", day)] = SourceSnapshot(
            "trade_cal",
            SOURCE_COMPLETE if cal_rows else SOURCE_FAILED,
            tuple(cal_rows),
            reason="" if cal_rows else "TRADE_CAL_MISSING",
        )
        snaps[("stock_basic", day)] = SourceSnapshot(
            "stock_basic",
            SOURCE_COMPLETE if basic_rows else SOURCE_FAILED,
            tuple(basic_rows),
            extra={"universe_mode": "MASTER_TABLE_RECONSTRUCTION"},
        )
        for name in ("daily", "adj_factor", "daily_basic", "stock_st", "suspend_d"):
            frame = day_frames.get((name, day))
            rows = frame.to_dicts() if frame is not None else []
            truncated = False
            status = SOURCE_COMPLETE if frame is not None else SOURCE_FAILED
            if name == "stock_st" and len(rows) >= STOCK_ST_ROW_CAP:
                truncated = True
                status = SOURCE_PARTIAL
            if name == "suspend_d" and len(rows) >= SUSPEND_D_ROW_CAP:
                truncated = True
                status = SOURCE_PARTIAL
            if name == "daily_basic" and frame is None:
                status = SOURCE_FAILED
            snaps[(name, day)] = SourceSnapshot(
                name,
                status,
                tuple(rows),
                truncated=truncated,
                reason="" if frame is not None else f"{name.upper()}_MISSING",
            )
    return snaps

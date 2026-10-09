"""Vendor-probe-before-write. Completeness must PASS before official market files."""

from __future__ import annotations

from datetime import date
from typing import Any, Callable, Protocol

from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.duji_local_daily_entry_v1.constants import STATUS_INCOMPLETE
from app.research.forward_evidence.completeness import evaluate_completeness
from app.research.forward_evidence.constants import GATE_PASS, SOURCE_COMPLETE, SOURCE_FAILED
from app.research.forward_evidence.data_provider import SourceSnapshot, SyntheticDataProvider
from app.research.tushare.fetch import (
    ADJ_FIELDS,
    CAL_FIELDS,
    DAILY_BASIC_FIELDS,
    DAILY_FIELDS,
    ST_FIELDS,
    STOCK_BASIC_FIELDS,
    SUSPEND_FIELDS,
)
from app.research.tushare.mapping import yyyymmdd

VendorQuery = Callable[[str, dict[str, str], str], Any]


class MarketVendor(Protocol):
    def query(self, api_name: str, params: dict[str, str] | None, fields: str) -> Any:
        ...


def _rows(frame: Any) -> list[dict[str, Any]]:
    if frame is None:
        return []
    if hasattr(frame, "to_dicts"):
        return list(frame.to_dicts())
    if isinstance(frame, list):
        return [row for row in frame if isinstance(row, dict)]
    return []


def _snapshot(name: str, rows: list[dict[str, Any]]) -> SourceSnapshot:
    return SourceSnapshot(
        name=name,
        status=SOURCE_COMPLETE if rows else SOURCE_FAILED,
        rows=tuple(rows),
        reason="" if rows else f"{name.upper()}_MISSING",
        extra={"universe_mode": "MASTER_TABLE_RECONSTRUCTION"} if name == "stock_basic" else {},
    )


def _query(vendor: Any, api: str, params: dict[str, str], fields: str) -> list[dict[str, Any]]:
    if callable(vendor) and not hasattr(vendor, "query"):
        frame = vendor(api, params, fields)
    else:
        frame = vendor.query(api, params, fields)
    return _rows(frame)


def probe_market_completeness(
    session: date,
    *,
    vendor: Any,
    write: bool = False,
) -> dict[str, Any]:
    """In-memory vendor probe. write=True is forbidden."""
    if write:
        raise PipelineStop("MARKET_PROBE_WRITE_FORBIDDEN", "probe must not write official market files")
    ymd = yyyymmdd(session)
    called: list[str] = []

    def pull(api: str, params: dict[str, str], fields: str) -> list[dict[str, Any]]:
        called.append(api)
        return _query(vendor, api, params, fields)

    cal = pull("trade_cal", {"exchange": "SSE", "start_date": "20160101", "end_date": ymd}, CAL_FIELDS)
    basic_parts: list[dict[str, Any]] = []
    for status in ("L", "D", "P"):
        basic_parts.extend(pull("stock_basic", {"list_status": status, "exchange": ""}, STOCK_BASIC_FIELDS))
    daily = pull("daily", {"trade_date": ymd}, DAILY_FIELDS)
    adj = pull("adj_factor", {"trade_date": ymd}, ADJ_FIELDS)
    basic = pull("daily_basic", {"trade_date": ymd}, ",".join(DAILY_BASIC_FIELDS) if isinstance(DAILY_BASIC_FIELDS, tuple) else DAILY_BASIC_FIELDS)
    st = pull("stock_st", {"trade_date": ymd}, ST_FIELDS)
    suspend = pull("suspend_d", {"trade_date": ymd}, SUSPEND_FIELDS)

    snaps = {
        ("trade_cal", session): _snapshot("trade_cal", cal),
        ("stock_basic", session): _snapshot("stock_basic", basic_parts),
        ("daily", session): _snapshot("daily", daily),
        ("adj_factor", session): _snapshot("adj_factor", adj),
        ("daily_basic", session): _snapshot("daily_basic", basic),
        ("stock_st", session): _snapshot("stock_st", st),
        ("suspend_d", session): _snapshot("suspend_d", suspend),
    }
    result = evaluate_completeness(
        session,
        SyntheticDataProvider(snaps),
        created_at="duji-local-daily-probe",
        code_hash="duji_local_daily_entry_v1",
        git_head="probe",
    )
    daily_n = int(result.get("daily_present") or 0)
    adj_n = int((result.get("adj_factor_count") if result.get("adj_factor_count") is not None else len(adj)) or 0)
    basic_n = int((result.get("daily_basic_count") if result.get("daily_basic_count") is not None else len(basic)) or 0)
    unknown = int(result.get("unknown_absence_count") or result.get("unknown_missing") or 0)
    universe = int(result.get("universe_count") or 0)
    suspensions = int(result.get("legitimate_absence_count") or 0)
    identity_ok = universe == 0 or (daily_n + suspensions == universe)
    complete = (
        str(result.get("status") or "") == GATE_PASS
        and daily_n > 0
        and adj_n > 0
        and basic_n > 0
        and unknown == 0
        and identity_ok
    )
    payload = {
        "status": "PASS" if complete else STATUS_INCOMPLETE,
        "session": session.isoformat(),
        "daily": daily_n,
        "daily_basic": basic_n,
        "adj_factor": adj_n,
        "unknown_missing": unknown,
        "universe_count": universe,
        "suspensions": suspensions,
        "identity_ok": identity_ok,
        "completeness": result.get("status"),
        "wrote_official_market_files": False,
        "vendor_apis": called,
        "fe_completeness": {
            k: result.get(k)
            for k in (
                "status",
                "daily_present",
                "unknown_absence_count",
                "legitimate_absence_count",
                "universe_count",
                "blocking_reasons",
            )
        },
    }
    if not complete:
        raise PipelineStop(
            STATUS_INCOMPLETE,
            (
                f"incomplete market session {session.isoformat()} "
                f"daily={daily_n} daily_basic={basic_n} adj_factor={adj_n} "
                f"unknown_missing={unknown} identity_ok={identity_ok}"
            ),
            **{k: v for k, v in payload.items() if k != "fe_completeness"},
        )
    return payload


def default_vendor() -> Any:
    from app.research.tushare.client import TushareClient

    return TushareClient()

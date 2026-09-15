"""suspend_d is an event table. Distinct S/R events are not duplicates."""
from __future__ import annotations

from datetime import date

from app.research.forward_evidence.completeness import (
    evaluate_completeness,
    has_identical_suspend_events,
    suspend_event_identity,
)
from app.research.forward_evidence.constants import (
    APPROVED_PRACTICAL_SPEC_HASH,
    APPROVED_S9_ENGINE_HASH,
    APPROVED_S9_SPEC_HASH,
    GATE_BLOCKED,
    GATE_PASS,
    SOURCE_COMPLETE,
)
from app.research.forward_evidence.data_provider import SourceSnapshot, SyntheticDataProvider
from app.research.forward_evidence.source_guards import s9_identity
from app.research.forward_evidence.suspend_semantics import classify_daily_suspend_coexistence

DAY = date(2026, 8, 19)
A = "000001.SZ"
B = "000002.SZ"
C = "600000.SH"
GAC = "601238.SH"
GAC_DAY = date(2026, 9, 15)


def _row_daily(symbol: str, day: date = DAY) -> dict:
    ymd = day.strftime("%Y%m%d")
    return {
        "ts_code": symbol,
        "trade_date": ymd,
        "open": 10.0,
        "high": 11.0,
        "low": 9.5,
        "close": 10.5,
        "vol": 1000.0,
        "amount": 80000.0,
    }


def _row_adj(symbol: str, day: date = DAY) -> dict:
    return {"ts_code": symbol, "trade_date": day.strftime("%Y%m%d"), "adj_factor": 1.0}


def _row_basic(symbol: str, list_date: str = "20100101") -> dict:
    return {"ts_code": symbol, "list_date": list_date, "delist_date": ""}


def _suspend(symbol: str, kind: str, timing: str | None, day: date = DAY) -> dict:
    return {
        "ts_code": symbol,
        "trade_date": day.strftime("%Y%m%d"),
        "suspend_type": kind,
        "suspend_timing": timing,
    }


def _snap(name: str, rows: list[dict], *, status: str = SOURCE_COMPLETE) -> SourceSnapshot:
    return SourceSnapshot(name=name, status=status, rows=tuple(rows))


def _snaps(
    *,
    day: date = DAY,
    traded: tuple[str, ...] = (A, C),
    listed: tuple[str, ...] = (A, B, C),
    suspend_rows: list[dict] | None = None,
    daily_rows: list[dict] | None = None,
    adj_rows: list[dict] | None = None,
    st_rows: list[dict] | None = None,
) -> dict[tuple[str, date], SourceSnapshot]:
    return {
        ("trade_cal", day): _snap(
            "trade_cal",
            [{"cal_date": day.strftime("%Y%m%d"), "is_open": 1}],
        ),
        ("stock_basic", day): _snap(
            "stock_basic",
            [_row_basic(sym) for sym in listed],
        ),
        ("daily", day): _snap("daily", daily_rows if daily_rows is not None else [_row_daily(sym, day) for sym in traded]),
        ("adj_factor", day): _snap(
            "adj_factor",
            adj_rows if adj_rows is not None else [_row_adj(sym, day) for sym in traded],
        ),
        ("daily_basic", day): _snap("daily_basic", []),
        ("stock_st", day): _snap("stock_st", st_rows or []),
        ("suspend_d", day): _snap("suspend_d", suspend_rows or []),
    }


def _eval(snaps: dict, day: date = DAY) -> dict:
    return evaluate_completeness(
        day,
        SyntheticDataProvider(snaps),
        created_at="2026-09-15T10:00:00+00:00",
        code_hash="suspend-event-identity-v1",
        git_head="suspend-event-identity-v1",
    )


def test_case_a_one_s_event_accepted() -> None:
    result = _eval(_snaps(suspend_rows=[_suspend(B, "S", None)]))
    assert result["status"] == GATE_PASS
    assert "DUPLICATE_SUSPEND_D_SYMBOL" not in result["blocking_reasons"]
    assert B in result["legitimate_absences"]


def test_case_b_one_r_event_existing_semantics() -> None:
    with_daily = _eval(_snaps(traded=(A, B, C), suspend_rows=[_suspend(B, "R", None)]))
    assert with_daily["status"] == GATE_PASS
    assert "DUPLICATE_SUSPEND_D_SYMBOL" not in with_daily["blocking_reasons"]
    assert B not in with_daily["legitimate_absences"]

    no_daily = _eval(_snaps(suspend_rows=[_suspend(B, "R", None)]))
    assert no_daily["status"] == GATE_BLOCKED
    assert "UNKNOWN_ABSENCE" in no_daily["blocking_reasons"]
    assert "DUPLICATE_SUSPEND_D_SYMBOL" not in no_daily["blocking_reasons"]


def test_case_c_s_plus_r_distinct_not_duplicate() -> None:
    rows = [_suspend(B, "S", None), _suspend(B, "R", None)]
    result = _eval(_snaps(suspend_rows=rows))
    assert "DUPLICATE_SUSPEND_D_SYMBOL" not in result["blocking_reasons"]
    assert result["status"] == GATE_PASS
    assert B in result["legitimate_absences"]
    assert classify_daily_suspend_coexistence(
        has_daily=False,
        suspend_rows=rows,
        suspend_complete=True,
    )["daily_class"] == "LEGITIMATE_ABSENCE"


def test_case_d_identical_s_plus_s_fails() -> None:
    result = _eval(_snaps(suspend_rows=[_suspend(B, "S", None), _suspend(B, "S", None)]))
    assert result["status"] == GATE_BLOCKED
    assert "DUPLICATE_SUSPEND_D_SYMBOL" in result["blocking_reasons"]


def test_case_e_identical_r_plus_r_fails() -> None:
    result = _eval(
        _snaps(
            traded=(A, B, C),
            suspend_rows=[_suspend(B, "R", None), _suspend(B, "R", "")],
        )
    )
    assert result["status"] == GATE_BLOCKED
    assert "DUPLICATE_SUSPEND_D_SYMBOL" in result["blocking_reasons"]


def test_case_f_same_type_different_timing_is_distinct() -> None:
    rows = [_suspend(B, "S", None), _suspend(B, "S", "09:30-10:00")]
    assert suspend_event_identity(rows[0]) != suspend_event_identity(rows[1])
    assert has_identical_suspend_events(rows) is False
    result = _eval(_snaps(suspend_rows=rows))
    assert "DUPLICATE_SUSPEND_D_SYMBOL" not in result["blocking_reasons"]
    assert result["status"] == GATE_PASS
    assert B in result["legitimate_absences"]


def test_case_g_other_dataset_duplicates_unchanged() -> None:
    daily = _eval(_snaps(daily_rows=[_row_daily(A), _row_daily(A), _row_daily(C)]))
    assert daily["status"] == GATE_BLOCKED
    assert "DUPLICATE_DAILY_SYMBOL" in daily["blocking_reasons"]

    adj = _eval(_snaps(adj_rows=[_row_adj(A), _row_adj(A), _row_adj(C)]))
    assert adj["status"] == GATE_BLOCKED
    assert "DUPLICATE_ADJ_FACTOR_SYMBOL" in adj["blocking_reasons"]

    st = _eval(
        _snaps(
            st_rows=[
                {"ts_code": A, "trade_date": DAY.strftime("%Y%m%d"), "type": "ST"},
                {"ts_code": A, "trade_date": DAY.strftime("%Y%m%d"), "type": "ST"},
            ]
        )
    )
    assert st["status"] == GATE_BLOCKED
    assert "DUPLICATE_STOCK_ST_SYMBOL" in st["blocking_reasons"] or "DUPLICATE_STOCK_ST" in st["blocking_reasons"]


def test_case_h_601238_20260915_legitimate_absence() -> None:
    rows = [
        _suspend(GAC, "R", None, GAC_DAY),
        _suspend(GAC, "S", None, GAC_DAY),
    ]
    snaps = _snaps(
        day=GAC_DAY,
        traded=(A, C),
        listed=(A, C, GAC),
        suspend_rows=rows,
    )
    result = _eval(snaps, GAC_DAY)
    assert "DUPLICATE_SUSPEND_D_SYMBOL" not in result["blocking_reasons"]
    assert result["status"] == GATE_PASS
    assert GAC in result["legitimate_absences"]
    assert result["unknown_absence_count"] == 0
    assert GAC not in result["unknown_absences"]
    assert classify_daily_suspend_coexistence(
        has_daily=False,
        suspend_rows=rows,
        suspend_complete=True,
    )["daily_class"] == "LEGITIMATE_ABSENCE"


def test_frozen_s9_practical_hashes_unchanged() -> None:
    ident = s9_identity()
    assert ident["s9_spec_hash"] == APPROVED_S9_SPEC_HASH
    assert ident["s9_engine_hash"] == APPROVED_S9_ENGINE_HASH
    assert ident["practical_spec_hash"] == APPROVED_PRACTICAL_SPEC_HASH

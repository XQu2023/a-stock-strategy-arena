"""Date resolution + CLI safety for Daily FE. Does not run a live session."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.constants import (
    APPROVED_PRACTICAL_SPEC_HASH,
    APPROVED_S9_ENGINE_HASH,
    APPROVED_S9_SPEC_HASH,
)
from app.research.forward_evidence.manual_live_session import (
    SessionDateError,
    main,
    parse_cli,
    require_official_session_date,
    resolve_session_date,
)
from app.research.forward_evidence.source_guards import require_s9_identity


def _calendar() -> TradingCalendar:
    rows = []
    opens = {
        date(2026, 9, 1),
        date(2026, 9, 2),
        date(2026, 9, 3),
        date(2026, 9, 4),
        date(2026, 9, 7),
        date(2026, 9, 8),
    }
    day = date(2026, 8, 31)
    while day <= date(2026, 9, 10):
        rows.append(
            {
                "cal_date": day.strftime("%Y%m%d"),
                "is_open": 1 if day in opens else 0,
            }
        )
        day = date.fromordinal(day.toordinal() + 1)
    return TradingCalendar(rows)


def test_help_does_not_execute_session(monkeypatch) -> None:
    called = {"run": 0}

    def boom(*_args, **_kwargs):
        called["run"] += 1
        raise AssertionError("live session must not run on --help")

    monkeypatch.setattr(
        "app.research.forward_evidence.manual_live_session.run_session",
        boom,
    )
    monkeypatch.setattr(
        "app.research.forward_evidence.manual_live_session._run",
        boom,
    )
    with pytest.raises(SystemExit) as excinfo:
        parse_cli(["--help"])
    assert excinfo.value.code == 0
    assert called["run"] == 0

    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0
    assert called["run"] == 0


def _stale_calendar() -> TradingCalendar:
    """Official stored calendar that has not yet been refreshed past 2026-09-03."""
    rows = []
    opens = {date(2026, 9, 1), date(2026, 9, 2), date(2026, 9, 3)}
    day = date(2026, 8, 31)
    while day <= date(2026, 9, 3):
        rows.append(
            {
                "cal_date": day.strftime("%Y%m%d"),
                "is_open": 1 if day in opens else 0,
            }
        )
        day = date.fromordinal(day.toordinal() + 1)
    return TradingCalendar(rows)


def test_explicit_session_date_2026_09_04() -> None:
    resolved = resolve_session_date(
        "2026-09-04",
        calendar=_calendar(),
        completed_as_of=date(2026, 9, 4),
    )
    assert resolved == date(2026, 9, 4)


def test_explicit_completed_date_defers_when_stored_calendar_is_stale() -> None:
    resolved = resolve_session_date(
        "2026-09-04",
        calendar=_stale_calendar(),
        completed_as_of=date(2026, 9, 4),
    )
    assert resolved == date(2026, 9, 4)


def test_default_does_not_invent_a_day_missing_from_calendar() -> None:
    assert resolve_session_date(
        None,
        calendar=_stale_calendar(),
        completed_as_of=date(2026, 9, 4),
    ) == date(2026, 9, 3)


def test_future_date_blocks_even_without_calendar() -> None:
    with pytest.raises(SessionDateError) as excinfo:
        resolve_session_date(
            "2026-09-08",
            calendar=None,
            completed_as_of=date(2026, 9, 4),
            repo=Path("/tmp/duji-fe-date-no-cal-future"),
        )
    assert excinfo.value.code == "FUTURE_SESSION"


def test_post_fetch_unknown_or_closed_date_blocks() -> None:
    with pytest.raises(SessionDateError) as excinfo:
        require_official_session_date(
            date(2026, 9, 4),
            _stale_calendar(),
            completed_as_of=date(2026, 9, 4),
        )
    assert excinfo.value.code == "CALENDAR_UNKNOWN_DATE"
    with pytest.raises(SessionDateError) as excinfo:
        require_official_session_date(
            date(2026, 9, 5),
            _calendar(),
            completed_as_of=date(2026, 9, 5),
        )
    assert excinfo.value.code == "NON_TRADING_DATE"
    require_official_session_date(
        date(2026, 9, 4),
        _calendar(),
        completed_as_of=date(2026, 9, 4),
    )


def test_default_resolves_latest_completed_trading_session() -> None:
    cal = _calendar()
    assert resolve_session_date(
        None,
        calendar=cal,
        completed_as_of=date(2026, 9, 4),
    ) == date(2026, 9, 4)
    assert resolve_session_date(
        None,
        calendar=cal,
        completed_as_of=date(2026, 9, 5),
    ) == date(2026, 9, 4)
    assert resolve_session_date(
        None,
        calendar=cal,
        completed_as_of=date(2026, 9, 6),
    ) == date(2026, 9, 4)


def test_future_date_blocks() -> None:
    with pytest.raises(SessionDateError) as excinfo:
        resolve_session_date(
            "2026-09-08",
            calendar=_calendar(),
            completed_as_of=date(2026, 9, 4),
        )
    assert excinfo.value.code == "FUTURE_SESSION"


def test_non_trading_date_blocks() -> None:
    with pytest.raises(SessionDateError) as excinfo:
        resolve_session_date(
            "2026-09-05",
            calendar=_calendar(),
            completed_as_of=date(2026, 9, 5),
        )
    assert excinfo.value.code == "NON_TRADING_DATE"


def test_missing_calendar_blocks_default() -> None:
    with pytest.raises(SessionDateError) as excinfo:
        resolve_session_date(
            None,
            calendar=None,
            completed_as_of=date(2026, 9, 4),
            repo=Path("/tmp/duji-fe-date-missing-cal"),
        )
    assert excinfo.value.code == "CALENDAR_UNAVAILABLE"


def test_existing_committed_session_is_not_rewritten(tmp_path: Path, monkeypatch) -> None:
    from app.research.forward_evidence.manual_live_session import existing_committed_session, run_session

    session = date(2026, 9, 4)
    commit = (
        tmp_path
        / "data"
        / "forward_evidence"
        / "sessions"
        / "2026-09-04"
        / "FE-2026-09-04"
        / "COMMIT.json"
    )
    commit.parent.mkdir(parents=True)
    commit.write_text('{"session_id":"FE-2026-09-04","session_date":"2026-09-04"}\n', encoding="utf-8")
    assert existing_committed_session(tmp_path, session) is True

    ran = {"n": 0}

    def boom(*_args, **_kwargs):
        ran["n"] += 1
        raise AssertionError("must not rescore a committed session")

    monkeypatch.setattr(
        "app.research.forward_evidence.manual_live_session._execute_session",
        boom,
    )
    code = run_session(tmp_path, session)
    assert code != 0
    assert ran["n"] == 0


def test_date_resolution_does_not_change_s9_practical_hashes() -> None:
    before = require_s9_identity()
    resolve_session_date(
        "2026-09-04",
        calendar=_calendar(),
        completed_as_of=date(2026, 9, 4),
    )
    after = require_s9_identity()
    assert before["s9_spec_hash"] == after["s9_spec_hash"] == APPROVED_S9_SPEC_HASH
    assert before["s9_engine_hash"] == after["s9_engine_hash"] == APPROVED_S9_ENGINE_HASH
    assert before["practical_spec_hash"] == after["practical_spec_hash"] == APPROVED_PRACTICAL_SPEC_HASH

"""Deterministic Forward Evidence lifecycle. Zero LLM. Frozen rules only."""
from __future__ import annotations

import subprocess
from datetime import date
from pathlib import Path
from typing import Any

from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.completeness import evaluate_completeness
from app.research.forward_evidence.constants import (
    APPROVED_D2_03_SPEC_HASH,
    APPROVED_D2_10_SPEC_HASH,
    APPROVED_PRACTICAL_SPEC_HASH,
    APPROVED_S9_ENGINE_HASH,
    APPROVED_S9_SPEC_HASH,
    DIAGNOSTIC_HORIZON,
    DISCOVERY_CUTOFF,
    ENTRY_RULE,
    EVENT_STAGED,
    GATE_PASS,
    OUTCOME_HORIZON,
    RUN_BLOCKED,
    SESSION_ACCEPTED,
    SESSION_INVALIDATED,
    SPEC_D2_03,
    SPEC_D2_10,
)
from app.research.forward_evidence.data_provider import ForwardEvidenceDataProvider
from app.research.forward_evidence.diagnostics import compute_d3_diagnostics
from app.research.forward_evidence.hashes import sha256_canonical
from app.research.forward_evidence.isolation import IsolationError
from app.research.forward_evidence.market_view import (
    HistoricalBarReader,
    TemporaryScoringView,
    build_temporary_scoring_view,
)
from app.research.forward_evidence.outcomes import compute_d20_outcome
from app.research.forward_evidence.paths import production_vault_root
from app.research.forward_evidence.raw_root import research_visible_cutoff_unchanged
from app.research.forward_evidence.s9_identity import FrozenS9SignalComputer, SignalComputer
from app.research.forward_evidence.session import ForwardEvidenceSession
from app.research.forward_evidence.source_guards import (
    SourceGuardError,
    require_d2_identity,
    require_protected_clean,
    require_s9_identity,
    snapshot_protected,
)
from app.research.forward_evidence.vault import ForwardEvidenceVault


def _git_head(repo: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def _session_stamp(day: date, suffix: str) -> str:
    return f"{day.isoformat()}T{suffix}+08:00"


def _calendar_from_provider(provider: ForwardEvidenceDataProvider, days: list[date]) -> TradingCalendar:
    rows: list[dict[str, Any]] = []
    seen: set[date] = set()
    for day in days:
        snap = provider.load_source("trade_cal", day)
        for row in snap.rows:
            rows.append(row)
        seen.add(day)
    return TradingCalendar(rows)


def _accepted_events(vault: ForwardEvidenceVault) -> list[dict[str, Any]]:
    accepted = vault.accepted_hashes()
    out: list[dict[str, Any]] = []
    for path in vault.iter_event_files():
        event = vault.load_event_file(path)
        if event["content_sha256"] in accepted:
            out.append(event)
    return out


class DeterministicForwardEvidenceRunner:
    """market data → completeness → frozen S9 → lifecycle → integrity → commit."""

    def __init__(
        self,
        vault: ForwardEvidenceVault,
        provider: ForwardEvidenceDataProvider,
        *,
        repo: Path,
        signal_computer: SignalComputer | None = None,
        historical: HistoricalBarReader | None = None,
        calendar_days: list[date] | None = None,
        allow_production_vault: bool = False,
        code_hash: str = "forward-evidence-d1",
        git_head: str | None = None,
    ) -> None:
        self.vault = vault
        self.provider = provider
        self.repo = repo
        self.historical = historical
        self.calendar_days = list(calendar_days or [])
        self.allow_production_vault = allow_production_vault
        self.code_hash = code_hash
        self.git_head = git_head or _git_head(repo)
        self.signal_computer = signal_computer
        self._completeness: dict[date, dict[str, Any]] = {}
        self._view: TemporaryScoringView | None = None

    def _completeness_of(self, day: date) -> dict[str, Any]:
        if day not in self._completeness:
            self._completeness[day] = evaluate_completeness(
                day,
                self.provider,
                created_at=_session_stamp(day, "15:00:00"),
                code_hash=self.code_hash,
                git_head=self.git_head,
            )
        return self._completeness[day]

    def _session_pass(self, day: date) -> bool:
        result = self._completeness_of(day)
        return result.get("status") == GATE_PASS and bool(result.get("is_trading_session"))

    def _result(
        self,
        session_date: date,
        *,
        completeness: str,
        session_status: str,
        integrity: str,
        violations: list[str],
        counts: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        counts = counts or {}
        return {
            "session_date": session_date.isoformat(),
            "completeness": completeness,
            "new_signals": counts.get("new_signals", 0),
            "new_entries": counts.get("new_entries", 0),
            "new_diagnostics_d2_10": counts.get("new_diagnostics_d2_10", 0),
            "new_diagnostics_d2_03": counts.get("new_diagnostics_d2_03", 0),
            "new_outcomes": counts.get("new_outcomes", 0),
            "pending_d1": counts.get("pending_d1", 0),
            "pending_d3": counts.get("pending_d3", 0),
            "pending_d20": counts.get("pending_d20", 0),
            "revisions": counts.get("revisions", 0),
            "integrity": integrity,
            "violations": list(violations),
            "session_status": session_status,
            "zero_llm": True,
        }

    def run(self, session_date: date, *, crash_before_commit: bool = False) -> dict[str, Any]:
        violations: list[str] = []
        if not research_visible_cutoff_unchanged():
            return self._result(
                session_date,
                completeness="BLOCKED",
                session_status=RUN_BLOCKED,
                integrity=RUN_BLOCKED,
                violations=["RESEARCH_CUTOFF_MUTATED"],
            )
        try:
            if self.vault.root == production_vault_root(repo=self.repo).resolve() and not self.allow_production_vault:
                raise IsolationError("production vault writes are forbidden in D1")
        except IsolationError as exc:
            return self._result(
                session_date,
                completeness="BLOCKED",
                session_status=RUN_BLOCKED,
                integrity=RUN_BLOCKED,
                violations=[str(exc)],
            )
        try:
            before = require_protected_clean(repo=self.repo)
            s9 = require_s9_identity(repo=self.repo)
            d2 = require_d2_identity()
        except SourceGuardError as exc:
            return self._result(
                session_date,
                completeness="BLOCKED",
                session_status=RUN_BLOCKED,
                integrity=RUN_BLOCKED,
                violations=[str(exc)],
            )
        completeness = self._completeness_of(session_date)
        calendar = _calendar_from_provider(self.provider, self.calendar_days or [session_date])
        view = build_temporary_scoring_view(
            session_date=session_date,
            provider=self.provider,
            historical=self.historical,
            calendar_days=list(calendar.trading_days),
        )
        self._view = view
        if view.research_writes != 0:
            return self._result(
                session_date,
                completeness=completeness["status"],
                session_status=RUN_BLOCKED,
                integrity=RUN_BLOCKED,
                violations=["RESEARCH_CACHE_WRITE"],
            )
        session_id = f"FE-{session_date.isoformat()}"
        if self.vault.session_status(session_id, session_date.isoformat()) == SESSION_ACCEPTED:
            return self._accepted_result(session_date, completeness)
        session = ForwardEvidenceSession(
            self.vault,
            session_id=session_id,
            session_date=session_date.isoformat(),
            code_hash=self.code_hash,
            git_head=self.git_head,
            created_at=_session_stamp(session_date, "00:00:00"),
        )
        source_hash = sha256_canonical(completeness["source_hashes"])
        session.open()
        if completeness["status"] == GATE_PASS:
            session.record(
                {
                    "event_type": "SOURCE_SNAPSHOT_RECORDED",
                    "created_at": _session_stamp(session_date, "00:00:02"),
                    "signal_date": session_date.isoformat(),
                    "symbol": "",
                    "spec_id": "SOURCE-SNAPSHOT",
                    "spec_hash": source_hash,
                    "source_snapshot_hash": source_hash,
                    "observation_time": _session_stamp(session_date, "00:00:02"),
                    "values": {
                        "source_hashes": completeness.get("source_hashes") or {},
                        "source_statuses": completeness.get("source_statuses") or {},
                        "evaluation": "FIRST_SEEN",
                    },
                    "previous_event_id": None,
                    "status": EVENT_STAGED,
                }
            )
        counts = {
            "new_signals": 0,
            "new_entries": 0,
            "new_diagnostics_d2_10": 0,
            "new_diagnostics_d2_03": 0,
            "new_outcomes": 0,
            "revisions": 0,
        }
        if completeness["status"] != GATE_PASS:
            session.record(
                {
                    "event_type": "DATA_QUALITY_FAILED",
                    "created_at": _session_stamp(session_date, "00:00:01"),
                    "signal_date": session_date.isoformat(),
                    "symbol": "",
                    "spec_id": "",
                    "spec_hash": "",
                    "source_snapshot_hash": source_hash,
                    "observation_time": _session_stamp(session_date, "00:00:01"),
                    "values": {"blocking_reasons": completeness.get("blocking_reasons") or []},
                    "previous_event_id": None,
                    "status": EVENT_STAGED,
                }
            )
        elif completeness.get("is_trading_session"):
            computer = self.signal_computer or FrozenS9SignalComputer(repo=self.repo)
            universe = list((completeness.get("universe") or {}).get("expected_symbols") or [])
            present = set(universe) - set(completeness.get("legitimate_absences") or [])
            signals = computer.score_session(
                session_date,
                universe=sorted(present),
                view=view,
                calendar=calendar,
            )
            for row in signals:
                if self._has_event(
                    session,
                    event_type="SIGNAL_RECORDED",
                    signal_date=session_date.isoformat(),
                    symbol=row["symbol"],
                ):
                    continue
                session.record(
                    {
                        "event_type": "SIGNAL_RECORDED",
                        "created_at": _session_stamp(session_date, "15:00:00"),
                        "signal_date": session_date.isoformat(),
                        "symbol": row["symbol"],
                        "spec_id": "S9-PRACTICAL-V1",
                        "spec_hash": APPROVED_S9_SPEC_HASH,
                        "source_snapshot_hash": source_hash,
                        "observation_time": _session_stamp(session_date, "15:00:00"),
                        "values": {
                            "signal_date": session_date.isoformat(),
                            "symbol": row["symbol"],
                            "s9_spec_hash": s9["s9_spec_hash"],
                            "engine_hash": s9["s9_engine_hash"],
                            "practical_spec_hash": s9["practical_spec_hash"],
                            "approved_s9_spec_hash": APPROVED_S9_SPEC_HASH,
                            "approved_engine_hash": APPROVED_S9_ENGINE_HASH,
                            "approved_practical_spec_hash": APPROVED_PRACTICAL_SPEC_HASH,
                            "source_snapshot_hash": source_hash,
                            "code_hash": self.code_hash,
                            "git_head": self.git_head,
                            "entry_rule": ENTRY_RULE,
                            "discovery_cutoff": DISCOVERY_CUTOFF.isoformat(),
                        },
                        "previous_event_id": None,
                        "status": EVENT_STAGED,
                    }
                )
                counts["new_signals"] += 1
        pending = self._process_pending(session, session_date, calendar, view, source_hash, counts)
        session.commit(
            committed_at=_session_stamp(session_date, "15:00:01"),
            crash_before_commit=crash_before_commit,
        )
        after = snapshot_protected(repo=self.repo)
        if after != before:
            return self._result(
                session_date,
                completeness=completeness["status"],
                session_status=SESSION_INVALIDATED,
                integrity=SESSION_INVALIDATED,
                violations=["PROTECTED_FINGERPRINT_CHANGED"],
                counts={**counts, **pending},
            )
        return self._result(
            session_date,
            completeness=completeness["status"],
            session_status=SESSION_ACCEPTED,
            integrity="OK",
            violations=violations,
            counts={**counts, **pending},
        )

    def _known_signals(self, session: ForwardEvidenceSession) -> list[dict[str, Any]]:
        seen: dict[tuple[str, str], dict[str, Any]] = {}
        for event in _accepted_events(self.vault) + list(session._events):
            if event.get("event_type") != "SIGNAL_RECORDED":
                continue
            key = (str(event.get("signal_date")), str(event.get("symbol")))
            seen[key] = event
        return list(seen.values())

    def _has_event(
        self,
        session: ForwardEvidenceSession,
        *,
        event_type: str,
        signal_date: str,
        symbol: str,
        spec_id: str = "",
    ) -> dict[str, Any] | None:
        for event in _accepted_events(self.vault) + list(session._events):
            if (
                event.get("event_type") == event_type
                and event.get("signal_date") == signal_date
                and event.get("symbol") == symbol
                and (not spec_id or event.get("spec_id") == spec_id)
            ):
                return event
        return None

    def _accepted_result(self, session_date: date, completeness: dict[str, Any]) -> dict[str, Any]:
        pending = {"pending_d1": 0, "pending_d3": 0, "pending_d20": 0}
        return self._result(
            session_date,
            completeness=completeness["status"],
            session_status=SESSION_ACCEPTED,
            integrity="OK",
            violations=[],
            counts=pending,
        )

    def _process_pending(
        self,
        session: ForwardEvidenceSession,
        as_of: date,
        calendar: TradingCalendar,
        view: TemporaryScoringView,
        source_hash: str,
        counts: dict[str, int],
    ) -> dict[str, int]:
        pending_d1 = pending_d3 = pending_d20 = 0
        for signal in self._known_signals(session):
            signal_date = date.fromisoformat(str(signal["signal_date"]))
            symbol = str(signal["symbol"])
            entry = self._has_event(
                session, event_type="ENTRY_RECORDED", signal_date=signal["signal_date"], symbol=symbol,
            )
            if entry is None:
                d1 = calendar.offset(signal_date, 1)
                if d1 is None or d1 > as_of or not self._session_pass(d1):
                    pending_d1 += 1
                else:
                    raw_bar = view.get(symbol, d1)
                    adj_open = view.adj_open(symbol, d1)
                    if raw_bar is None or adj_open is None:
                        pending_d1 += 1
                    else:
                        session.record(
                            {
                                "event_type": "ENTRY_RECORDED",
                                "created_at": _session_stamp(d1, "15:00:00"),
                                "signal_date": signal["signal_date"],
                                "symbol": symbol,
                                "spec_id": "S9-ENTRY-D1-OPEN",
                                "spec_hash": APPROVED_S9_SPEC_HASH,
                                "source_snapshot_hash": source_hash,
                                "observation_time": _session_stamp(d1, "15:00:00"),
                                "values": {
                                    "signal_date": signal["signal_date"],
                                    "entry_session": d1.isoformat(),
                                    "symbol": symbol,
                                    "raw_open": raw_bar.open,
                                    "adj_open": adj_open,
                                    "entry_rule": ENTRY_RULE,
                                    "source_hash": source_hash,
                                    "observation_time": _session_stamp(d1, "15:00:00"),
                                },
                                "previous_event_id": None,
                                "status": EVENT_STAGED,
                            }
                        )
                        counts["new_entries"] += 1
                        entry = self._has_event(
                            session,
                            event_type="ENTRY_RECORDED",
                            signal_date=signal["signal_date"],
                            symbol=symbol,
                        )
            d3 = calendar.offset(signal_date, DIAGNOSTIC_HORIZON)
            has_d210 = self._has_event(
                session,
                event_type="DIAGNOSTIC_RECORDED",
                signal_date=signal["signal_date"],
                symbol=symbol,
                spec_id=SPEC_D2_10,
            )
            has_d203 = self._has_event(
                session,
                event_type="DIAGNOSTIC_RECORDED",
                signal_date=signal["signal_date"],
                symbol=symbol,
                spec_id=SPEC_D2_03,
            )
            if has_d210 is None or has_d203 is None:
                if d3 is None or d3 > as_of or not self._session_pass(d3):
                    pending_d3 += 1
                else:
                    diags = compute_d3_diagnostics(
                        symbol=symbol, signal_date=signal_date, calendar=calendar, view=view,
                    )
                    if diags is None:
                        pending_d3 += 1
                    else:
                        for item in diags:
                            if self._has_event(
                                session,
                                event_type="DIAGNOSTIC_RECORDED",
                                signal_date=signal["signal_date"],
                                symbol=symbol,
                                spec_id=item["spec_id"],
                            ):
                                continue
                            session.record(
                                {
                                    "event_type": "DIAGNOSTIC_RECORDED",
                                    "created_at": _session_stamp(d3, "15:00:00"),
                                    "signal_date": signal["signal_date"],
                                    "symbol": symbol,
                                    "spec_id": item["spec_id"],
                                    "spec_hash": item["spec_hash"],
                                    "source_snapshot_hash": source_hash,
                                    "observation_time": _session_stamp(d3, "15:00:00"),
                                    "values": {
                                        "spec_id": item["spec_id"],
                                        "spec_hash": item["spec_hash"],
                                        "value": item["value"],
                                        "expected_direction": item["expected_direction"],
                                        "approved_d2_10_hash": APPROVED_D2_10_SPEC_HASH,
                                        "approved_d2_03_hash": APPROVED_D2_03_SPEC_HASH,
                                        "source_snapshot_hashes": [source_hash],
                                        "observation_time": _session_stamp(d3, "15:00:00"),
                                        "exit_action": False,
                                        "early_late_included": False,
                                    },
                                    "previous_event_id": None,
                                    "status": EVENT_STAGED,
                                }
                            )
                            if item["spec_id"] == SPEC_D2_10:
                                counts["new_diagnostics_d2_10"] += 1
                            else:
                                counts["new_diagnostics_d2_03"] += 1
            outcome = self._has_event(
                session, event_type="OUTCOME_RECORDED", signal_date=signal["signal_date"], symbol=symbol,
            )
            if outcome is None:
                d20 = calendar.offset(signal_date, OUTCOME_HORIZON)
                entry = entry or self._has_event(
                    session, event_type="ENTRY_RECORDED", signal_date=signal["signal_date"], symbol=symbol,
                )
                if d20 is None or d20 > as_of or not self._session_pass(d20) or entry is None:
                    pending_d20 += 1
                else:
                    computed = compute_d20_outcome(
                        symbol=symbol,
                        signal_date=signal_date,
                        entry_open=float(entry["values"]["adj_open"]),
                        calendar=calendar,
                        view=view,
                    )
                    if computed is None:
                        pending_d20 += 1
                    else:
                        session.record(
                            {
                                "event_type": "OUTCOME_RECORDED",
                                "created_at": _session_stamp(d20, "15:00:00"),
                                "signal_date": signal["signal_date"],
                                "symbol": symbol,
                                "spec_id": "S9-OUTCOME-D20",
                                "spec_hash": APPROVED_S9_SPEC_HASH,
                                "source_snapshot_hash": source_hash,
                                "observation_time": _session_stamp(d20, "15:00:00"),
                                "values": computed,
                                "previous_event_id": None,
                                "status": EVENT_STAGED,
                            }
                        )
                        counts["new_outcomes"] += 1
        return {"pending_d1": pending_d1, "pending_d3": pending_d3, "pending_d20": pending_d20}

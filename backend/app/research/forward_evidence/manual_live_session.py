"""Human-supervised production Forward Evidence session. Zero LLM. No research writes."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from app.market_time import cn_today
from app.research.arena.s9_forward_oos_cache_update import (
    cross_section_params,
    latest_completed_session_as_of,
)
from app.research.autonomous.constants import RESEARCH_CUTOFF
from app.research.autonomous.manifest import fingerprint_artifacts, manifest_violations
from app.research.forward_evidence.calendar_index import TradingCalendar
from app.research.forward_evidence.completeness import evaluate_completeness
from app.research.forward_evidence.constants import (
    APPROVED_D2_03_SPEC_HASH,
    APPROVED_D2_10_SPEC_HASH,
    APPROVED_PRACTICAL_SPEC_HASH,
    APPROVED_S9_ENGINE_HASH,
    APPROVED_S9_SPEC_HASH,
    DISCOVERY_CUTOFF,
    FORWARD_RAW_RELATIVE,
    GATE_PASS,
    OLD_OOS_DATES,
    PROTECTED_OOS_RELATIVE,
    RESEARCH_TUSHARE_RELATIVE,
    SESSION_ACCEPTED,
    SOURCE_COMPLETE,
    SOURCE_FAILED,
)
from app.research.forward_evidence.data_provider import SourceSnapshot, SyntheticDataProvider
from app.research.forward_evidence.hashes import sha256_file
from app.research.forward_evidence.live_fetch import (
    fetch_to_forward_raw,
    load_existing_forward_raw,
    snapshots_from_fetch,
)
from app.research.forward_evidence.live_s9 import FrozenOosPathSignalComputer
from app.research.duji_strength_evidence_contract_v1.contract import apply_strength_contract
from app.research.duji_strength_evidence_contract_v1.errors import StrengthEvidenceError
from app.research.forward_evidence.paths import production_vault_root, repo_root
from app.research.forward_evidence.runner import DeterministicForwardEvidenceRunner
from app.research.forward_evidence.source_guards import require_d2_identity, require_s9_identity
from app.research.tushare.cache import cache_key, default_cache_root
from app.research.tushare.client import TokenMissingError
from app.research.tushare.fetch import ADJ_FIELDS, DAILY_BASIC_FIELDS, DAILY_FIELDS, ST_FIELDS
from app.research.tushare.mapping import parse_tushare_date
from app.research.forward_evidence.vault import ForwardEvidenceVault

HEARTBEAT = Path("/tmp/fe_live_heartbeat.json")
DONE = Path("/tmp/fe_live_done.json")
YESTERDAY_SIGNALS = ()


class SessionDateError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def parse_cli(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="manual_live_session",
        description="Daily Forward Evidence session. Importing this module does not run a session.",
    )
    parser.add_argument(
        "--session-date",
        default=None,
        help="Completed A-share trading session YYYY-MM-DD. Default: latest completed trading day.",
    )
    return parser.parse_args(argv)


def load_official_trade_calendar(repo: Path | None) -> TradingCalendar | None:
    if repo is None:
        return None
    raw_root = repo / FORWARD_RAW_RELATIVE
    candidates = [raw_root / "trade_cal.parquet"]
    if raw_root.is_dir():
        candidates.extend(sorted(raw_root.rglob("trade_cal.parquet"), reverse=True))
    seen: set[Path] = set()
    for path in candidates:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            rows = pl.read_parquet(path).to_dicts()
        except Exception:
            continue
        if not rows:
            continue
        calendar = TradingCalendar(rows)
        if calendar.trading_days:
            return calendar
    return None


def latest_completed_trading_session(
    *,
    calendar: TradingCalendar | None = None,
    completed_as_of: date | None = None,
    repo: Path | None = None,
) -> date:
    cal = calendar if calendar is not None else load_official_trade_calendar(repo)
    if cal is None:
        raise SessionDateError("CALENDAR_UNAVAILABLE", "official trade calendar is unavailable")
    bound = completed_as_of if completed_as_of is not None else latest_completed_session_as_of()
    candidates = [day for day in cal.trading_days if day <= bound]
    if not candidates:
        raise SessionDateError("NO_COMPLETED_TRADING_SESSION", "no completed trading session on official calendar")
    return candidates[-1]


def require_official_session_date(
    session_date: date,
    calendar: TradingCalendar,
    *,
    completed_as_of: date | None = None,
) -> date:
    """Fail-closed proof that session_date is a completed open day on official calendar."""
    trading = calendar.is_trading(session_date)
    if trading is None:
        raise SessionDateError("CALENDAR_UNKNOWN_DATE", f"{session_date.isoformat()} is missing from official calendar")
    if trading is False:
        raise SessionDateError("NON_TRADING_DATE", f"{session_date.isoformat()} is not a trading session")
    bound = completed_as_of if completed_as_of is not None else latest_completed_session_as_of()
    if session_date > bound:
        raise SessionDateError("FUTURE_SESSION", f"{session_date.isoformat()} is not a completed session")
    return session_date


def resolve_session_date(
    explicit: str | None,
    *,
    calendar: TradingCalendar | None = None,
    completed_as_of: date | None = None,
    repo: Path | None = None,
) -> date:
    cal = calendar if calendar is not None else load_official_trade_calendar(repo)
    if explicit:
        try:
            day = date.fromisoformat(explicit)
        except ValueError as exc:
            raise SessionDateError("INVALID_DATE", f"invalid --session-date {explicit!r}") from exc
        bound = completed_as_of if completed_as_of is not None else latest_completed_session_as_of()
        if day > bound:
            raise SessionDateError("FUTURE_SESSION", f"{day.isoformat()} is not a completed session")
        if cal is not None:
            trading = cal.is_trading(day)
            if trading is False:
                raise SessionDateError("NON_TRADING_DATE", f"{day.isoformat()} is not a trading session")
            # Missing row: stored calendar is stale. Do not weekday-guess.
            # Official trade_cal is refreshed during live fetch, then required.
        return day
    return latest_completed_trading_session(
        calendar=cal,
        completed_as_of=completed_as_of,
        repo=repo,
    )


def history_days_for(session_date: date, calendar: TradingCalendar) -> list[date]:
    start = DISCOVERY_CUTOFF + timedelta(days=1)
    return [
        day
        for day in calendar.trading_days
        if start <= day < session_date and day not in OLD_OOS_DATES
    ]


def existing_committed_session(repo: Path, session_date: date) -> bool:
    session_id = f"FE-{session_date.isoformat()}"
    commit = (
        repo
        / "data"
        / "forward_evidence"
        / "sessions"
        / session_date.isoformat()
        / session_id
        / "COMMIT.json"
    )
    return commit.is_file()


def _rss_mb() -> float:
    try:
        raw = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip().split()[0]
        return int(raw) / 1024.0
    except (OSError, ValueError, IndexError):
        return 0.0


def _heartbeat(stage: str, **extra: Any) -> None:
    payload = {"stage": stage, "rss_mb": round(_rss_mb(), 1), **extra}
    HEARTBEAT.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def _parquet_count(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(1 for path in root.rglob("*.parquet") if path.is_file())


def _oos_hashes(repo: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in PROTECTED_OOS_RELATIVE:
        path = repo / rel
        out[rel] = sha256_file(path) if path.is_file() else "MISSING"
    return out


def _token_available() -> bool:
    return bool((os.environ.get("TUSHARE_TOKEN") or "").strip())


def _cache_frame(api: str, day: date, fields: str | tuple[str, ...]) -> pl.DataFrame | None:
    path = default_cache_root() / "raw" / f"{cache_key(api, cross_section_params(day), fields)}.parquet"
    if not path.is_file():
        return None
    return pl.read_parquet(path)


def _frame_snapshot(name: str, frame: pl.DataFrame | None) -> SourceSnapshot:
    if frame is None:
        return SourceSnapshot(name, SOURCE_FAILED, (), reason=f"{name.upper()}_CACHE_MISSING")
    return SourceSnapshot(name, SOURCE_COMPLETE, tuple(frame.to_dicts()))


def _open_days(cal: pl.DataFrame, start: date, end: date) -> list[date]:
    days: list[date] = []
    has_open = "is_open" in cal.columns
    for row in cal.iter_rows(named=True):
        if has_open and row.get("is_open") not in {1, "1"}:
            continue
        parsed = parse_tushare_date(row.get("cal_date"))
        if parsed is None or parsed < start or parsed > end:
            continue
        days.append(parsed)
    return sorted(set(days))


def _yesterday_d1_rows(vault: ForwardEvidenceVault, names: dict[str, str], session_pass: bool) -> list[dict[str, Any]]:
    accepted = vault.accepted_hashes()
    entries: dict[str, dict[str, Any]] = {}
    for path in vault.iter_event_files():
        event = vault.load_event_file(path)
        if event.get("event_type") != "ENTRY_RECORDED":
            continue
        if event.get("signal_date") != "2026-09-02":
            continue
        if event["content_sha256"] not in accepted and event.get("status") != "ACCEPTED":
            # include newly written staged entries from this session before/after commit
            pass
        entries[str(event.get("symbol"))] = event
    rows: list[dict[str, Any]] = []
    for ts_code, fallback_name in YESTERDAY_SIGNALS:
        event = entries.get(ts_code)
        name = names.get(ts_code) or fallback_name
        if event is not None:
            values = event.get("values") or {}
            rows.append(
                {
                    "ts_code": ts_code,
                    "name": name,
                    "signal_date": "2026-09-02",
                    "entry_session": values.get("entry_session"),
                    "raw_open": values.get("raw_open"),
                    "adj_open": values.get("adj_open"),
                    "entry_rule": values.get("entry_rule"),
                    "status": "ENTRY_RECORDED",
                }
            )
            continue
        rows.append(
            {
                "ts_code": ts_code,
                "name": name,
                "signal_date": "2026-09-02",
                "entry_session": None,
                "raw_open": None,
                "adj_open": None,
                "status": "PENDING" if session_pass else "UNAVAILABLE",
            }
        )
    return rows


def _label(symbol: str, names: dict[str, str]) -> str:
    name = names.get(symbol, "")
    return f"{symbol} {name}".strip() if name else symbol


def parse_main(argv: list[str] | None = None) -> argparse.Namespace:
    return parse_cli(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_cli(argv)
    repo = repo_root()
    try:
        session_date = resolve_session_date(args.session_date, repo=repo)
    except SessionDateError as exc:
        print("STOP", exc.code, str(exc), flush=True)
        return 2
    return run_session(repo, session_date)


def run_session(repo: Path, session_date: date) -> int:
    report: dict[str, Any] = {
        "session_date": session_date.isoformat(),
        "run_status": "SESSION NOT ACCEPTED",
        "scored": False,
        "zero_llm": True,
        "real_account_touched": False,
        "old_oos_touched": False,
        "violations": [],
    }
    if existing_committed_session(repo, session_date):
        report["run_status"] = "STOP"
        report["violations"].append("SESSION_ALREADY_COMMITTED")
        DONE.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("STOP SESSION_ALREADY_COMMITTED", session_date.isoformat(), flush=True)
        return 2
    try:
        return _execute_session(repo, report, session_date)
    except Exception as exc:
        report["run_status"] = "SESSION NOT ACCEPTED"
        report["violations"] = report.get("violations") or []
        report["violations"].append(f"{type(exc).__name__}: {exc}")
        report["traceback_type"] = type(exc).__name__
        DONE.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        _heartbeat("failed", error=type(exc).__name__)
        print("SESSION NOT ACCEPTED", type(exc).__name__, flush=True)
        traceback.print_exc(file=sys.stderr)
        return 1


def _run(repo: Path, report: dict[str, Any], session_date: date | None = None) -> int:
    day = session_date or date.fromisoformat(str(report.get("session_date") or ""))
    return _execute_session(repo, report, day)


def _execute_session(repo: Path, report: dict[str, Any], session_date: date) -> int:
    _heartbeat("precheck")
    fps = fingerprint_artifacts()
    viol = manifest_violations(fps)
    protected_n = f"{sum(1 for item in fps.values() if item['unchanged'])}/{len(fps)}"
    s9 = require_s9_identity(repo=repo)
    d2 = require_d2_identity()
    hashes_ok = (
        s9["s9_spec_hash"] == APPROVED_S9_SPEC_HASH
        and s9["s9_engine_hash"] == APPROVED_S9_ENGINE_HASH
        and s9["practical_spec_hash"] == APPROVED_PRACTICAL_SPEC_HASH
        and d2["d2_10_spec_hash"] == APPROVED_D2_10_SPEC_HASH
        and d2["d2_03_spec_hash"] == APPROVED_D2_03_SPEC_HASH
        and not viol
        and protected_n == "37/37"
    )
    oos_before = _oos_hashes(repo)
    research_parquet_before = _parquet_count(repo / RESEARCH_TUSHARE_RELATIVE)
    report.update(
        {
            "branch": _git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
            "git_head": _git(repo, "rev-parse", "HEAD"),
            "protected_integrity_before": protected_n,
            "s9_spec_hash": s9["s9_spec_hash"],
            "s9_engine_hash": s9["s9_engine_hash"],
            "practical_spec_hash": s9["practical_spec_hash"],
            "d2_10_spec_hash": d2["d2_10_spec_hash"],
            "d2_03_spec_hash": d2["d2_03_spec_hash"],
            "research_cutoff": RESEARCH_CUTOFF.isoformat(),
            "TUSHARE_TOKEN available": _token_available(),
            "target_completed": latest_completed_session_as_of() >= session_date,
            "legacy_oos_date": session_date in OLD_OOS_DATES,
            "cn_today": cn_today().isoformat(),
        }
    )
    if not hashes_ok:
        report["violations"].append("PROTECTED_FINGERPRINT_MISMATCH")
        report["run_status"] = "STOP"
        DONE.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("STOP protected fingerprint mismatch", flush=True)
        return 2
    if RESEARCH_CUTOFF != date(2026, 8, 18) or DISCOVERY_CUTOFF != date(2026, 8, 18):
        report["violations"].append("RESEARCH_CUTOFF_CHANGED")
        DONE.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("STOP cutoff", flush=True)
        return 2
    if not report["target_completed"] or report["legacy_oos_date"]:
        report["violations"].append("SESSION_DATE_NOT_ELIGIBLE")
        DONE.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("STOP session date not eligible", flush=True)
        return 2

    history_missing: list[str] = []
    for day in OLD_OOS_DATES:
        for api, fields in (
            ("daily", DAILY_FIELDS),
            ("adj_factor", ADJ_FIELDS),
            ("daily_basic", DAILY_BASIC_FIELDS),
            ("stock_st", ST_FIELDS),
        ):
            if _cache_frame(api, day, fields) is None:
                history_missing.append(f"{api}:{day.isoformat()}")
    if history_missing:
        report["violations"].append("LEGACY_OOS_CACHE_UNREADABLE")
        report["history_missing"] = history_missing
        DONE.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("SESSION NOT ACCEPTED legacy cache missing", flush=True)
        return 4

    _heartbeat("live_fetch")
    calendar = load_official_trade_calendar(repo)
    if calendar is None:
        report["violations"].append("CALENDAR_UNAVAILABLE")
        report["run_status"] = "STOP"
        DONE.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("STOP official trade calendar unavailable", flush=True)
        return 2
    extra = history_days_for(session_date, calendar)
    assert session_date not in OLD_OOS_DATES
    assert not any(day in OLD_OOS_DATES for day in extra)
    fetched = load_existing_forward_raw(session_date, extra_days=extra, repo=repo)
    if fetched is None:
        if not _token_available():
            report["violations"].append("TUSHARE_TOKEN_MISSING_IN_THIS_PROCESS")
            DONE.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print("SESSION NOT ACCEPTED token missing", flush=True)
            return 3
        try:
            fetched = fetch_to_forward_raw(session_date, extra_days=extra, repo=repo)
        except TokenMissingError:
            report["violations"].append("TUSHARE_TOKEN_MISSING_IN_THIS_PROCESS")
            DONE.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print("SESSION NOT ACCEPTED token missing", flush=True)
            return 3
    report["from_existing_raw"] = bool(fetched.get("from_existing_raw"))

    report["api_failures"] = list(fetched.get("failures") or [])
    report["wrote_research_cache"] = bool(fetched.get("wrote_research_cache"))
    raw_written = sorted(
        str(path.relative_to(repo))
        for path in (repo / FORWARD_RAW_RELATIVE).rglob("*")
        if path.is_file()
    )
    if any("20260819" in name or "20260820" in name or "20260821" in name for name in raw_written):
        report["violations"].append("LEGACY_OOS_RAW_BACKFILL")
        DONE.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("STOP legacy raw backfill", flush=True)
        return 5

    cal = fetched["frames"].get("trade_cal")
    if cal is None:
        report["violations"].append("CALENDAR_UNAVAILABLE")
        report["run_status"] = "STOP"
        DONE.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("STOP official trade calendar unavailable after fetch", flush=True)
        return 2
    try:
        require_official_session_date(session_date, TradingCalendar(list(cal.to_dicts())))
    except SessionDateError as exc:
        report["violations"].append(exc.code)
        report["run_status"] = "STOP"
        DONE.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("STOP", exc.code, str(exc), flush=True)
        return 2
    scoring_days = _open_days(cal, DISCOVERY_CUTOFF + timedelta(days=1), session_date)
    snaps = snapshots_from_fetch(session_date, fetched, calendar_days=sorted(set(extra + [session_date])))
    live_basic = snaps.get(("stock_basic", session_date))
    live_cal = snaps.get(("trade_cal", session_date))
    for day in OLD_OOS_DATES:
        if live_cal is not None:
            snaps[("trade_cal", day)] = live_cal
        if live_basic is not None:
            snaps[("stock_basic", day)] = live_basic
        snaps[("daily", day)] = _frame_snapshot("daily", _cache_frame("daily", day, DAILY_FIELDS))
        snaps[("adj_factor", day)] = _frame_snapshot("adj_factor", _cache_frame("adj_factor", day, ADJ_FIELDS))
        snaps[("daily_basic", day)] = _frame_snapshot("daily_basic", _cache_frame("daily_basic", day, DAILY_BASIC_FIELDS))
        snaps[("stock_st", day)] = _frame_snapshot("stock_st", _cache_frame("stock_st", day, ST_FIELDS))
        snaps[("suspend_d", day)] = SourceSnapshot("suspend_d", SOURCE_COMPLETE, (), reason="LEGACY_CITATION_NOT_A_VAULT_SESSION")

    provider = SyntheticDataProvider(snaps)
    _heartbeat("completeness")
    completeness = evaluate_completeness(
        session_date,
        provider,
        created_at=f"{session_date.isoformat()}T15:00:00+08:00",
        code_hash="forward-evidence-d1",
        git_head=report["git_head"],
    )
    report.update(
        {
            "completeness": completeness.get("status"),
            "universe_count": completeness.get("universe_count"),
            "daily_present": completeness.get("daily_present"),
            "legitimate_full_session_suspensions": completeness.get("legitimate_absence_count"),
            "intraday_suspensions_accepted": len(completeness.get("intraday_suspend_accepted") or []),
            "unknown_missing": completeness.get("unknown_absence_count"),
            "conflicts": completeness.get("conflict_count"),
            "source_snapshot_hashes": completeness.get("source_hashes") or {},
            "source_statuses": completeness.get("source_statuses") or {},
            "blocking_reasons": completeness.get("blocking_reasons") or [],
            "scoring_days": [day.isoformat() for day in scoring_days],
        }
    )
    history_gap = [
        day.isoformat()
        for day in scoring_days
        if provider.load_source("daily", day).status != SOURCE_COMPLETE
        or not provider.load_source("daily", day).rows
    ]
    if completeness.get("status") != GATE_PASS or history_gap:
        report["run_status"] = "SESSION NOT ACCEPTED"
        report["scored"] = False
        if history_gap:
            report["violations"].append("HISTORY_GAP:" + ",".join(history_gap))
        report["official_signal_list"] = "NOT SCORED — NO OFFICIAL SIGNAL LIST"
        _finalize(repo, report, oos_before, research_parquet_before, vault_committed=False)
        print("DAY_EVIDENCE_BLOCKED" if completeness.get("status") != GATE_PASS else "HISTORY_GAP", flush=True)
        return 0

    _heartbeat("scoring", rss_mb=round(_rss_mb(), 1))
    if _rss_mb() > 4096:
        report["violations"].append("RSS_OVER_4GB")
        report["official_signal_list"] = "NOT SCORED — NO OFFICIAL SIGNAL LIST"
        _finalize(repo, report, oos_before, research_parquet_before, vault_committed=False)
        print("STOP rss", flush=True)
        return 6

    vault = ForwardEvidenceVault(production_vault_root(repo=repo), repo=repo)
    vault.ensure_layout()
    computer = FrozenOosPathSignalComputer(provider, scoring_days)
    runner = DeterministicForwardEvidenceRunner(
        vault,
        provider,
        repo=repo,
        signal_computer=computer,
        calendar_days=[session_date],
        allow_production_vault=True,
        git_head=report["git_head"],
    )
    result = runner.run(session_date)
    report["scored"] = True
    report["runner"] = {key: result.get(key) for key in result}
    names = computer.names
    report["new_frozen_s9_signals"] = len(computer.original_s9)
    report["new_practical_v1_signals"] = len(computer.practical)
    report["today_s9_signals"] = [_label(symbol, names) for symbol in computer.original_s9]
    report["today_practical_v1_signals"] = [_label(symbol, names) for symbol in computer.practical]
    s9_before = list(computer.original_s9)
    practical_before = list(computer.practical)
    s9_seed = [
        {
            "signal_date": session_date.isoformat(),
            "ts_code": symbol,
            "name": names.get(symbol, ""),
            "Frozen_S9": "YES",
            "Practical_V1": "YES" if symbol in computer.practical else "NO",
        }
        for symbol in computer.original_s9
    ]
    try:
        contract = apply_strength_contract(
            s9_seed,
            session_date=session_date,
            computer=computer,
            reports_dir=vault.root / "daily_reports",
            repo=repo,
            report=report,
            extra_days=extra,
        )
    except StrengthEvidenceError:
        raise
    report["s9_stock_rows"] = contract["rows"]
    report["strength_evidence_contract"] = {
        "final_status": contract.get("final_status"),
        "contract_required": contract.get("contract_required"),
        "historical_frozen": contract.get("historical_frozen"),
        "replay_match": contract.get("replay_match"),
        "wrote_evidence": contract.get("wrote_evidence"),
    }
    if [row["ts_code"] for row in report["s9_stock_rows"]] != s9_before:
        raise RuntimeError("strength annotation changed S9 membership")
    if [
        row["ts_code"]
        for row in report["s9_stock_rows"]
        if row.get("Practical_V1") == "YES"
    ] != practical_before:
        raise RuntimeError("strength annotation changed Practical membership")
    report["today_s9_display"] = [row.get("strength_display") or "" for row in report["s9_stock_rows"]]
    report["s9_selection_changed_by_strength"] = False
    report["practical_selection_changed_by_strength"] = False
    for row in report["s9_stock_rows"]:
        print(
            f"{row.get('ts_code')} {row.get('name')} S9=YES Practical={row.get('Practical_V1')} "
            f"strength_score={row.get('strength_score')} strength_label={row.get('strength_label')}",
            flush=True,
        )
    report["new_d1_entries"] = result.get("new_entries", 0)
    report["new_d3_d2_10"] = result.get("new_diagnostics_d2_10", 0)
    report["new_d3_d2_03"] = result.get("new_diagnostics_d2_03", 0)
    report["new_d20_outcomes"] = result.get("new_outcomes", 0)
    report["pending_d1"] = result.get("pending_d1", 0)
    report["pending_d3"] = result.get("pending_d3", 0)
    report["pending_d20"] = result.get("pending_d20", 0)
    report["revisions"] = result.get("revisions", 0)
    report["session_status"] = result.get("session_status")
    report["runner_violations"] = result.get("violations") or []
    report["yesterday_d1_entries"] = _yesterday_d1_rows(vault, names, completeness.get("status") == GATE_PASS)

    session_id = f"FE-{session_date.isoformat()}"
    commit_path = vault.commit_path(session_id, session_date.isoformat())
    commit_hash = ""
    if commit_path.is_file():
        commit_payload = json.loads(commit_path.read_text(encoding="utf-8"))
        commit_hash = str(commit_payload.get("session_committed_event") or "")
        session_id = str(commit_payload.get("session_id") or session_id)
        report["event_count"] = len(commit_payload.get("event_hashes") or [])
    report["session_id"] = session_id
    report["commit_hash"] = commit_hash
    report["session_event_count"] = report.get("event_count")
    report["vault_event_count"] = sum(1 for path in vault.iter_event_files())
    if result.get("session_status") == SESSION_ACCEPTED and result.get("integrity") == "OK" and commit_hash:
        report["run_status"] = "SESSION_COMMITTED"
    else:
        report["run_status"] = "SESSION NOT ACCEPTED"
        report["violations"].extend(result.get("violations") or [])
    _finalize(repo, report, oos_before, research_parquet_before, vault_committed=report["run_status"] == "SESSION_COMMITTED")
    print(report["run_status"], session_id, flush=True)
    return 0


def _finalize(
    repo: Path,
    report: dict[str, Any],
    oos_before: dict[str, str],
    research_parquet_before: int,
    *,
    vault_committed: bool,
) -> None:
    fps = fingerprint_artifacts()
    after = f"{sum(1 for item in fps.values() if item['unchanged'])}/{len(fps)}"
    oos_after = _oos_hashes(repo)
    report["protected_integrity_after"] = after
    report["old_oos_touched"] = oos_before != oos_after
    report["research_parquet_before"] = research_parquet_before
    report["research_parquet_after"] = _parquet_count(repo / RESEARCH_TUSHARE_RELATIVE)
    report["git_status"] = _git(repo, "status", "-uno", "--short") or "clean-tracked"
    report["git_head"] = _git(repo, "rev-parse", "HEAD")
    vault = repo / "data" / "forward_evidence"
    created = sorted(str(path.relative_to(repo)) for path in vault.rglob("*") if path.is_file()) if vault.exists() else []
    report["files_created"] = created
    report["files_modified"] = []
    if after != "37/37":
        report["run_status"] = "RUN_INVALIDATED_BY_INTEGRITY_GUARD"
        report["violations"] = list(report.get("violations") or []) + ["PROTECTED_FINGERPRINT_CHANGED"]
    dest_dir = vault / "daily_reports"
    if vault.exists():
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{report.get('session_date')}_manual_live.json"
        dest.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        report["report_path"] = str(dest.relative_to(repo))
    DONE.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    _heartbeat("done", status=report["run_status"], committed=vault_committed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

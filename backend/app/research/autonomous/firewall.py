"""Forward OOS and write firewall. Hashing protected files is not research use."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from app.research.autonomous.constants import (
    BANNED_RESEARCH_CALLS,
    FORWARD_OOS_SIGNAL_DATES,
    RESEARCH_CUTOFF,
)
from app.research.autonomous.paths import (
    ForwardOOSFirewallError,
    WriteFirewallError,
    assert_autonomous_write,
    is_oos_research_path,
    is_under,
    repo_root,
    tushare_root,
)


def assert_research_visible_date(value: date | str) -> date:
    day = date.fromisoformat(value) if isinstance(value, str) else value
    if day > RESEARCH_CUTOFF:
        raise ForwardOOSFirewallError(
            f"research-visible cutoff is {RESEARCH_CUTOFF.isoformat()}; got {day.isoformat()}"
        )
    if day in FORWARD_OOS_SIGNAL_DATES:
        raise ForwardOOSFirewallError(f"Forward OOS signal date is not research-visible: {day.isoformat()}")
    return day


def assert_research_read_allowed(path: Path, *, repo: Path | None = None) -> Path:
    resolved = path.resolve()
    if is_oos_research_path(resolved, repo=repo):
        raise ForwardOOSFirewallError(f"Forward OOS artifact is not readable for research: {resolved}")
    tushare = tushare_root() if repo is None else (repo / "data" / "research" / "tushare")
    if tushare.exists() and is_under(resolved, tushare) and resolved.name.startswith("s9_forward_oos"):
        raise ForwardOOSFirewallError(f"Forward OOS path is not readable for research: {resolved}")
    return resolved


def run_forward_oos(*_args: object, **_kwargs: object) -> None:
    raise ForwardOOSFirewallError(
        "run_forward_oos() is banned inside Autonomous Research; "
        f"banned_calls={BANNED_RESEARCH_CALLS}"
    )


def assert_not_tushare_write(path: Path, *, repo: Path | None = None) -> None:
    resolved = path.resolve()
    tushare = tushare_root() if repo is None else (repo / "data" / "research" / "tushare")
    if tushare.exists() and is_under(resolved, tushare):
        raise WriteFirewallError(f"Autonomous Research cannot write tushare cache: {resolved}")


def guarded_write(path: Path, store_root: Path, *, repo: Path | None = None) -> Path:
    assert_not_tushare_write(path, repo=repo)
    return assert_autonomous_write(path, store_root, repo=repo or repo_root())

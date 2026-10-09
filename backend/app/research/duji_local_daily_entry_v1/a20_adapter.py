"""Thin A20/A40 invocation. Calls frozen evaluate_session only."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Callable

from app.research.duji_a20_a40_forward_live_v1.constants import LEDGER_REL
from app.research.duji_a20_a40_forward_live_v1.evaluate import evaluate_session
from app.research.duji_a20_a40_forward_live_v1.market_gate import MarketFacts, facts_from_fe_report
from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.duji_publisher.reader import load_daily_report
from app.research.forward_evidence.paths import production_vault_root

EngineFn = Callable[[date], dict[str, Any]]


def market_facts_from_probe(session: date, probe: Any) -> MarketFacts | None:
    if probe is None:
        return None
    if isinstance(probe, MarketFacts):
        return probe
    if not isinstance(probe, dict):
        return None
    daily = int(probe.get("daily") or 0)
    daily_basic = int(probe.get("daily_basic") or 0)
    if daily <= 0 and daily_basic <= 0:
        return None
    return MarketFacts(
        session=session.isoformat(),
        daily=daily,
        daily_basic=daily_basic,
        unknown_missing=int(probe.get("unknown_missing") or 0),
        completeness=str(probe.get("completeness") or probe.get("status") or ""),
    )


def build_frozen_census_engine(*, repo: Path, session: date) -> EngineFn:
    """Invoke the frozen census live-data bridge. Does not rescore locally."""
    import importlib.util
    import sys

    from app.research.duji_runtime_roots_v1 import census_runtime

    census_root = census_runtime()
    bridge_path = census_root / "scripts/run_duji_a20_a40_live_data_bridge_v1.py"
    if not bridge_path.is_file():
        raise PipelineStop("A20_ENGINE_REQUIRED", f"frozen census bridge missing: {bridge_path}")
    census = str(census_root)
    if census not in sys.path:
        sys.path.insert(0, census)
    spec = importlib.util.spec_from_file_location("run_duji_a20_a40_live_data_bridge_v1", bridge_path)
    if spec is None or spec.loader is None:
        raise PipelineStop("A20_ENGINE_REQUIRED", "cannot load frozen census bridge")
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    bridge.ARENA_ROOT = repo
    bridge.ARENA_BACKEND = repo / "backend"
    bridge.FORWARD_RAW = repo / "data/forward_evidence/raw"
    bridge.FORWARD_VAULT = repo / "data/forward_evidence"
    sessions, latest = bridge.official_sessions()
    if latest != session:
        raise PipelineStop("A20_SESSION_MISMATCH", f"frozen bridge latest {latest} != {session}")
    frames, _sources = bridge.load_extension(sessions)
    daily = bridge.source_partitions(frames, "daily")
    adj = bridge.source_partitions(frames, "adj_factor")
    computed = bridge.calculate_once(
        latest=session,
        daily=daily,
        adj=adj,
        created_at=f"{session.isoformat()}T15:00:00+08:00",
    )
    identities = {row["symbol"]: row for row in bridge.frozen_identity_rows()}
    rows = []
    for row in computed["ranked"]:
        ident = identities.get(row["symbol"], {})
        item = dict(row)
        item["name"] = ident.get("name") or ""
        item["max_data_date"] = session.isoformat()
        rows.append(item)

    def engine(day: date) -> dict[str, Any]:
        if day != session:
            return {"rows": [], "data_as_of": day.isoformat()}
        return {"rows": rows, "data_as_of": session.isoformat()}

    return engine


def invoke_a20_a40_forward(
    *,
    repo: Path,
    session: date,
    persist: bool,
    market: MarketFacts | dict[str, Any] | None = None,
    engine: EngineFn | None = None,
    created_at: str | None = None,
    ledger_path: Path | None = None,
) -> dict[str, Any]:
    if engine is None:
        engine = build_frozen_census_engine(repo=repo, session=session)
    facts = market_facts_from_probe(session, market)
    if facts is None:
        report = load_daily_report(production_vault_root(repo=repo), session.isoformat()) or {}
        facts = facts_from_fe_report(session.isoformat(), report)
    return evaluate_session(
        session=session,
        now=session,
        market=facts,
        engine=engine,
        ledger_path=ledger_path or (repo / LEDGER_REL),
        created_at=created_at or f"{session.isoformat()}T15:00:00+08:00",
        persist=persist,
    )

"""Publisher V1: FE vault → SIGNAL/ENTRY, PERF vault → accepted PERFORMANCE.

Does not silently change V0. Production public writes are blocked this phase.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from app.research.duji_publisher.constants import LATEST_SCHEMA_V1, SNAPSHOT_SCHEMA_V1
from app.research.duji_publisher.errors import ProductionPublicWriteBlockedError, PublisherError, RejectedError, SnapshotConflictError
from app.research.duji_publisher.paths import (
    assert_not_production_public_write,
    assert_output_separate_from_vault,
)
from app.research.duji_publisher.performance_map import (
    load_publisher_calendar,
    public_performance_for_signal,
    public_signal_ids_by_symbol,
)
from app.research.duji_publisher.publisher import build_as_of_snapshot, session_dates, write_dated_snapshot
from app.research.duji_publisher.reader import load_commits
from app.research.forward_evidence.atomic import atomic_write_bytes
from app.research.forward_evidence.hashes import canonical_json, sha256_canonical
from app.research.forward_evidence.paths import production_vault_root, repo_root
from app.research.forward_evidence.performance_accept import accepted_performance_events
from app.research.forward_evidence.performance_paths import production_performance_root


def _copy_signal(row: dict[str, Any]) -> dict[str, Any]:
    copied = dict(row)
    entry = row.get("entry")
    if isinstance(entry, dict):
        copied["entry"] = dict(entry)
    selection = row.get("selection")
    if isinstance(selection, dict):
        copied["selection"] = dict(selection)
    return copied


def build_snapshot_v1(
    *,
    as_of_session: str,
    published_at: str,
    signals: list[dict[str, Any]],
    gate: str,
) -> dict[str, Any]:
    ordered = sorted(signals, key=lambda row: (str(row.get("signal_date")), str(row.get("symbol"))))
    today_ids = [
        str(row["signal_id"])
        for row in ordered
        if str(row.get("signal_date")) == as_of_session
    ]
    body = {
        "schema": SNAPSHOT_SCHEMA_V1,
        "as_of_session": as_of_session,
        "published_at": published_at,
        "gate": gate,
        "today_signal_ids": today_ids,
        "signals": ordered,
    }
    snapshot_id = sha256_canonical(body)
    return {"snapshot_id": snapshot_id, **body}


def latest_manifest_v1(snapshot: dict[str, Any]) -> dict[str, Any]:
    as_of = snapshot["as_of_session"]
    return {
        "schema": LATEST_SCHEMA_V1,
        "as_of_session": as_of,
        "snapshot_id": snapshot["snapshot_id"],
        "snapshot": f"snapshots/{as_of}.json",
    }


def write_latest_v1(output_root: Path, snapshot: dict[str, Any]) -> None:
    dest = output_root / "latest.json"
    payload = (canonical_json(latest_manifest_v1(snapshot)) + "\n").encode("utf-8")
    atomic_write_bytes(dest, payload, overwrite=True)


def build_as_of_snapshot_v1(
    *,
    vault_root: Path,
    perf_root: Path,
    as_of_session: str,
) -> dict[str, Any]:
    v0 = build_as_of_snapshot(vault_root=vault_root, as_of_session=as_of_session)
    accepted = accepted_performance_events(perf_root, through_observation_session=as_of_session)
    ids_by_symbol = public_signal_ids_by_symbol(v0["signals"])
    calendar = load_publisher_calendar(vault_root)
    signals: list[dict[str, Any]] = []
    for row in v0["signals"]:
        public_row = _copy_signal(row)
        performance = public_performance_for_signal(
            public_row,
            accepted,
            as_of_session=as_of_session,
            signal_ids_by_symbol=ids_by_symbol,
            calendar=calendar,
        )
        if performance is not None:
            public_row["performance"] = performance
            public_row["evidence_status"] = "PERFORMANCE_OBSERVED"
        signals.append(public_row)
    return build_snapshot_v1(
        as_of_session=v0["as_of_session"],
        published_at=v0["published_at"],
        signals=signals,
        gate=v0["gate"],
    )


def publish_v1(
    *,
    vault_root: Path | None = None,
    perf_root: Path | None = None,
    output_root: Path | None = None,
    as_of_session: str | None = None,
    write: bool = False,
    repo: Path | None = None,
) -> dict[str, Any]:
    root = repo or repo_root()
    vault = Path(vault_root) if vault_root is not None else production_vault_root(repo=root)
    perf = Path(perf_root) if perf_root is not None else production_performance_root(repo=root)
    if write:
        if output_root is None:
            raise ProductionPublicWriteBlockedError(
                "write=True requires an isolated tmp output_root; production public writes are blocked"
            )
        output = Path(output_root)
        assert_not_production_public_write(output, repo=root)
        assert_output_separate_from_vault(output, vault)
        assert_output_separate_from_vault(output, perf)
    else:
        output = Path(output_root) if output_root is not None else None

    dates = [as_of_session] if as_of_session else session_dates(load_commits(vault))
    snapshots: list[dict[str, Any]] = []
    writes: list[dict[str, str]] = []
    try:
        for day in dates:
            snapshot = build_as_of_snapshot_v1(
                vault_root=vault,
                perf_root=perf,
                as_of_session=day,
            )
            snapshots.append(snapshot)
            if write and output is not None:
                action = write_dated_snapshot(output, snapshot)
                writes.append({"as_of_session": day, "action": action})
        if write and output is not None and snapshots:
            write_latest_v1(output, snapshots[-1])
            writes.append({"as_of_session": snapshots[-1]["as_of_session"], "action": "latest"})
    except (RejectedError, SnapshotConflictError, PublisherError):
        raise
    return {
        "ok": True,
        "write": write,
        "schema": SNAPSHOT_SCHEMA_V1,
        "snapshots": snapshots,
        "writes": writes,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description="Duji Publisher V1 (isolated write only)")
    parser.add_argument("--as-of", dest="as_of", default=None, help="single session date YYYY-MM-DD")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--output-root", dest="output_root", default=None, help="isolated output root")
    args = parser.parse_args(argv)
    try:
        result = publish_v1(
            as_of_session=args.as_of,
            write=bool(args.write),
            output_root=Path(args.output_root) if args.output_root else None,
        )
    except (ProductionPublicWriteBlockedError, PublisherError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    latest = result["snapshots"][-1] if result["snapshots"] else {}
    print(
        json.dumps(
            {
                "ok": True,
                "write": result["write"],
                "as_of": [row["as_of_session"] for row in result["snapshots"]],
                "snapshot_id": latest.get("snapshot_id"),
                "writes": result["writes"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

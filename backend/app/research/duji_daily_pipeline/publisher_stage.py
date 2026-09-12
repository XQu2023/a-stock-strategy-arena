"""Clean committed Publisher V1 execution. Never imports dirty working-tree Publisher."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Callable

from app.research.duji_daily_pipeline.errors import PipelineStop
from app.research.duji_daily_pipeline.receipt import audit_root
from app.research.forward_evidence.hashes import sha256_file
from app.research.forward_evidence.paths import production_vault_root
from app.research.forward_evidence.performance_paths import production_performance_root

FORBIDDEN_IMPORT = "market_facts"
PUBLISHER_RELATIVE = Path("backend/app/research/duji_publisher/publisher_v1.py")
PERFMAP_RELATIVE = Path("backend/app/research/duji_publisher/performance_map.py")

PublisherRunner = Callable[..., dict[str, Any]]


def assert_source_is_clean(root: Path) -> None:
    publisher = root / PUBLISHER_RELATIVE
    perfmap = root / PERFMAP_RELATIVE
    market = root / "backend/app/research/duji_publisher/market_facts.py"
    if market.is_file():
        raise PipelineStop("DIRTY_PUBLISHER", "market_facts overlay is present in Publisher source")
    if not publisher.is_file():
        raise PipelineStop("DIRTY_PUBLISHER", "committed Publisher V1 is missing from clean source")
    text = publisher.read_text(encoding="utf-8")
    if FORBIDDEN_IMPORT in text:
        raise PipelineStop("DIRTY_PUBLISHER", "Publisher V1 source references market_facts")
    if perfmap.is_file() and FORBIDDEN_IMPORT in perfmap.read_text(encoding="utf-8"):
        raise PipelineStop("DIRTY_PUBLISHER", "performance_map source references market_facts")


def materialize_clean_publisher_root(repo: Path) -> Path:
    dest = audit_root(repo) / "clean_publisher_src"
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    marker = dest / ".duji_clean_head"
    if dest.is_dir() and marker.is_file() and marker.read_text(encoding="utf-8").strip() == head:
        assert_source_is_clean(dest)
        return dest
    if dest.exists():
        subprocess.run(["git", "-C", str(repo), "worktree", "remove", "--force", str(dest)], check=False)
        if dest.exists():
            raise PipelineStop("CLEAN_PUBLISHER_WORKTREE", f"cannot replace clean Publisher worktree {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    created = subprocess.run(
        ["git", "-C", str(repo), "worktree", "add", "--detach", str(dest), head],
        capture_output=True,
        text=True,
        check=False,
    )
    if created.returncode != 0:
        raise PipelineStop(
            "CLEAN_PUBLISHER_WORKTREE",
            created.stderr.strip() or "git worktree add failed",
        )
    marker.write_text(head + "\n", encoding="utf-8")
    assert_source_is_clean(dest)
    return dest


def isolated_output_root(repo: Path, session: str) -> Path:
    path = audit_root(repo) / "publisher_isolated" / session
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_clean_publisher(
    repo: Path,
    *,
    as_of_session: str,
    output_root: Path,
    python_bin: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    clean = materialize_clean_publisher_root(repo)
    assert_source_is_clean(clean)
    if dry_run:
        write = False
    else:
        write = True
    py = python_bin or (repo / "backend" / ".venv" / "bin" / "python")
    if not Path(py).is_file():
        py = Path(os.environ.get("DUJI_PIPELINE_PYTHON") or "python3")
    env = {key: value for key, value in os.environ.items() if "TOKEN" not in key.upper() and "SECRET" not in key.upper() and "PASSWORD" not in key.upper()}
    env["PYTHONPATH"] = str(clean / "backend")
    cmd = [
        str(py),
        "-c",
        (
            "from pathlib import Path\n"
            "from app.research.duji_publisher.publisher_v1 import publish_v1\n"
            "import app.research.duji_publisher.publisher_v1 as m\n"
            "print(m.__file__, flush=True)\n"
            "result = publish_v1("
            f"vault_root=Path({str(production_vault_root(repo=repo))!r}),"
            f"perf_root=Path({str(production_performance_root(repo=repo))!r}),"
            f"as_of_session={as_of_session!r},"
            f"write={write!s},"
            f"output_root=Path({str(output_root)!r}) if {write!s} else None,"
            f"repo=Path({str(clean)!r}),"
            ")\n"
            "import json\n"
            "print('RESULT_JSON:' + json.dumps(result, default=str))\n"
        ),
    ]
    proc = subprocess.run(cmd, cwd=str(clean / "backend"), capture_output=True, text=True, check=False, env=env)
    if proc.returncode != 0:
        raise PipelineStop(
            "PUBLISHER_FAILED",
            (proc.stderr or proc.stdout or "clean Publisher failed")[-2000:],
        )
    loaded_file = ""
    payload: dict[str, Any] | None = None
    for line in (proc.stdout or "").splitlines():
        if line.startswith("RESULT_JSON:"):
            payload = json.loads(line[len("RESULT_JSON:") :])
        elif "publisher_v1.py" in line:
            loaded_file = line.strip()
    if payload is None:
        raise PipelineStop("PUBLISHER_FAILED", "clean Publisher returned no JSON")
    if FORBIDDEN_IMPORT in loaded_file or "market_facts" in (proc.stdout or ""):
        raise PipelineStop("DIRTY_PUBLISHER", f"Publisher loaded dirty source {loaded_file}")
    if str(clean.resolve()) not in str(Path(loaded_file).resolve()) if loaded_file else True:
        if loaded_file and "duji-pub-clean" not in loaded_file and "clean_publisher_src" not in loaded_file:
            raise PipelineStop("DIRTY_PUBLISHER", f"Publisher not loaded from clean source: {loaded_file}")
    snapshot = (payload.get("snapshots") or [None])[-1] or {}
    if snapshot.get("gate") != "PASS":
        raise PipelineStop("PUBLISHER_GATE_FAIL", f"gate={snapshot.get('gate')}")
    snap_path = output_root / "snapshots" / f"{as_of_session}.json"
    return {
        "status": "PUBLISHER_READY",
        "as_of_session": as_of_session,
        "loaded_from": loaded_file,
        "clean_root": str(clean),
        "output_root": str(output_root),
        "snapshot_id": snapshot.get("snapshot_id"),
        "signal_count": len(snapshot.get("signals") or []),
        "today_signal_count": len(snapshot.get("today_signal_ids") or []),
        "artifact_hash": sha256_file(snap_path) if snap_path.is_file() else None,
        "result": payload,
    }


def run_publisher_stage(
    repo: Path,
    *,
    as_of_session: str,
    dry_run: bool,
    runner: PublisherRunner | None = None,
    python_bin: Path | None = None,
) -> dict[str, Any]:
    output = isolated_output_root(repo, as_of_session)
    execute = runner or run_clean_publisher
    return execute(
        repo,
        as_of_session=as_of_session,
        output_root=output,
        python_bin=python_bin,
        dry_run=dry_run,
    )

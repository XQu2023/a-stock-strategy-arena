"""Production runtime migration tests. No live daily. No deploy."""

from __future__ import annotations

import os
from pathlib import Path

from app.research.duji_runtime_roots_v1 import apply_runtime_roots, census_runtime, research_runtime, website_runtime


def test_runtime_roots_are_not_on_desktop(monkeypatch) -> None:
    monkeypatch.setenv("DUJI_RESEARCH_RUNTIME", "/Users/user/duji-runtime")
    monkeypatch.setenv("DUJI_WEBSITE_REPO", "/Users/user/duji-website")
    monkeypatch.setenv("CENSUS_ROOT", "/Users/user/duji-census")
    roots = apply_runtime_roots()
    for value in roots.values():
        assert "Desktop" not in value
    assert research_runtime() == Path("/Users/user/duji-runtime")
    assert website_runtime() == Path("/Users/user/duji-website")
    assert census_runtime() == Path("/Users/user/duji-census")


def test_runtime_trees_exist() -> None:
    assert (Path("/Users/user/duji-runtime") / "scripts/duji_daily.sh").is_file()
    assert (Path("/Users/user/duji-website") / "data/duji_public/v1/latest.json").is_file()
    assert (Path("/Users/user/duji-census") / "scripts/run_duji_a20_a40_live_data_bridge_v1.py").is_file()
    assert (Path("/Users/user/duji-runtime") / "tmp/audit/duji_auto_daily/markers/2026-09-29.json").is_file()
    auto_fail = Path("/Users/user/duji-runtime") / "tmp/audit/duji_auto_daily/markers/2026-09-30.json"
    recovery = Path("/Users/user/duji-runtime") / "tmp/audit/duji_auto_daily/markers/2026-09-30.recovery.json"
    assert auto_fail.is_file()
    assert recovery.is_file()
    import json

    auto_body = json.loads(auto_fail.read_text(encoding="utf-8"))
    recovery_body = json.loads(recovery.read_text(encoding="utf-8"))
    assert auto_body.get("final_status") == "TokenMissingError"
    assert recovery_body.get("final_status") == "FileNotFoundError"
    assert auto_body.get("final_status") != "PRODUCTION_PASS"
    assert recovery_body.get("final_status") != "PRODUCTION_PASS"

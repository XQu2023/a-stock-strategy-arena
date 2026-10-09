"""Harmless runtime probe. No daily pipeline. No Production."""

from __future__ import annotations

from pathlib import Path

from app.research.duji_runtime_roots_v1 import apply_runtime_roots, census_runtime, website_runtime


def run_probe(repo: Path) -> str:
    roots = apply_runtime_roots()
    website = website_runtime()
    census = census_runtime()
    script = repo / "scripts" / "duji_auto_daily.sh"
    daily = repo / "scripts" / "duji_daily.sh"
    ok = (
        script.is_file()
        and daily.is_file()
        and (repo / "backend" / "app" / "research" / "duji_local_daily_entry_v1" / "__main__.py").is_file()
        and website.is_dir()
        and (census / "scripts" / "run_duji_a20_a40_live_data_bridge_v1.py").is_file()
        and "Desktop" not in str(repo)
        and "Desktop" not in str(website)
        and "Desktop" not in str(census)
    )
    lines = [
        "DUJI RUNTIME PROBE",
        f"RESEARCH_RUNTIME    {roots['research_runtime']}",
        f"WEBSITE_RUNTIME     {website}",
        f"CENSUS_RUNTIME      {census}",
        f"DESKTOP_IN_PATHS    {'NO' if ok else 'YES'}",
        f"PROBE_STATUS        {'PASS' if ok else 'FAIL'}",
        "PIPELINE_INVOKED    NO",
    ]
    return "\n".join(lines)

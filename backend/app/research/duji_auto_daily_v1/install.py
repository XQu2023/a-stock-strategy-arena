"""Install the user LaunchAgent. Never invokes duji-daily or Production."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from app.research.duji_auto_daily_v1.constants import LAUNCHD_LABEL, PLIST_NAME
from app.research.duji_auto_daily_v1.markers import load_marker, write_marker
from app.research.duji_auto_daily_v1.plist import write_plist
from app.research.forward_evidence.paths import repo_root

WEBSITE_DEFAULT = Path.home() / "duji-website"
KNOWN_PASS_DATE = "2026-09-29"
KNOWN_DEPLOYMENT = "dpl_Fdvj9bJHTSCQi3pm9r6J7sDh7w6z"


def seed_today_completed(repo: Path) -> None:
    if load_marker(repo, KNOWN_PASS_DATE) is not None:
        return
    write_marker(
        repo,
        shanghai_date=KNOWN_PASS_DATE,
        final_status="PRODUCTION_PASS",
        exit_code=0,
        deployment_id=KNOWN_DEPLOYMENT,
        invoked=True,
    )


def install(*, repo: Path | None = None, website_repo: Path | None = None) -> dict[str, str]:
    root = repo or repo_root()
    seed_today_completed(root)
    home = Path.home()
    logs = home / "Library" / "Logs" / "Duji"
    logs.mkdir(parents=True, exist_ok=True)
    agents = home / "Library" / "LaunchAgents"
    agents.mkdir(parents=True, exist_ok=True)
    dest = agents / PLIST_NAME
    if dest.is_file():
        existing = dest.read_text(encoding="utf-8")
        if "duji_auto_daily.sh" not in existing and LAUNCHD_LABEL in existing:
            raise SystemExit(f"refusing to overwrite unknown LaunchAgent {dest}")
    wrapper = (root / "scripts" / "duji_auto_daily.sh").resolve()
    if not wrapper.is_file():
        raise SystemExit(f"missing wrapper {wrapper}")
    site = Path(os.environ.get("DUJI_WEBSITE_REPO") or website_repo or WEBSITE_DEFAULT).expanduser().resolve()
    write_plist(
        dest,
        wrapper=wrapper,
        website_repo=site,
        stdout_path=logs / "auto-daily.out.log",
        stderr_path=logs / "auto-daily.err.log",
        working_directory=home,
        local_bin=home / ".local" / "bin",
        research_runtime=root,
        census_root=Path(os.environ.get("CENSUS_ROOT") or (Path.home() / "duji-census")),
    )
    lint = subprocess.run(["plutil", "-lint", str(dest)], capture_output=True, text=True, check=False)
    if lint.returncode != 0:
        raise SystemExit(lint.stdout or lint.stderr or "plutil -lint failed")
    uid = os.getuid()
    domain = f"gui/{uid}"
    label = f"{domain}/{LAUNCHD_LABEL}"
    subprocess.run(["launchctl", "bootout", label], capture_output=True, text=True, check=False)
    boot = subprocess.run(["launchctl", "bootstrap", domain, str(dest)], capture_output=True, text=True, check=False)
    if boot.returncode != 0:
        raise SystemExit(boot.stderr or boot.stdout or "launchctl bootstrap failed")
    subprocess.run(["launchctl", "disable", label], capture_output=True, text=True, check=False)
    printed = subprocess.run(["launchctl", "print", label], capture_output=True, text=True, check=False)
    return {
        "plist": str(dest),
        "lint": (lint.stdout or "").strip(),
        "print": printed.stdout or printed.stderr or "",
        "label": LAUNCHD_LABEL,
    }


def main() -> int:
    result = install()
    print(result["lint"], flush=True)
    print(result["print"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

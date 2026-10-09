"""Generate the user LaunchAgent plist. No secrets."""

from __future__ import annotations

from pathlib import Path

from app.research.duji_auto_daily_v1.constants import LAUNCHD_LABEL, PLIST_NAME


def calendar_intervals() -> list[tuple[int, int]]:
    rows: list[tuple[int, int]] = []
    for hour in range(8, 12):
        for minute in (0, 15, 30, 45):
            rows.append((hour, minute))
    return rows


def render_plist(
    *,
    wrapper: Path,
    website_repo: Path,
    stdout_path: Path,
    stderr_path: Path,
    working_directory: Path,
    local_bin: Path,
    research_runtime: Path | None = None,
    census_root: Path | None = None,
) -> str:
    intervals = []
    for hour, minute in calendar_intervals():
        intervals.append(
            "    <dict>\n"
            "      <key>Hour</key>\n"
            f"      <integer>{hour}</integer>\n"
            "      <key>Minute</key>\n"
            f"      <integer>{minute}</integer>\n"
            "    </dict>"
        )
    path = (
        f"{local_bin}:/usr/bin:/bin:/usr/sbin:/sbin"
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>{LAUNCHD_LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>{wrapper}</string>
  </array>
  <key>WorkingDirectory</key>
  <string>{working_directory}</string>
    <key>EnvironmentVariables</key>
  <dict>
    <key>DUJI_RESEARCH_RUNTIME</key>
    <string>{research_runtime or wrapper.parent.parent}</string>
    <key>DUJI_WEBSITE_REPO</key>
    <string>{website_repo}</string>
    <key>CENSUS_ROOT</key>
    <string>{census_root or Path.home() / "duji-census"}</string>
    <key>PATH</key>
    <string>{path}</string>
  </dict>
  <key>StartCalendarInterval</key>
  <array>
{chr(10).join(intervals)}
  </array>
  <key>RunAtLoad</key>
  <false/>
  <key>StandardOutPath</key>
  <string>{stdout_path}</string>
  <key>StandardErrorPath</key>
  <string>{stderr_path}</string>
  <key>ProcessType</key>
  <string>Background</string>
</dict>
</plist>
"""


def write_plist(dest: Path, **kwargs: Path) -> Path:
    dest.write_text(render_plist(**kwargs), encoding="utf-8")
    return dest


def repo_template_path(repo: Path) -> Path:
    return repo / "scripts" / "launchd" / PLIST_NAME

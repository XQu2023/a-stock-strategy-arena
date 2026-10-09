"""Terminal UX. Decision-layer only."""

from __future__ import annotations

from typing import Any


def _cell(value: Any, default: str = "—") -> str:
    if value is None or value == "":
        return default
    return str(value)


def format_summary(receipt: dict[str, Any]) -> str:
    session = _cell(receipt.get("target_session"), "UNKNOWN")
    status = str(receipt.get("final_status") or "UNKNOWN")
    lines = [f"DUJI DAILY — {session}"]
    if status == "MARKET_CLOSED":
        lines.append("Trade Calendar       CLOSED")
        lines.append("FINAL_STATUS         MARKET_CLOSED")
        return "\n".join(lines)
    stages = {row.get("name"): row for row in receipt.get("stages") or [] if isinstance(row, dict)}
    calendar = stages.get("CALENDAR") or {}
    market = stages.get("MARKET_PROBE") or {}
    fe = stages.get("FE") or {}
    if status not in {"MARKET_CLOSED"} and receipt.get("stop_reason"):
        lines.append(f"Trade Calendar      {_cell(calendar.get('trade_calendar'), 'UNKNOWN')}")
        failed = str(receipt.get("failed_gate") or receipt.get("stop_reason"))
        lines.append(f"FAILED_GATE         {failed}")
        lines.append(f"STOP_REASON         {_cell(receipt.get('stop_reason'))}")
        lines.append(f"FINAL_STATUS         {status}")
        return "\n".join(lines)
    lines.extend(
        [
            f"Trade Calendar      {_cell(calendar.get('trade_calendar'), 'OPEN')}",
            f"Market Data         {_cell(market.get('status'), '—')}",
            f"D+1 Records         {_cell(fe.get('d1_status'), _cell(fe.get('status'), '—'))}",
            f"S9                   {_cell(fe.get('s9_count'), _cell(receipt.get('s9_count'), '—'))}",
            f"Practical            {_cell(fe.get('practical_count'), _cell(receipt.get('practical_count'), '—'))}",
            f"Forward Evidence     {_cell(fe.get('status'), '—')}",
            f"A20/A40              {_cell((stages.get('A20_A40') or {}).get('status'), '—')}",
            f"Double Prospective   {_cell((stages.get('PROSPECTIVE') or {}).get('status'), '—')}",
            f"Public Snapshot      {_cell((stages.get('PUBLISHER') or {}).get('status'), '—')}",
            f"Auth                 {_cell((stages.get('AUTH_PREFLIGHT') or {}).get('status'), '—')}",
            f"Production           {_cell((stages.get('PRODUCTION_DEPLOY') or {}).get('status'), '—')}",
            f"Post Deploy          {_cell((stages.get('LIVE_SMOKE') or {}).get('status'), '—')}",
            f"Release SHA          {_cell(receipt.get('expected_release_sha') or receipt.get('release_sha'))}",
            f"Deployment ID        {_cell(receipt.get('deployment_id'))}",
            f"FINAL_STATUS         {status}",
        ]
    )
    return "\n".join(lines)

"""Attach persisted Strength evidence fields. Never add/remove/reorder S9 rows."""
from __future__ import annotations

from typing import Any

from app.research.duji_strength_evidence_contract_v1.constants import COMPONENT_FIELDS
from app.research.s9_signal_strength_absolute_scale_v1.display import strength_label


def attach_component_fields(
    rows: list[dict[str, Any]],
    components: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_code = {str(item.get("symbol") or ""): item for item in components}
    out: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        ev = by_code.get(str(item.get("ts_code") or "")) or {}
        for field in COMPONENT_FIELDS:
            item[field] = ev.get(field)
        item["n_hist"] = ev.get("n_hist")
        if "strength_score" in ev:
            item["strength_score"] = ev.get("strength_score")
            item["strength_label"] = strength_label(ev.get("strength_score"))
        out.append(item)
    return out

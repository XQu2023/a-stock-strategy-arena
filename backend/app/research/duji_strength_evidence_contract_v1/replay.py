"""Exact replay of persisted Strength evidence. Frozen math only."""
from __future__ import annotations

import json
from datetime import date
from typing import Any

import numpy as np

from app.research.duji_strength_evidence_contract_v1.constants import COMPONENT_FIELDS, STATUS_BLOCKED, STATUS_PASS
from app.research.duji_strength_evidence_contract_v1.errors import StrengthEvidenceError
from app.research.s9_signal_strength_absolute_scale_v1.constants import INPUT_FEATURES, MIN_REFERENCE_N
from app.research.s9_signal_strength_absolute_scale_v1.display import strength_label
from app.research.s9_signal_strength_absolute_scale_v1.score import build_past_only_expanding


def json_roundtrip(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False))


def values_equal(left: Any, right: Any) -> bool:
    return json_roundtrip(left) == json_roundtrip(right)


def replay_from_table(
    replay_table: list[dict[str, Any]],
    *,
    session: date,
) -> list[dict[str, Any]]:
    if not replay_table:
        return []
    today = session.isoformat()
    if any(str(row.get("signal_date") or "") > today for row in replay_table):
        raise StrengthEvidenceError("STRENGTH_FUTURE_LEAK", "replay table contains dates after session")
    dates = np.asarray([str(row.get("signal_date") or "") for row in replay_table])
    features = {}
    for name in INPUT_FEATURES:
        col = []
        for row in replay_table:
            raw = row.get(name)
            col.append(float(raw) if raw is not None else float("nan"))
        features[name] = np.asarray(col, dtype=np.float64)
    built = build_past_only_expanding(features, dates, min_reference_n=MIN_REFERENCE_N)
    if built["pit_violations"] != 0:
        raise StrengthEvidenceError("STRENGTH_PIT_VIOLATION", f"PIT_VIOLATIONS={built['pit_violations']}")
    n_hist = {name: 0 for name in INPUT_FEATURES}
    for row in replay_table:
        if str(row.get("signal_date") or "") >= today:
            continue
        for name in INPUT_FEATURES:
            if row.get(name) is not None:
                n_hist[name] += 1
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(replay_table):
        if str(row.get("signal_date") or "") != today:
            continue
        value = float(built["score"][idx])
        score = value if np.isfinite(value) else None
        item = {
            "signal_session": today,
            "symbol": row.get("ts_code"),
            "strength_score": score,
            "strength_label": strength_label(score),
            "n_hist": dict(n_hist),
        }
        for name in INPUT_FEATURES:
            raw = row.get(name)
            item[name] = raw
            pct = float(built["oriented"][name][idx])
            item[f"{name}_pct"] = pct if np.isfinite(pct) else None
        out.append(item)
    return out


def verify_replay(
    persisted: list[dict[str, Any]],
    replayed: list[dict[str, Any]],
) -> dict[str, Any]:
    if len(persisted) != len(replayed):
        raise StrengthEvidenceError(
            "STRENGTH_REPLAY_MISMATCH",
            f"row count persisted={len(persisted)} replayed={len(replayed)}",
        )
    mismatches = 0
    for left, right in zip(persisted, replayed):
        if str(left.get("symbol") or "") != str(right.get("symbol") or ""):
            mismatches += 1
            continue
        fields = ("strength_score", "strength_label", "n_hist") + COMPONENT_FIELDS
        if any(not values_equal(left.get(field), right.get(field)) for field in fields):
            mismatches += 1
    if mismatches:
        raise StrengthEvidenceError("STRENGTH_REPLAY_MISMATCH", f"mismatches={mismatches}")
    return {
        "final_status": STATUS_PASS,
        "replay_match": "100%",
        "compared": len(persisted),
        "mismatches": 0,
    }


def require_replay_pass(payload: dict[str, Any]) -> None:
    if payload.get("final_status") != STATUS_PASS:
        raise StrengthEvidenceError(STATUS_BLOCKED, "replay failed")

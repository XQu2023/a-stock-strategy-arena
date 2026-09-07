"""Deterministic check: freeze specs must match Day 2 registry + compute_feature."""
from __future__ import annotations

import ast
import inspect
from typing import Any

from app.research.autonomous.day2_engine import compute_feature
from app.research.autonomous.day2_registry import FEATURES, feature_registry_payload
from app.research.forward_evidence.constants import ORIGIN_D2_03, ORIGIN_D2_10
from app.research.forward_evidence.hashes import sha256_canonical, sha256_text

SOURCE_CONTRACTS: dict[str, dict[str, Any]] = {
    ORIGIN_D2_10: {
        "feature_id": ORIGIN_D2_10,
        "family": "VOLATILITY_RANGE",
        "decision_day": 3,
        "code": "range_vs_pre",
        "higher_means_more_early": True,
        "required_inputs": (
            "adj_high",
            "adj_low",
            "pre_range_T-4_through_T",
            "path_range_D+1_through_D+3",
        ),
        "formula_markers": (
            'code == "range_vs_pre"',
            'np.nanmean(pack["rng"][:, : k + 1], axis=1)',
            'pack["pre_range"]',
            "r[ok] / pre[ok]",
        ),
        "direction_substring": "higher range multiple",
        "pit_substring": "Path ranges through D+3",
    },
    ORIGIN_D2_03: {
        "feature_id": ORIGIN_D2_03,
        "family": "PRICE_RECOVERY_QUALITY",
        "decision_day": 3,
        "code": "close_vs_known_high",
        "higher_means_more_early": False,
        "required_inputs": (
            "adj_close",
            "adj_high",
            "path_D+1_through_D+3",
        ),
        "formula_markers": (
            'code == "close_vs_known_high"',
            '_running_high(pack["high"], k)',
            "close[ok] / peak[ok] - 1.0",
        ),
        "direction_substring": "more negative close-vs-known-high",
        "pit_substring": "only bars through D+3",
    },
}


class FreezeSourceMismatch(RuntimeError):
    """Freeze spec does not match the Day 2 source of truth."""


def source_registry_hash() -> str:
    return sha256_canonical(feature_registry_payload())


def source_registry_row(feature_id: str) -> dict[str, Any]:
    rows = [row for row in FEATURES if row["feature_id"] == feature_id]
    if len(rows) != 1:
        raise FreezeSourceMismatch(f"expected exactly one registry row for {feature_id}")
    return dict(rows[0])


def source_registry_row_hash(feature_id: str) -> str:
    return sha256_canonical(source_registry_row(feature_id))


def compute_feature_source() -> str:
    return inspect.getsource(compute_feature)


def compute_feature_source_hash() -> str:
    return sha256_text(compute_feature_source())


def _require(ok: bool, field: str, detail: str) -> None:
    if not ok:
        raise FreezeSourceMismatch(f"FREEZE_SOURCE_MISMATCH {field}: {detail}")


def _parse_compute_feature() -> ast.FunctionDef:
    tree = ast.parse(compute_feature_source())
    fn = tree.body[0]
    if not isinstance(fn, ast.FunctionDef) or fn.name != "compute_feature":
        raise FreezeSourceMismatch("compute_feature AST name mismatch")
    return fn


def _branch_source(code: str) -> str:
    src = compute_feature_source()
    marker = f'if code == "{code}":'
    start = src.find(marker)
    _require(start >= 0, "formula_semantics", f"missing branch {code}")
    rest = src[start:]
    nxt = rest.find("\n    if code == ", 1)
    return rest if nxt < 0 else rest[:nxt]


def check_registry_row(feature_id: str) -> dict[str, Any]:
    contract = SOURCE_CONTRACTS[feature_id]
    row = source_registry_row(feature_id)
    for key in ("feature_id", "family", "decision_day", "code", "higher_means_more_early"):
        _require(row[key] == contract[key], key, f"{row[key]!r} != {contract[key]!r}")
    _require(
        contract["direction_substring"] in str(row["expected_direction"]),
        "expected_direction",
        row["expected_direction"],
    )
    _require(
        contract["pit_substring"] in str(row["pit_justification"]),
        "pit_timing",
        row["pit_justification"],
    )
    return row


def check_compute_feature_branch(feature_id: str) -> str:
    contract = SOURCE_CONTRACTS[feature_id]
    _parse_compute_feature()
    branch = _branch_source(contract["code"])
    for marker in contract["formula_markers"]:
        _require(marker in branch, "formula_semantics", f"missing {marker!r} in {contract['code']}")
    return branch


def check_source_consistency(feature_id: str) -> dict[str, Any]:
    if feature_id not in SOURCE_CONTRACTS:
        raise FreezeSourceMismatch(f"unknown origin feature {feature_id}")
    row = check_registry_row(feature_id)
    branch = check_compute_feature_branch(feature_id)
    return {
        "feature_id": feature_id,
        "family": row["family"],
        "decision_day": row["decision_day"],
        "code": row["code"],
        "required_inputs": list(SOURCE_CONTRACTS[feature_id]["required_inputs"]),
        "expected_direction": row["expected_direction"],
        "higher_means_more_early": row["higher_means_more_early"],
        "pit_justification": row["pit_justification"],
        "definition": row["definition"],
        "source_registry_hash": source_registry_hash(),
        "source_registry_row_hash": source_registry_row_hash(feature_id),
        "source_compute_feature_hash": compute_feature_source_hash(),
        "compute_feature_branch": branch,
        "status": "PASS",
    }


def check_freeze_against_source(spec: dict[str, Any]) -> dict[str, Any]:
    origin = spec["origin_feature_id"]
    live = check_source_consistency(origin)
    checks = {
        "feature_id": spec["origin_feature_id"] == live["feature_id"],
        "family": spec["family"] == live["family"],
        "decision_day": spec["decision_day"] == live["decision_day"],
        "required_inputs": list(spec["required_inputs"]) == live["required_inputs"],
        "direction": spec["expected_direction"] == live["expected_direction"],
        "pit_timing": spec["pit_justification"] == live["pit_justification"],
        "source_registry_hash": spec["source_registry_hash"] == live["source_registry_hash"],
        "source_registry_row_hash": spec["source_registry_row_hash"] == live["source_registry_row_hash"],
        "source_compute_feature_hash": spec["source_compute_feature_hash"]
        == live["source_compute_feature_hash"],
        "formula_code": spec["source_code"] == live["code"],
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise FreezeSourceMismatch(f"FREEZE_SOURCE_MISMATCH fields={failed}")
    return {"status": "PASS", "checked": sorted(checks), "origin_feature_id": origin}

"""Phase 3.8.5 orthogonal-study spec. Classes frozen before return lookup."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.research.arena.s1_edge_location_spec import (
    BUCKET_IDS,
    G1_THRESHOLD,
    REQUIRED_HEAD,
    S1_SIGNALS_FROZEN,
)

SPEC_FILENAME = "s1_size_board_liquidity_orthogonal_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
LIQ_IDS = ("L1", "L2", "L3", "L4")
BOARD_GROUPS = ("BJ", "NON_BJ")
FAMILIES = (
    "LIQUIDITY_INDEPENDENT",
    "SIZE_INDEPENDENT",
    "BJ_INDEPENDENT",
    "INTERACTION_DOMINATED",
    "REGIME_DOMINATED",
    "RIGHT_TAIL_ONLY",
    "NO_STABLE_STRUCTURE",
    "MIXED",
)
WINDOWS = {
    "FULL": ("2017-01-01", "2026-08-18"),
    "EARLY": ("2017-01-01", "2021-12-31"),
    "FORWARD": ("2022-01-01", "2026-08-18"),
    "DRAW": ("2022-01-17", "2023-10-23"),
    "POST": ("2023-10-24", "2026-08-18"),
}
MIN_OVERLAP_N = 500
MIN_NONOVERLAP_N = 30
MIN_YEAR_N = 100


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("study_id") != "s1_size_board_liquidity_orthogonal_v1":
        errors.append("study_id mutated")
    if spec.get("required_head") != REQUIRED_HEAD:
        errors.append("required HEAD mutated")
    if int(spec.get("s1_signals_frozen") or 0) != S1_SIGNALS_FROZEN:
        errors.append("S1 signal freeze mutated")
    for key in (
        "portfolio_simulation",
        "strategy_mutation",
        "smallest_first_mutation",
        "gate_application",
        "parameter_search",
        "nav_mdd",
        "new_filter",
        "threshold_optimization",
    ):
        if spec.get(key) != "forbidden":
            errors.append(f"{key} must stay forbidden")
    if spec.get("not_trading_arena_v3") is not True:
        errors.append("V3 must remain forbidden")
    if spec.get("attribution_frozen_before_returns") is not True:
        errors.append("classes must be frozen before returns")
    if spec.get("classification_d_frozen") is not True:
        errors.append("classification D must stay frozen")
    if tuple(spec.get("families") or ()) != FAMILIES:
        errors.append("families mutated")
    ids = tuple(b["id"] for b in spec.get("size_buckets") or [])
    if ids != BUCKET_IDS:
        errors.append("size buckets mutated")
    liq = tuple(b["id"] for b in spec.get("liquidity_quartiles") or [])
    if liq != LIQ_IDS:
        errors.append("liquidity quartiles mutated")
    windows = spec.get("windows") or {}
    for name, (start, end) in WINDOWS.items():
        got = windows.get(name) or {}
        if got.get("start") != start or got.get("end") != end:
            errors.append(f"{name} window mutated")
    if int(spec.get("min_overlap_n") or 0) != MIN_OVERLAP_N:
        errors.append("min overlap n mutated")
    if int(spec.get("min_nonoverlap_n") or 0) != MIN_NONOVERLAP_N:
        errors.append("min nonoverlap n mutated")
    if abs(float(spec.get("g1_threshold") or 0) - G1_THRESHOLD) > 1e-15:
        errors.append("G1 threshold mutated")
    if spec.get("liquidity_primary") != "amount_rank_eligible_d":
        errors.append("primary liquidity mutated")
    return errors


def require_valid_spec(path: Path | None = None) -> dict[str, Any]:
    spec = load_spec(path)
    errors = validate_spec(spec)
    if errors:
        raise RuntimeError("; ".join(errors))
    return spec


def liq_quartile(pct: float | None) -> str | None:
    if pct is None or pct != pct:
        return None
    value = float(pct)
    if value < 0.0 or value > 1.0 + 1e-12:
        return None
    if value < 0.25:
        return "L1"
    if value < 0.50:
        return "L2"
    if value < 0.75:
        return "L3"
    return "L4"


def board_group(kind: str | None) -> str | None:
    if kind is None:
        return None
    return "BJ" if kind == "bj" else "NON_BJ"


def cell_status(n_overlap: int, n_nonoverlap: int) -> str:
    if n_overlap >= MIN_OVERLAP_N and n_nonoverlap >= MIN_NONOVERLAP_N:
        return "OK"
    return "INSUFFICIENT_CELL"


def _finite(value: object) -> bool:
    return value is not None and value == value


def _gap_tally(gaps: dict[str, Any], material_gap: float) -> dict[str, Any]:
    vals = [float(v) for v in gaps.values() if _finite(v)]
    material = [v for v in vals if abs(v) >= material_gap]
    n_pos = int(sum(v > 0 for v in material))
    n_neg = int(sum(v < 0 for v in material))
    n_same = max(n_pos, n_neg)
    sign = 0
    if n_pos > n_neg:
        sign = 1
    elif n_neg > n_pos:
        sign = -1
    return {
        "n_defined": len(vals),
        "n_material": len(material),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_same": n_same,
        "sign": sign,
    }


def ternary_from_tally(tally: dict[str, Any], yes_min: int, partly_min: int) -> str:
    n_same = int(tally["n_same"])
    if n_same >= yes_min and int(tally["sign"]) != 0:
        return "YES"
    if n_same >= partly_min:
        return "PARTLY"
    return "NO"


def robustness_class(n_same_direction: int, spec: dict[str, Any]) -> str:
    rules = spec["evidence_rules"]
    if n_same_direction >= int(rules["robustness_consistent_min"]):
        return "CONSISTENT"
    if n_same_direction >= int(rules["robustness_partial_min"]):
        return "PARTIAL"
    return "INCONSISTENT"


def classify_orthogonal(spec: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    """Frozen A-H. Uses non-overlap excess, conditional cells, DRAW/POST, trim."""
    rules = spec["evidence_rules"]
    gap = float(rules["material_gap"])
    liq_size = _gap_tally(metrics.get("liq_l1_minus_l4_by_size") or {}, gap)
    liq_sb = _gap_tally(metrics.get("liq_l1_minus_l4_by_size_board") or {}, gap)
    size_liq = _gap_tally(metrics.get("size_b1_minus_b4_by_liq") or {}, gap)
    size_lb = _gap_tally(metrics.get("size_b1_minus_b4_by_liq_board") or {}, gap)
    bj_sl = _gap_tally(metrics.get("bj_minus_nonbj_by_size_liq") or {}, gap)
    a = (
        ternary_from_tally(liq_size, int(rules["liq_size_yes_min"]), int(rules["liq_size_partly_min"]))
        == "YES"
        and ternary_from_tally(
            liq_sb, int(rules["liq_size_board_yes_min"]), int(rules["liq_size_board_partly_min"])
        )
        == "YES"
    )
    b = ternary_from_tally(
        size_liq, int(rules["size_liq_yes_min"]), int(rules["size_liq_partly_min"])
    ) == "YES" and (
        int(size_lb["n_defined"]) < int(rules["bj_partly_min"])
        or ternary_from_tally(
            size_lb, int(rules["size_liq_yes_min"]), int(rules["size_liq_partly_min"])
        )
        in {"YES", "PARTLY"}
    )
    c = ternary_from_tally(bj_sl, int(rules["bj_yes_min"]), int(rules["bj_partly_min"])) == "YES"
    draw_signs = metrics.get("liq_draw_sign_by_size") or {}
    post_signs = metrics.get("liq_post_sign_by_size") or {}
    n_reverse = 0
    n_both = 0
    for bucket in BUCKET_IDS:
        d_sign = draw_signs.get(bucket)
        p_sign = post_signs.get(bucket)
        if not _finite(d_sign) or not _finite(p_sign):
            continue
        if int(d_sign) == 0 or int(p_sign) == 0:
            continue
        n_both += 1
        if int(d_sign) != int(p_sign):
            n_reverse += 1
    e = n_both >= 2 and n_reverse >= int(rules["regime_reverse_min"])
    if n_both == 2 and n_reverse == 2:
        e = True
    right_share = metrics.get("right_tail_dependent_share")
    trimmed_dead = bool(metrics.get("winning_cells_trimmed_nonpositive"))
    f = (
        _finite(right_share)
        and float(right_share) >= float(rules["right_tail_share_min"])
        and trimmed_dead
        and not a
        and not b
        and not c
    )
    interaction = bool(metrics.get("extreme_cell")) or bool(metrics.get("liq_material_in_bj_only"))
    interaction = interaction or bool(metrics.get("size_material_in_l1_only"))
    d = (not a) and (not b) and (not c) and interaction
    hits: list[str] = []
    if a:
        hits.append("LIQUIDITY_INDEPENDENT")
    if b:
        hits.append("SIZE_INDEPENDENT")
    if c:
        hits.append("BJ_INDEPENDENT")
    if d:
        hits.append("INTERACTION_DOMINATED")
    if e:
        hits.append("REGIME_DOMINATED")
    if f:
        hits.append("RIGHT_TAIL_ONLY")
    main = [h for h in hits if h in {"LIQUIDITY_INDEPENDENT", "SIZE_INDEPENDENT", "BJ_INDEPENDENT"}]
    if e and not main:
        primary = "REGIME_DOMINATED"
    elif d and not main:
        primary = "INTERACTION_DOMINATED"
    elif f and not main:
        primary = "RIGHT_TAIL_ONLY"
    elif not main and not hits:
        primary = "NO_STABLE_STRUCTURE"
    elif len(main) == 1 and not e and not f:
        primary = main[0]
    elif not main:
        primary = hits[0]
    else:
        primary = "MIXED"
    return {
        "primary": primary,
        "hits": hits,
        "liq_size": liq_size,
        "liq_size_board": liq_sb,
        "size_liq": size_liq,
        "size_liq_board": size_lb,
        "bj_size_liq": bj_sl,
        "regime_n_both": n_both,
        "regime_n_reverse": n_reverse,
    }

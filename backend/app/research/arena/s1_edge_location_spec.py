"""Phase 3.8.4 S1 edge-location spec. Classes frozen before return lookup."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REQUIRED_HEAD = "1e0f998b5511fa126b50890da7d1d87c89275105"
S1_SIGNALS_FROZEN = 990977
G1_THRESHOLD = 0.026008710104439392
SPEC_FILENAME = "s1_edge_location_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
BUCKETS = (
    ("B1", 0.0, 0.01, False),
    ("B2", 0.01, 0.02, False),
    ("B3", 0.02, 0.05, False),
    ("B4", 0.05, 0.10, True),
)
BUCKET_IDS = tuple(b[0] for b in BUCKETS)
HORIZONS = (5, 10, 20, 40)
FAMILIES = (
    "EXTREME_LEFT_TAIL_IS_THE_EDGE",
    "TRADEABLE_SMALL_CAP_SWEET_SPOT",
    "SIZE_MONOTONIC",
    "BJ_SPECIFIC",
    "LIQUIDITY_SPECIFIC",
    "NO_STABLE_LOCATION",
    "MIXED",
)
WINDOWS = {
    "FULL": ("2017-01-01", "2026-08-18"),
    "TRAIN": ("2017-01-01", "2021-12-31"),
    "FORWARD": ("2022-01-01", "2026-08-18"),
    "DRAW": ("2022-01-17", "2023-10-23"),
    "POST": ("2023-10-24", "2026-08-18"),
}


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("study_id") != "s1_edge_location_v1":
        errors.append("study_id mutated")
    if spec.get("required_head") != REQUIRED_HEAD:
        errors.append("required HEAD mutated")
    if int(spec.get("s1_signals_frozen") or 0) != S1_SIGNALS_FROZEN:
        errors.append("S1 signal freeze mutated")
    if spec.get("portfolio_simulation") != "forbidden":
        errors.append("portfolio simulation must stay forbidden")
    if spec.get("strategy_mutation") != "forbidden":
        errors.append("strategy mutation must stay forbidden")
    if spec.get("smallest_first_mutation") != "forbidden":
        errors.append("smallest_first mutation must stay forbidden")
    if spec.get("gate_application") != "forbidden":
        errors.append("gate application must stay forbidden")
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
    windows = spec.get("windows") or {}
    for name, (start, end) in WINDOWS.items():
        got = windows.get(name) or {}
        if got.get("start") != start or got.get("end") != end:
            errors.append(f"{name} window mutated")
    if abs(float(spec.get("g1_threshold") or 0) - G1_THRESHOLD) > 1e-15:
        errors.append("G1 threshold mutated")
    return errors


def require_valid_spec(path: Path | None = None) -> dict[str, Any]:
    spec = load_spec(path)
    errors = validate_spec(spec)
    if errors:
        raise RuntimeError("; ".join(errors))
    return spec


def size_bucket(pct: float | None) -> str | None:
    if pct is None or pct != pct:
        return None
    value = float(pct)
    for name, lo, hi, closed in BUCKETS:
        if closed:
            if lo <= value <= hi + 1e-15:
                return name
        elif lo <= value < hi:
            return name
    return None


def buckets_partition_s1(pcts: list[float]) -> bool:
    labeled = [size_bucket(x) for x in pcts]
    if any(lab is None for lab in labeled):
        return False
    return set(labeled) <= set(BUCKET_IDS)


def _finite(value: object) -> bool:
    return value is not None and value == value


def classify_location(spec: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    """Frozen A-G. Uses non-overlap / years / DRAW-POST, not a preferred raw mean."""
    rules = spec["evidence_rules"]
    flat_max = float(rules["flat_spread_max"])
    gap = float(rules["material_gap"])
    year_min = float(rules["robust_year_share_min"])
    dead_years = int(rules["min_positive_excess_years_all_dead"])
    means = [metrics["nonoverlap_20d_mean"][b] for b in BUCKET_IDS]
    if any(not _finite(v) for v in means):
        return {"primary": "MIXED", "shape": "insufficient", "strongest": None, "weakest": None, "hits": []}
    seq = [float(v) for v in means]
    strongest = BUCKET_IDS[int(max(range(4), key=lambda i: seq[i]))]
    weakest = BUCKET_IDS[int(min(range(4), key=lambda i: seq[i]))]
    spread = max(seq) - min(seq)
    mono_up = seq[0] <= seq[1] <= seq[2] <= seq[3] and (seq[3] - seq[0]) >= gap
    mono_down = seq[0] >= seq[1] >= seq[2] >= seq[3] and (seq[0] - seq[3]) >= gap
    u_shape = seq[0] - min(seq[1], seq[2]) >= gap / 2 and seq[3] - min(seq[1], seq[2]) >= gap / 2
    if spread < flat_max:
        shape = "flat"
    elif mono_up:
        shape = "monotonic_up"
    elif mono_down:
        shape = "monotonic_down"
    elif u_shape:
        shape = "u_shape"
    else:
        shape = "unstable"
    pos_years = [int(metrics["positive_excess_years"][b]) for b in BUCKET_IDS]
    n_years = [int(metrics["available_years"][b]) for b in BUCKET_IDS]
    robust = {
        b: (n_years[i] > 0 and pos_years[i] / n_years[i] >= year_min)
        for i, b in enumerate(BUCKET_IDS)
    }
    all_dead = all(seq[i] <= 0.0 for i in range(4)) and all(pos_years[i] < dead_years for i in range(4))
    nonbj_spread = metrics.get("nonbj_20d_spread")
    bj_gap = metrics.get("bj_minus_nonbj_20d")
    liq_spread = metrics.get("liquidity_20d_spread")
    size_spread = spread
    hits: list[str] = []
    if all_dead:
        return {
            "primary": "NO_STABLE_LOCATION",
            "shape": shape,
            "strongest": strongest,
            "weakest": weakest,
            "hits": ["NO_STABLE_LOCATION"],
        }
    if (
        _finite(nonbj_spread)
        and _finite(bj_gap)
        and abs(float(nonbj_spread)) < flat_max
        and abs(float(bj_gap)) >= gap
    ):
        hits.append("BJ_SPECIFIC")
    if _finite(liq_spread) and float(liq_spread) >= max(size_spread, gap) and float(liq_spread) - size_spread >= 0.0:
        hits.append("LIQUIDITY_SPECIFIC")
    if shape in {"monotonic_up", "monotonic_down"} and not (
        shape == "monotonic_down" and strongest == "B1"
    ):
        hits.append("SIZE_MONOTONIC")
    if strongest in {"B2", "B3", "B4"} and (max(seq) - seq[0]) >= gap and robust[strongest]:
        hits.append("TRADEABLE_SMALL_CAP_SWEET_SPOT")
    if strongest == "B1" and (seq[0] - max(seq[1:])) >= gap / 2 and robust["B1"]:
        hits.append("EXTREME_LEFT_TAIL_IS_THE_EDGE")
    if not hits:
        primary = "MIXED"
    elif len(hits) == 1:
        primary = hits[0]
    elif "BJ_SPECIFIC" in hits and "LIQUIDITY_SPECIFIC" not in hits and "SIZE_MONOTONIC" not in hits:
        primary = "BJ_SPECIFIC"
    elif "LIQUIDITY_SPECIFIC" in hits and "SIZE_MONOTONIC" not in hits:
        primary = "LIQUIDITY_SPECIFIC"
    elif "SIZE_MONOTONIC" in hits:
        primary = "SIZE_MONOTONIC"
    elif "TRADEABLE_SMALL_CAP_SWEET_SPOT" in hits:
        primary = "TRADEABLE_SMALL_CAP_SWEET_SPOT"
    else:
        primary = "MIXED"
    if len(hits) >= 2 and primary in {"EXTREME_LEFT_TAIL_IS_THE_EDGE", "TRADEABLE_SMALL_CAP_SWEET_SPOT"}:
        primary = "MIXED"
    return {
        "primary": primary,
        "shape": shape,
        "strongest": strongest,
        "weakest": weakest,
        "hits": hits,
    }

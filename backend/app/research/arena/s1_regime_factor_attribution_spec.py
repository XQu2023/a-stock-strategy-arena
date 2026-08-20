"""Phase 3.8.3 regime/factor attribution spec. Classes frozen before PnL lookup."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ACCOUNTING_SHA = "f055dd6ad8a82e4ddb06e19b06d06ef7f04d09ea092ef64663866d9c6f50daa8"
PHASE_37_SHA = "c05ece3d62180b65a5063c25904c2fbed0d779e52508f486688d11afb775ca50"
REQUIRED_HEAD = "1e0f998b5511fa126b50890da7d1d87c89275105"
FROZEN_CLASSIFICATION = "D"
SPEC_FILENAME = "s1_regime_factor_attribution_v1_spec.json"
SPEC_PATH = Path(__file__).with_name(SPEC_FILENAME)
FAMILIES = (
    "MARKET_REGIME_FAILURE",
    "EXTREME_MICROCAP_FACTOR",
    "BJ_BOARD_DOMINATED",
    "HORIZON_MISMATCH",
    "COMMON_FACTOR_CLUSTER",
    "MULTI_FACTOR_FAILURE",
    "UNEXPLAINED",
)
IDENTITY_MDD = {
    "G1": 0.513729687884851,
    "G2": 0.48046524757000497,
}
IDENTITY_WINDOWS = {
    "G1": {"peak": "2022-01-17", "trough": "2023-10-23", "sessions": 425},
    "G2": {"peak": "2022-01-20", "trough": "2023-10-23", "sessions": 422},
}
G1_THRESHOLD = 0.026008710104439392
G2_THRESHOLD = 0.03787724807724238
SIZE_BUCKETS = (
    ("p00_p02", 0.0, 0.02),
    ("p02_p05", 0.02, 0.05),
    ("p05_p10", 0.05, 0.10),
    ("p10_plus", 0.10, 1.01),
)
LIQ_BUCKETS = (
    ("L1_low", 0.0, 0.20),
    ("L2", 0.20, 0.40),
    ("L3", 0.40, 0.60),
    ("L4", 0.60, 0.80),
    ("L5_high", 0.80, 1.01),
)
HORIZONS = (1, 3, 5, 10, 20)
BOARDS = ("main", "chinext", "star", "bj")


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or SPEC_PATH).read_text(encoding="utf-8"))


def validate_spec(spec: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if spec.get("study_id") != "s1_regime_factor_attribution_v1":
        errors.append("study_id mutated")
    if spec.get("required_head") != REQUIRED_HEAD:
        errors.append("required HEAD mutated")
    if spec.get("accounting_spec_sha256") != ACCOUNTING_SHA:
        errors.append("accounting SHA mutated")
    if spec.get("phase_3_7_spec_sha256") != PHASE_37_SHA:
        errors.append("Phase 3.7 SHA mutated")
    if spec.get("classification_d_frozen") is not True:
        errors.append("classification D must stay frozen")
    if spec.get("frozen_classification") != FROZEN_CLASSIFICATION:
        errors.append("frozen classification mutated")
    if spec.get("not_trading_arena_v3") is not True:
        errors.append("V3 must remain forbidden")
    if spec.get("strategy_mutation") != "forbidden":
        errors.append("strategy mutation must stay forbidden")
    if spec.get("strategy_counterfactual_replay") != "forbidden":
        errors.append("counterfactual replay must stay forbidden")
    if spec.get("s9_replay") != "forbidden":
        errors.append("S9 replay must stay forbidden")
    if spec.get("attribution_frozen_before_pnl") is not True:
        errors.append("classes must be frozen before PnL")
    if spec.get("classification_rule") != "exactly_one_hit_else_multi_or_unexplained":
        errors.append("classification rule mutated")
    if tuple(spec.get("families") or ()) != FAMILIES:
        errors.append("families mutated")
    identity = spec.get("identity_mdd") or {}
    for name, value in IDENTITY_MDD.items():
        got = identity.get(name)
        if not isinstance(got, (int, float)) or abs(float(got) - value) > 1e-15:
            errors.append(f"{name} identity MDD mutated")
    windows = spec.get("identity_windows") or {}
    for name, expected in IDENTITY_WINDOWS.items():
        got = windows.get(name) or {}
        if got.get("peak") != expected["peak"] or got.get("trough") != expected["trough"]:
            errors.append(f"{name} identity window mutated")
        if int(got.get("sessions") or 0) != expected["sessions"]:
            errors.append(f"{name} identity sessions mutated")
    if abs(float(spec.get("g1_threshold") or 0) - G1_THRESHOLD) > 1e-15:
        errors.append("G1 threshold mutated")
    if abs(float(spec.get("g2_threshold") or 0) - G2_THRESHOLD) > 1e-15:
        errors.append("G2 threshold mutated")
    size_ids = tuple(b["id"] for b in spec.get("size_buckets") or [])
    if size_ids != tuple(b[0] for b in SIZE_BUCKETS):
        errors.append("size buckets mutated")
    liq_ids = tuple(b["id"] for b in spec.get("liquidity_buckets") or [])
    if liq_ids != tuple(b[0] for b in LIQ_BUCKETS):
        errors.append("liquidity buckets mutated")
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
    for name, lo, hi in SIZE_BUCKETS:
        if lo <= float(pct) < hi:
            return name
    return None


def liquidity_bucket(pct: float | None) -> str | None:
    if pct is None or pct != pct:
        return None
    for name, lo, hi in LIQ_BUCKETS:
        if lo <= float(pct) < hi:
            return name
    return None


def family_hits(spec: dict[str, Any], metrics: dict[str, Any]) -> list[str]:
    """Frozen evidence. Do not add families after seeing names or PnL."""
    rules = spec["evidence_rules"]
    hits: list[str] = []
    mkt = rules["MARKET_REGIME_FAILURE"]
    elig = metrics.get("eligible_period_return")
    gap = metrics.get("fill_minus_eligible_5d")
    if (
        elig is not None
        and gap is not None
        and float(elig) < float(mkt["eligible_period_return_max"])
        and float(gap) >= float(mkt["fill_minus_eligible_5d_min"])
    ):
        hits.append("MARKET_REGIME_FAILURE")
    micro = rules["EXTREME_MICROCAP_FACTOR"]
    med = metrics.get("fill_median_size_pct")
    p75 = metrics.get("fill_p75_size_pct")
    vs_s1 = metrics.get("fill_minus_s1_opp_median_size")
    tiny_share = metrics.get("p00_p02_loss_share")
    extreme_level = (
        med is not None and float(med) <= float(micro["fill_median_size_pct_max"])
    ) or (
        p75 is not None and float(p75) <= float(micro["fill_p75_size_pct_max"])
    )
    skewed = vs_s1 is not None and float(vs_s1) <= float(micro["fill_minus_s1_opp_median_max"])
    tiny_loss = tiny_share is not None and float(tiny_share) >= float(micro["p00_p02_loss_share_min"])
    if extreme_level and skewed and tiny_loss:
        hits.append("EXTREME_MICROCAP_FACTOR")
    bj = rules["BJ_BOARD_DOMINATED"]
    bj_share = metrics.get("bj_loss_share")
    if bj_share is not None and float(bj_share) >= float(bj["bj_loss_share_min"]):
        hits.append("BJ_BOARD_DOMINATED")
    hz = rules["HORIZON_MISMATCH"]
    m5 = metrics.get("label_5d_mean")
    m20 = metrics.get("label_20d_mean")
    if (
        m5 is not None
        and m20 is not None
        and hz.get("label_5d_must_be_negative") is True
        and hz.get("label_20d_must_be_positive") is True
        and float(m5) < 0.0
        and float(m20) > 0.0
    ):
        hits.append("HORIZON_MISMATCH")
    cf = rules["COMMON_FACTOR_CLUSTER"]
    rho = metrics.get("median_pairwise_corr")
    n_eff = metrics.get("n_eff")
    breadth = metrics.get("major_loss_pct_negative")
    clustered = (
        (rho is not None and float(rho) >= float(cf["median_pairwise_corr_min"]))
        or (n_eff is not None and float(n_eff) <= float(cf["n_eff_max"]))
        or (
            breadth is not None
            and float(breadth) >= float(cf["major_loss_pct_negative_min"])
        )
    )
    if clustered:
        hits.append("COMMON_FACTOR_CLUSTER")
    return hits


def classify_failure(spec: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    hits = family_hits(spec, metrics)
    if len(hits) == 0:
        primary = "UNEXPLAINED"
    elif len(hits) == 1:
        primary = hits[0]
    else:
        primary = "MULTI_FACTOR_FAILURE"
    return {"primary": primary, "hits": hits, "frozen_classification": "D"}

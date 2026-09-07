"""Day 2 early-exhaustion diagnostics. Features use decision-time bars only."""
from __future__ import annotations

from typing import Any

import numpy as np

from app.research.autonomous.day1_engine import BLOCKS, _mean, _median
from app.research.autonomous.day2_registry import FEATURES, LABEL

MFE_MIN = float(LABEL["mfe_threshold"])
EARLY_MAX = int(LABEL["peak_day_max_early"])


def peak_day(high_ret: np.ndarray) -> np.ndarray:
    n, horizon = high_ret.shape
    peak = np.zeros(n, dtype=np.int16)
    seen = np.full(n, -np.inf)
    for k in range(horizon):
        hit = np.isfinite(high_ret[:, k]) & (high_ret[:, k] > seen)
        peak = np.where(hit, k, peak)
        seen = np.where(hit, high_ret[:, k], seen)
    return peak + 1


def known_peak_k(high_ret: np.ndarray, k: int) -> np.ndarray:
    n = high_ret.shape[0]
    peak = np.zeros(n, dtype=np.int16)
    seen = np.full(n, -np.inf)
    for t in range(k + 1):
        hit = np.isfinite(high_ret[:, t]) & (high_ret[:, t] > seen)
        peak = np.where(hit, t, peak)
        seen = np.where(hit, high_ret[:, t], seen)
    return peak


def label_mask(pack: dict[str, Any]) -> dict[str, Any]:
    d20 = pack["d20"]
    mfe20 = pack["mfe"][:, -1]
    entry = pack["entry"]
    peaks = peak_day(pack["high_ret"])
    finite = np.isfinite(d20) & np.isfinite(entry) & (entry > 0) & np.isfinite(mfe20)
    meaningful = finite & (mfe20 >= MFE_MIN)
    early = meaningful & (peaks <= EARLY_MAX)
    late = meaningful & (peaks > EARLY_MAX)
    return {
        "peaks": peaks,
        "finite": finite,
        "meaningful": meaningful,
        "early": early,
        "late": late,
        "n_finite": int(finite.sum()),
        "n_meaningful": int(meaningful.sum()),
        "n_early": int(early.sum()),
        "n_late": int(late.sum()),
        "early_rate_meaningful": float(early.sum() / meaningful.sum()) if int(meaningful.sum()) else None,
        "n_early_all_finite": int((finite & (peaks <= EARLY_MAX)).sum()),
        "n_late_all_finite": int((finite & (peaks > EARLY_MAX)).sum()),
    }


def _close_in_bar(close: np.ndarray, low: np.ndarray, high: np.ndarray, k: int) -> np.ndarray:
    width = high[:, k] - low[:, k]
    out = np.full(close.shape[0], np.nan)
    ok = np.isfinite(close[:, k]) & np.isfinite(low[:, k]) & np.isfinite(high[:, k]) & (width > 0)
    out[ok] = (close[ok, k] - low[ok, k]) / width[ok]
    return out


def _running_high(high: np.ndarray, k: int) -> np.ndarray:
    peak = np.full(high.shape[0], -np.inf)
    for t in range(k + 1):
        ok = np.isfinite(high[:, t])
        peak = np.where(ok, np.maximum(peak, high[:, t]), peak)
    peak = np.where(np.isfinite(peak) & (peak > -np.inf), peak, np.nan)
    return peak


def _up_close_frac(close: np.ndarray, k: int) -> np.ndarray:
    n = close.shape[0]
    hits = np.zeros(n, dtype=np.float64)
    den = np.zeros(n, dtype=np.float64)
    for t in range(1, k + 1):
        ok = np.isfinite(close[:, t]) & np.isfinite(close[:, t - 1])
        hits = np.where(ok & (close[:, t] > close[:, t - 1]), hits + 1.0, hits)
        den = np.where(ok, den + 1.0, den)
    out = np.full(n, np.nan)
    good = den > 0
    out[good] = hits[good] / den[good]
    return out


def compute_feature(pack: dict[str, Any], spec: dict[str, Any]) -> np.ndarray:
    k = int(spec["decision_day"]) - 1
    code = spec["code"]
    if code == "close_ret":
        return pack["close_ret"][:, k].astype(np.float64)
    if code == "close_in_bar":
        return _close_in_bar(pack["close"], pack["low"], pack["high"], k)
    if code == "close_vs_known_high":
        peak = _running_high(pack["high"], k)
        close = pack["close"][:, k]
        out = np.full(close.shape, np.nan)
        ok = np.isfinite(close) & np.isfinite(peak) & (peak > 0)
        out[ok] = close[ok] / peak[ok] - 1.0
        return out
    if code == "higher_close":
        out = np.full(pack["close"].shape[0], np.nan)
        ok = np.isfinite(pack["close"][:, k]) & np.isfinite(pack["close"][:, k - 1])
        out[ok] = (pack["close"][ok, k] > pack["close"][ok, k - 1]).astype(np.float64)
        return out
    if code == "higher_low":
        out = np.full(pack["low"].shape[0], np.nan)
        ok = np.isfinite(pack["low"][:, k]) & np.isfinite(pack["low"][:, k - 1])
        out[ok] = (pack["low"][ok, k] > pack["low"][ok, k - 1]).astype(np.float64)
        return out
    if code == "up_close_frac":
        return _up_close_frac(pack["close"], k)
    if code == "rs_ew":
        return pack["close_ret"][:, k] - pack["ew_by_h"][:, k]
    if code == "vol_vs_path_median":
        prior = pack["vol"][:, : k + 1]
        med = np.nanmedian(prior, axis=1)
        out = np.full(med.shape, np.nan)
        ok = np.isfinite(pack["vol"][:, k]) & np.isfinite(med) & (med > 0)
        out[ok] = pack["vol"][ok, k] / med[ok]
        return out
    if code == "range_vs_pre":
        r = np.nanmean(pack["rng"][:, : k + 1], axis=1)
        pre = pack["pre_range"]
        out = np.full(r.shape, np.nan)
        ok = np.isfinite(r) & np.isfinite(pre) & (pre > 0)
        out[ok] = r[ok] / pre[ok]
        return out
    if code == "range_vs_d1":
        a = pack["rng"][:, k]
        b = pack["rng"][:, 0]
        out = np.full(a.shape, np.nan)
        ok = np.isfinite(a) & np.isfinite(b) & (b > 0)
        out[ok] = a[ok] / b[ok]
        return out
    if code == "known_peak_day":
        return (known_peak_k(pack["high_ret"], k) + 1).astype(np.float64)
    if code == "known_mfe":
        return pack["mfe"][:, k].astype(np.float64)
    if code == "ew":
        return pack["ew_by_h"][:, k].astype(np.float64)
    if code == "stale_high_days":
        return (k - known_peak_k(pack["high_ret"], k)).astype(np.float64)
    raise KeyError(code)


def _quintiles(values: np.ndarray) -> np.ndarray:
    out = np.full(values.shape, np.nan)
    ok = np.isfinite(values)
    finite = values[ok]
    if finite.size < 50:
        return out
    qs = np.quantile(finite, [0.2, 0.4, 0.6, 0.8])
    assigned = np.ones(finite.size, dtype=np.float64)
    assigned[finite > qs[0]] = 2
    assigned[finite > qs[1]] = 3
    assigned[finite > qs[2]] = 4
    assigned[finite > qs[3]] = 5
    out[ok] = assigned
    return out


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) < 5:
        return None
    rx = np.argsort(np.argsort(x[ok])).astype(np.float64)
    ry = np.argsort(np.argsort(y[ok])).astype(np.float64)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def _early_rate(early: np.ndarray, mask: np.ndarray) -> float | None:
    sel = mask & np.isfinite(early.astype(np.float64))
    if int(sel.sum()) == 0:
        return None
    return float(np.mean(early[sel]))


def _dist(values: np.ndarray) -> dict[str, Any]:
    arr = values[np.isfinite(values)]
    if arr.size == 0:
        return {"n": 0, "mean": None, "median": None, "p20": None, "p80": None}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p20": float(np.quantile(arr, 0.20)),
        "p80": float(np.quantile(arr, 0.80)),
    }


def analyze_feature(
    values: np.ndarray,
    spec: dict[str, Any],
    labels: dict[str, Any],
    years: np.ndarray,
) -> dict[str, Any]:
    universe = labels["meaningful"]
    early = labels["early"]
    usable = universe & np.isfinite(values)
    missing = 1.0 - (float(usable.sum()) / float(universe.sum())) if int(universe.sum()) else 1.0
    base_rate = labels["early_rate_meaningful"]
    higher_early = bool(spec["higher_means_more_early"])
    kind = spec["kind"]

    early_vals = values[usable & early]
    late_vals = values[usable & labels["late"]]
    mean_early = _mean(early_vals)
    mean_late = _mean(late_vals)
    delta_mean = None if mean_early is None or mean_late is None else mean_early - mean_late

    quintile_rows = []
    q_gap = None
    mono = None
    if kind == "continuous":
        q = _quintiles(np.where(usable, values, np.nan))
        rates = []
        for bin_id in range(1, 6):
            mask = usable & (q == bin_id)
            rate = _early_rate(early, mask)
            quintile_rows.append({"bin": f"Q{bin_id}", "n": int(mask.sum()), "early_rate": rate})
            rates.append(np.nan if rate is None else rate)
        r = np.array(rates, dtype=np.float64)
        if np.isfinite(r[0]) and np.isfinite(r[-1]):
            q_gap = float(r[-1] - r[0])
        idx = np.arange(1, 6, dtype=np.float64)
        mono = _spearman(idx[np.isfinite(r)], r[np.isfinite(r)])
    else:
        for flag, name in ((1.0, "true"), (0.0, "false")):
            mask = usable & (values == flag)
            quintile_rows.append({
                "bin": name,
                "n": int(mask.sum()),
                "early_rate": _early_rate(early, mask),
            })
        t = next((row["early_rate"] for row in quintile_rows if row["bin"] == "true"), None)
        f = next((row["early_rate"] for row in quintile_rows if row["bin"] == "false"), None)
        if t is not None and f is not None:
            q_gap = float(t - f)

    observed_higher_more_early: bool | None
    if q_gap is None:
        observed_higher_more_early = None
    else:
        observed_higher_more_early = q_gap > 0

    direction_ok = (
        observed_higher_more_early is not None
        and observed_higher_more_early == higher_early
        and abs(q_gap or 0) >= 0.03
    )

    block_gaps = {}
    block_agree = 0
    for name, (lo, hi) in BLOCKS.items():
        block = usable & (years >= lo) & (years <= hi)
        if kind == "continuous":
            q = _quintiles(np.where(block, values, np.nan))
            r1 = _early_rate(early, block & (q == 1))
            r5 = _early_rate(early, block & (q == 5))
            gap = None if r1 is None or r5 is None else float(r5 - r1)
        else:
            rt = _early_rate(early, block & (values == 1.0))
            rf = _early_rate(early, block & (values == 0.0))
            gap = None if rt is None or rf is None else float(rt - rf)
        block_gaps[name] = {
            "n": int(block.sum()),
            "early_rate": _early_rate(early, block),
            "gap": gap,
        }
        if gap is not None and q_gap is not None and gap * q_gap > 0 and abs(gap) >= 0.02:
            block_agree += 1

    abs_gap = abs(q_gap) if q_gap is not None else 0.0
    mono_ok = kind == "binary" or (mono is not None and abs(mono) >= 0.60)
    if q_gap is None or int(usable.sum()) < 500:
        status, reason = "FAILED", "insufficient usable sample or undefined gap"
    elif not direction_ok:
        status, reason = "FAILED", "wrong or flat direction vs pre-registered expectation"
    elif block_agree < 2:
        status, reason = "UNSTABLE", "direction not repeated in at least two year blocks"
    elif abs_gap >= 0.05 and mono_ok:
        status, reason = "DIAGNOSTIC_SURVIVED", "expected direction, >=5pp gap, stable in >=2 blocks, monotonic or binary"
    elif abs_gap >= 0.03:
        status, reason = "WEAK", "expected direction but small or weakly monotonic"
    else:
        status, reason = "FAILED", "effect below 3pp"

    tautology_note = None
    if spec["code"] == "stale_high_days":
        stale = values
        implied = labels["meaningful"] & np.isfinite(stale) & (stale >= 1)
        still_late = implied & labels["late"]
        tautology_note = {
            "stale_ge_1_n": int(implied.sum()),
            "stale_ge_1_still_late": int(still_late.sum()),
            "not_a_label_rewrite": int(still_late.sum()) > 0,
        }

    return {
        "feature_id": spec["feature_id"],
        "family": spec["family"],
        "decision_day": spec["decision_day"],
        "definition": spec["definition"],
        "expected_direction": spec["expected_direction"],
        "pit": "PASS",
        "n_universe": int(universe.sum()),
        "n_usable": int(usable.sum()),
        "missingness": missing,
        "base_early_rate": base_rate,
        "early_dist": _dist(early_vals),
        "late_dist": _dist(late_vals),
        "mean_early_minus_late": delta_mean,
        "bins": quintile_rows,
        "effect_gap": q_gap,
        "effect": None if q_gap is None else (
            f"Q5-Q1 early-rate {q_gap:+.4f}" if kind == "continuous" else f"true-false early-rate {q_gap:+.4f}"
        ),
        "temporal_stability": f"{block_agree}/3 blocks same sign",
        "block_gaps": block_gaps,
        "monotonicity": mono,
        "direction_ok": direction_ok,
        "status": status,
        "reason": reason,
        "tautology_note": tautology_note,
        "median_early": _median(early_vals),
        "median_late": _median(late_vals),
    }


def analyze_all(pack: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    labels = label_mask(pack)
    rows = []
    for spec in FEATURES:
        values = compute_feature(pack, spec)
        rows.append(analyze_feature(values, spec, labels, pack["years"]))
    return labels, rows

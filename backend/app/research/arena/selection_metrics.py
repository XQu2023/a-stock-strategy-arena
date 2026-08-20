"""Selection-edge metrics. Labels never re-enter engine parameters."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from app.research.arena.selection_spec import ALL_IDS, ENGINE_IDS, HORIZONS

RTS_WEIGHTS = {
    "excess_mean_20d": 0.30,
    "p_ge_20": 0.25,
    "p_ge_30": 0.20,
    "p95_20d": 0.15,
    "median_20d": 0.10,
}


def _pct(values: np.ndarray, q: float) -> float | None:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(np.percentile(finite, q))


def _rate(values: np.ndarray, pred) -> float | None:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(np.mean(pred(finite)))


def horizon_stats(ret: np.ndarray, excess: np.ndarray) -> dict[str, Any]:
    finite = ret[np.isfinite(ret)]
    ex = excess[np.isfinite(excess)]
    return {
        "n": int(finite.size),
        "mean": None if finite.size == 0 else float(np.mean(finite)),
        "median": None if finite.size == 0 else float(np.median(finite)),
        "win_rate": _rate(ret, lambda x: x > 0),
        "excess_mean": None if ex.size == 0 else float(np.mean(ex)),
        "excess_median": None if ex.size == 0 else float(np.median(ex)),
        "p_ge_5": _rate(ret, lambda x: x >= 0.05),
        "p_ge_10": _rate(ret, lambda x: x >= 0.10),
        "p_ge_20": _rate(ret, lambda x: x >= 0.20),
        "p_ge_30": _rate(ret, lambda x: x >= 0.30),
        "p_ge_50": _rate(ret, lambda x: x >= 0.50),
        "p_le_m5": _rate(ret, lambda x: x <= -0.05),
        "p_le_m10": _rate(ret, lambda x: x <= -0.10),
        "p_le_m20": _rate(ret, lambda x: x <= -0.20),
        "p10": _pct(ret, 10),
        "p25": _pct(ret, 25),
        "p50": _pct(ret, 50),
        "p75": _pct(ret, 75),
        "p90": _pct(ret, 90),
        "p95": _pct(ret, 95),
        "p99": _pct(ret, 99),
    }


def cohort_mask(n_days: int, stride: int) -> np.ndarray:
    idx = np.arange(n_days)
    return (idx % stride) == 0


def _mu_sd(values: list[float | None]) -> tuple[float, float]:
    arr = np.array([np.nan if v is None else v for v in values], dtype=np.float64)
    mu = float(np.nanmean(arr))
    sd = float(np.nanstd(arr))
    if not np.isfinite(mu):
        mu = 0.0
    if not np.isfinite(sd) or sd == 0:
        sd = 0.0
    return mu, sd


def zscore(values: list[float | None]) -> list[float]:
    mu, sd = _mu_sd(values)
    if sd == 0:
        return [0.0 for _ in values]
    out: list[float] = []
    for value in values:
        if value is None or not np.isfinite(value):
            out.append(0.0)
        else:
            out.append(float((value - mu) / sd))
    return out


def _std_one(value: float | None, mu: float, sd: float) -> float:
    if value is None or not np.isfinite(value) or sd == 0:
        return 0.0
    return float((value - mu) / sd)


def right_tail_scores(rows: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Z-score across S1-S9. S0 is scored on the same scale but does not enter the fit."""
    ids = list(ENGINE_IDS)
    stats = {
        "excess_mean_20d": _mu_sd([rows[i]["h20"]["excess_mean"] for i in ids]),
        "p_ge_20": _mu_sd([rows[i]["h20"]["p_ge_20"] for i in ids]),
        "p_ge_30": _mu_sd([rows[i]["h20"]["p_ge_30"] for i in ids]),
        "p95_20d": _mu_sd([rows[i]["h20"]["p95"] for i in ids]),
        "median_20d": _mu_sd([rows[i]["h20"]["median"] for i in ids]),
    }
    out: dict[str, float] = {}
    for sid in ALL_IDS:
        if sid not in rows:
            continue
        h20 = rows[sid]["h20"]
        out[sid] = (
            RTS_WEIGHTS["excess_mean_20d"] * _std_one(h20["excess_mean"], *stats["excess_mean_20d"])
            + RTS_WEIGHTS["p_ge_20"] * _std_one(h20["p_ge_20"], *stats["p_ge_20"])
            + RTS_WEIGHTS["p_ge_30"] * _std_one(h20["p_ge_30"], *stats["p_ge_30"])
            + RTS_WEIGHTS["p95_20d"] * _std_one(h20["p95"], *stats["p95_20d"])
            + RTS_WEIGHTS["median_20d"] * _std_one(h20["median"], *stats["median_20d"])
        )
    return out


def robustness_row(
    h20: dict[str, Any],
    years: dict[str, Any],
    regimes: dict[str, Any],
    n_signals: int,
    cohort_h20: dict[str, Any] | None = None,
) -> dict[str, Any]:
    year_items = [item for item in years.values() if item.get("excess_mean") is not None]
    n_years = len(year_items)
    n_pos = sum(1 for item in year_items if (item.get("excess_mean") or 0) > 0)
    bear = (regimes.get("BEAR") or {}).get("excess_mean")
    cohort_excess = None if cohort_h20 is None else cohort_h20.get("excess_mean")
    cohort_positive = cohort_excess is not None and cohort_excess > 0
    year_frac = 0.0 if n_years == 0 else n_pos / n_years
    return {
        "positive_excess_years": n_pos,
        "years": n_years,
        "positive_excess_year_frac": None if n_years == 0 else year_frac,
        "bear_excess_20d": bear,
        "median_excess_20d": h20.get("excess_median"),
        "cohort_excess_20d": cohort_excess,
        "cohort_positive": cohort_positive,
        "signals": n_signals,
        "signals_adequate": n_signals >= 200,
        "rank_key": [
            year_frac,
            1.0 if bear is not None and bear > 0 else 0.0,
            h20.get("excess_median") or 0.0,
            1.0 if cohort_positive else 0.0,
            1.0 if n_signals >= 200 else 0.0,
        ],
    }


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 0.0
    return inter / union


def overlap_matrix(masks: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    ids = list(ENGINE_IDS)
    return {a: {b: round(jaccard(masks[a], masks[b]), 6) for b in ids} for a in ids}


def summarize_engine(
    *,
    sid: str,
    mask: np.ndarray,
    dates,
    symbols: tuple[str, ...],
    later_delisted: np.ndarray,
    regimes: np.ndarray,
    circ_mv: np.ndarray,
    eligible: np.ndarray,
    rets: dict[int, np.ndarray],
    excess: dict[int, np.ndarray],
    mfe: np.ndarray,
    mae: np.ndarray,
    quintile: np.ndarray | None,
) -> dict[str, Any]:
    n_days, _n_sym = mask.shape
    picks = np.argwhere(mask)
    n_signals = int(picks.shape[0])
    uniq = {int(j) for _, j in picks} if n_signals else set()
    later_n = 0
    if n_signals:
        later_n = int(later_delisted[picks[:, 1]].sum())

    def gather(arr: np.ndarray) -> np.ndarray:
        if n_signals == 0:
            return np.array([], dtype=np.float64)
        return arr[picks[:, 0], picks[:, 1]]

    horizons = {}
    for h in HORIZONS:
        ret = gather(rets[h])
        ex = gather(excess[h])
        horizons[f"h{h}"] = horizon_stats(ret, ex)
    mfe_v = gather(mfe)
    mae_v = gather(mae)
    horizons["h20"]["mfe_median"] = None if mfe_v.size == 0 else float(np.nanmedian(mfe_v))
    horizons["h20"]["mfe_p90"] = _pct(mfe_v, 90)
    horizons["h20"]["mfe_p95"] = _pct(mfe_v, 95)
    horizons["h20"]["mae_median"] = None if mae_v.size == 0 else float(np.nanmedian(mae_v))
    horizons["h20"]["mae_p10"] = _pct(mae_v, 10)

    years: dict[str, Any] = {}
    ret20 = rets[20]
    ex20 = excess[20]
    by_year: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for i, j in picks:
        day = dates[int(i)]
        r = ret20[i, j]
        e = ex20[i, j]
        if np.isfinite(r):
            by_year[day.year].append((float(r), float(e) if np.isfinite(e) else float("nan")))
    for year in range(2017, 2027):
        rows = by_year.get(year) or []
        r = np.array([a for a, _ in rows], dtype=np.float64)
        e = np.array([b for _, b in rows], dtype=np.float64)
        years[str(year)] = {
            "signals": len(rows),
            "mean": None if r.size == 0 else float(np.mean(r)),
            "median": None if r.size == 0 else float(np.median(r)),
            "win_rate": _rate(r, lambda x: x > 0),
            "excess_mean": None if not np.isfinite(e).any() else float(np.nanmean(e)),
            "p_ge_20": _rate(r, lambda x: x >= 0.20),
        }

    regime_out = {}
    names = {0: "BEAR", 1: "NEUTRAL", 2: "BULL"}
    for code, name in names.items():
        sel = [p for p in picks if regimes[int(p[0])] == code]
        r = np.array([ret20[i, j] for i, j in sel], dtype=np.float64) if sel else np.array([])
        e = np.array([ex20[i, j] for i, j in sel], dtype=np.float64) if sel else np.array([])
        regime_out[name] = {
            "signals": len(sel),
            "excess_mean": None if not np.isfinite(e).any() else float(np.nanmean(e)),
            "mean": None if r.size == 0 or not np.isfinite(r).any() else float(np.nanmean(r)),
        }

    size_out = None
    if quintile is not None:
        size_out = {}
        for q in range(1, 6):
            sel = [p for p in picks if quintile[int(p[0]), int(p[1])] == q]
            r = np.array([ret20[i, j] for i, j in sel], dtype=np.float64) if sel else np.array([])
            e = np.array([ex20[i, j] for i, j in sel], dtype=np.float64) if sel else np.array([])
            size_out[f"Q{q}"] = {
                "signals": len(sel),
                "excess_mean": None if not np.isfinite(e).any() else float(np.nanmean(e)),
                "mean": None if r.size == 0 or not np.isfinite(r).any() else float(np.nanmean(r)),
            }

    cohort = {}
    for h in HORIZONS:
        stride = h
        keep = cohort_mask(n_days, stride)
        sub = mask & keep[:, None]
        sub_picks = np.argwhere(sub)
        r = rets[h][sub_picks[:, 0], sub_picks[:, 1]] if sub_picks.size else np.array([])
        e = excess[h][sub_picks[:, 0], sub_picks[:, 1]] if sub_picks.size else np.array([])
        cohort[f"h{h}"] = horizon_stats(r, e)

    return {
        "id": sid,
        "signals": n_signals,
        "unique_symbols": len(uniq),
        "later_delisted_signals": later_n,
        "later_delisted_pct": 0.0 if n_signals == 0 else later_n / n_signals,
        "h5": horizons["h5"],
        "h10": horizons["h10"],
        "h20": horizons["h20"],
        "h40": horizons["h40"],
        "years": years,
        "regimes": regime_out,
        "size_quintiles": size_out,
        "cohort": cohort,
        "survivorship_current_listed_only": False,
    }

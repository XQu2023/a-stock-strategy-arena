"""Interpretable models and metrics. Frozen hyperparameters. No search."""
from __future__ import annotations

from typing import Any

import numpy as np

from app.research.arena.exitability_spec import CONTINUOUS_FEATURES


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def roc_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    yb = y.astype(bool)
    n_pos = int(yb.sum())
    n_neg = int((~yb).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(p.size, dtype=np.float64)
    ranks[order] = np.arange(1, p.size + 1, dtype=np.float64)
    return float((ranks[yb].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y: np.ndarray, p: np.ndarray) -> float | None:
    yb = y.astype(bool)
    n_pos = int(yb.sum())
    if n_pos == 0 or y.size == 0:
        return None
    order = np.argsort(-p, kind="mergesort")
    yt = yb[order]
    tp = np.cumsum(yt)
    prec = tp / np.arange(1, yt.size + 1)
    return float((prec * yt).sum() / n_pos)


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y.astype(np.float64)) ** 2))


def precision_recall(y: np.ndarray, p: np.ndarray, *, threshold: float = 0.5) -> tuple[float | None, float | None]:
    hat = p >= threshold
    tp = int((hat & y.astype(bool)).sum())
    fp = int((hat & ~y.astype(bool)).sum())
    fn = int((~hat & y.astype(bool)).sum())
    prec = None if (tp + fp) == 0 else tp / (tp + fp)
    rec = None if (tp + fn) == 0 else tp / (tp + fn)
    return prec, rec


def design_matrix(
    rows: dict[str, np.ndarray],
    *,
    train_mean: dict[str, float] | None = None,
    train_std: dict[str, float] | None = None,
    continuous: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, list[str], dict[str, float], dict[str, float]]:
    n = rows["amount_d"].shape[0]
    blocks: list[np.ndarray] = []
    names: list[str] = ["intercept"]
    means = dict(train_mean or {})
    stds = dict(train_std or {})
    intercept = np.ones((n, 1), dtype=np.float64)
    blocks.append(intercept)
    for feat in (continuous if continuous is not None else CONTINUOUS_FEATURES):
        raw = np.asarray(rows[feat], dtype=np.float64)
        missing = ~np.isfinite(raw)
        filled = np.where(missing, 0.0, raw)
        if train_mean is None:
            obs = filled[~missing]
            mu = float(obs.mean()) if obs.size else 0.0
            sd = float(obs.std()) if obs.size else 1.0
            if sd < 1e-12:
                sd = 1.0
            means[feat] = mu
            stds[feat] = sd
        else:
            mu = means[feat]
            sd = stds[feat] if stds[feat] > 1e-12 else 1.0
        z = np.where(missing, 0.0, (filled - mu) / sd)
        blocks.append(z.reshape(n, 1))
        names.append(feat)
        blocks.append(missing.astype(np.float64).reshape(n, 1))
        names.append(f"{feat}_missing")
    for col, levels in (
        ("board", ("main", "chinext", "star", "bj")),
        ("selector", ("S9", "S1")),
        ("st_status_d", ("normal", "ST", "UNKNOWN")),
    ):
        vals = rows[col]
        for level in levels[1:]:
            blocks.append((vals == level).astype(np.float64).reshape(n, 1))
            names.append(f"{col}={level}")
    x = np.concatenate(blocks, axis=1)
    return x, names, means, stds


def fit_l2_logistic(
    x: np.ndarray,
    y: np.ndarray,
    *,
    strength: float = 1.0,
    epochs: int = 80,
    learning_rate: float = 0.5,
) -> np.ndarray:
    n, p = x.shape
    w = np.zeros(p, dtype=np.float64)
    yf = y.astype(np.float64)
    lam = 1.0 / max(strength, 1e-9)
    for _ in range(epochs):
        p_hat = sigmoid(x @ w)
        err = p_hat - yf
        grad = (x.T @ err) / n
        grad[1:] += lam * w[1:] / n
        w -= learning_rate * grad
    return w


def predict_proba(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return sigmoid(x @ w)


def risk_deciles(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p, kind="mergesort")
    out = np.empty(p.size, dtype=np.int8)
    n = p.size
    for d in range(10):
        lo = int(d * n / 10)
        hi = int((d + 1) * n / 10)
        out[order[lo:hi]] = d + 1
    return out


def calibration_table(y: np.ndarray, p: np.ndarray) -> list[dict[str, Any]]:
    dec = risk_deciles(p)
    rows = []
    for d in range(1, 11):
        m = dec == d
        if not m.any():
            continue
        rows.append({
            "decile": d,
            "n": int(m.sum()),
            "mean_pred": float(p[m].mean()),
            "l4_rate": float(y[m].mean()),
        })
    return rows


def univariate_block(
    values: np.ndarray,
    labels: np.ndarray,
    *,
    l4: np.ndarray,
) -> dict[str, Any]:
    finite = np.isfinite(values)
    if finite.sum() < 20:
        return {"n": int(finite.sum()), "insufficient": True}
    v = values[finite]
    lab = labels[finite]
    y4 = l4[finite]
    l0 = lab == "L0"
    high = np.isin(lab, ["L3", "L4"])
    low = np.isin(lab, ["L0", "L1", "L2"])

    def _summ(mask: np.ndarray) -> dict[str, float | None]:
        if mask.sum() == 0:
            return {"median": None, "p10": None, "p25": None, "p75": None, "p90": None, "n": 0}
        s = v[mask]
        return {
            "n": int(mask.sum()),
            "median": float(np.median(s)),
            "p10": float(np.percentile(s, 10)),
            "p25": float(np.percentile(s, 25)),
            "p75": float(np.percentile(s, 75)),
            "p90": float(np.percentile(s, 90)),
        }

    order = np.argsort(v, kind="mergesort")
    dec = np.empty(v.size, dtype=np.int8)
    for d in range(10):
        lo = int(d * v.size / 10)
        hi = int((d + 1) * v.size / 10)
        dec[order[lo:hi]] = d + 1
    rates = [float(y4[dec == d].mean()) if (dec == d).any() else None for d in range(1, 11)]
    valid_rates = [r for r in rates if r is not None]
    mono = None
    if len(valid_rates) >= 8:
        xs = np.arange(1, 11, dtype=np.float64)
        ys = np.array([rates[i] if rates[i] is not None else np.nan for i in range(10)])
        ok = np.isfinite(ys)
        if ok.sum() >= 8:
            mono = float(np.corrcoef(xs[ok], ys[ok])[0, 1])
    med0 = np.median(v[l0]) if l0.any() else np.nan
    medh = np.median(v[high]) if high.any() else np.nan
    iqr = np.subtract(*np.percentile(v[l0], [75, 25])) if l0.sum() >= 8 else np.nan
    effect = None if not np.isfinite(iqr) or iqr < 1e-12 else float((medh - med0) / iqr)
    return {
        "n": int(v.size),
        "insufficient": False,
        "L0": _summ(l0),
        "L3L4": _summ(high),
        "L0L2": _summ(low),
        "L4": _summ(lab == "L4"),
        "l4_rate_by_decile": rates,
        "monotonicity_corr": mono,
        "effect_size_l3l4_vs_l0": effect,
    }


def fit_shallow_tree(
    x: np.ndarray,
    y: np.ndarray,
    names: list[str],
    *,
    max_depth: int = 3,
    min_samples_leaf: int = 500,
) -> list[dict[str, Any]]:
    """Diagnostic depth-limited splits on quantile candidates. Not a filter."""
    splits: list[dict[str, Any]] = []

    def _gini(yy: np.ndarray) -> float:
        if yy.size == 0:
            return 0.0
        p = float(yy.mean())
        return 2.0 * p * (1.0 - p)

    def _grow(idx: np.ndarray, depth: int, path: str) -> None:
        yy = y[idx]
        if depth >= max_depth or idx.size < 2 * min_samples_leaf or yy.size == 0:
            splits.append({
                "path": path, "n": int(idx.size), "l4_rate": float(yy.mean()) if yy.size else None,
                "leaf": True,
            })
            return
        best = None
        parent = _gini(yy)
        for f in range(1, x.shape[1]):
            col = x[idx, f]
            finite = np.isfinite(col)
            if finite.sum() < 2 * min_samples_leaf:
                continue
            qs = np.quantile(col[finite], [0.2, 0.4, 0.6, 0.8])
            for thr in qs:
                left = finite & (col <= thr)
                right = finite & (col > thr)
                if left.sum() < min_samples_leaf or right.sum() < min_samples_leaf:
                    continue
                g = (left.sum() * _gini(yy[left]) + right.sum() * _gini(yy[right])) / yy.size
                gain = parent - g
                if best is None or gain > best[0]:
                    best = (gain, f, float(thr), left, right)
        if best is None or best[0] <= 1e-12:
            splits.append({
                "path": path, "n": int(idx.size), "l4_rate": float(yy.mean()), "leaf": True,
            })
            return
        _gain, f, thr, left, right = best
        splits.append({
            "path": path, "feature": names[f], "threshold": thr, "gain": float(_gain),
            "n": int(idx.size), "l4_rate": float(yy.mean()), "leaf": False,
        })
        _grow(idx[left], depth + 1, path + f" | {names[f]}<={thr:.4g}")
        _grow(idx[right], depth + 1, path + f" | {names[f]}>{thr:.4g}")

    _grow(np.arange(x.shape[0]), 0, "root")
    return splits

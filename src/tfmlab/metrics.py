"""Point and quantile accuracy metrics plus the paired comparison across origins."""

from __future__ import annotations

import numpy as np


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    y, yhat = np.asarray(y, dtype="float64"), np.asarray(yhat, dtype="float64")
    return float(np.mean(np.abs(y - yhat)))


def smape(y: np.ndarray, yhat: np.ndarray) -> float:
    """Symmetric MAPE in percent: 200 * mean(|y - yhat| / (|y| + |yhat|)).

    A term with |y| + |yhat| == 0 contributes 0 (both are zero, the forecast is exact).
    """
    y, yhat = np.asarray(y, dtype="float64"), np.asarray(yhat, dtype="float64")
    denom = np.abs(y) + np.abs(yhat)
    num = np.abs(y - yhat)
    terms = np.where(denom == 0, 0.0, num / np.where(denom == 0, 1.0, denom))
    return float(200.0 * np.mean(terms))


def seasonal_naive_scale(insample: np.ndarray, m: int) -> float:
    """Mean absolute error of the in-sample seasonal naive forecast (the MASE denominator)."""
    insample = np.asarray(insample, dtype="float64")
    if len(insample) <= m:
        raise ValueError(f"need more than m={m} in-sample points, have {len(insample)}")
    return float(np.mean(np.abs(insample[m:] - insample[:-m])))


def mase(y: np.ndarray, yhat: np.ndarray, insample: np.ndarray, m: int = 24) -> float:
    """Mean Absolute Scaled Error (Hyndman & Koehler 2006) with a seasonal naive scale.

    The scale is computed from the CONTEXT window only, so it never sees the target.
    """
    scale = seasonal_naive_scale(insample, m)
    if scale == 0:
        raise ValueError("in-sample seasonal naive MAE is zero; MASE undefined")
    return mae(y, yhat) / scale


def pinball_loss(y: np.ndarray, q_pred: np.ndarray, quantiles: np.ndarray) -> float:
    """Mean pinball (quantile) loss over all horizons and quantile levels.

    y: (h,), q_pred: (h, K), quantiles: (K,) with values in (0, 1).
    """
    y = np.asarray(y, dtype="float64")[:, None]
    q_pred = np.asarray(q_pred, dtype="float64")
    q = np.asarray(quantiles, dtype="float64")[None, :]
    if q_pred.shape != (y.shape[0], q.shape[1]):
        raise ValueError(f"q_pred shape {q_pred.shape} != {(y.shape[0], q.shape[1])}")
    diff = y - q_pred
    loss = np.maximum(q * diff, (q - 1.0) * diff)
    return float(np.mean(loss))


def win_rate(a: np.ndarray, b: np.ndarray) -> float:
    """Fraction of paired cases where a is strictly lower (better) than b."""
    a, b = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    if a.shape != b.shape:
        raise ValueError("paired arrays must have the same shape")
    return float(np.mean(a < b))


def paired_bootstrap_ci(
    a: np.ndarray, b: np.ndarray, n_boot: int = 5000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of (a - b) with a percentile bootstrap CI over the paired origins.

    Returns (mean_diff, ci_low, ci_high). Negative means a is better when lower is better.
    """
    a, b = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("paired arrays must be 1-D and the same length")
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boot_means = d[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [alpha / 2, 1 - alpha / 2])
    return float(d.mean()), float(lo), float(hi)

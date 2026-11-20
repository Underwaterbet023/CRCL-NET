"""
Evaluation metrics for CRCL-Net (binary experimental-success prediction).

Includes study-aware bootstrap confidence intervals and a paired bootstrap for
comparing two models (e.g. ordinary fusion vs. consistency learning).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)

METRIC_NAMES = [
    "auroc", "auprc", "mcc", "balanced_accuracy",
    "sensitivity", "specificity", "brier",
]


def _as_arrays(y_true, y_prob) -> Tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if y_true.shape != y_prob.shape:
        raise ValueError(
            f"y_true {y_true.shape} and y_prob {y_prob.shape} differ in shape."
        )
    return y_true, y_prob


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> Dict[str, float]:
    """Return all metrics for one set of predictions.

    Ranking metrics (AUROC, AUPRC) and classification metrics are NaN when only
    one class is present, which happens for very small held-out studies.
    """
    y_true, y_prob = _as_arrays(y_true, y_prob)

    out: Dict[str, float] = {name: np.nan for name in METRIC_NAMES}
    out["n"] = int(len(y_true))
    out["n_pos"] = int(y_true.sum())
    out["brier"] = float(np.mean((y_prob - y_true) ** 2))

    if len(np.unique(y_true)) == 2:
        y_pred = (y_prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        out["auroc"] = float(roc_auc_score(y_true, y_prob))
        out["auprc"] = float(average_precision_score(y_true, y_prob))
        out["mcc"] = float(matthews_corrcoef(y_true, y_pred))
        out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
        out["sensitivity"] = float(tp / (tp + fn)) if (tp + fn) else np.nan
        out["specificity"] = float(tn / (tn + fp)) if (tn + fp) else np.nan
    return out


def _metric_value(y_true, y_prob, metric: str, threshold: float) -> float:
    return compute_metrics(y_true, y_prob, threshold)[metric]


def _resample_indices(groups: Optional[np.ndarray], n: int, rng) -> np.ndarray:
    """Resample rows, or whole groups (e.g. studies) when groups are given."""
    if groups is None:
        return rng.integers(0, n, size=n)
    unique = np.unique(groups)
    chosen = rng.choice(unique, size=len(unique), replace=True)
    return np.concatenate([np.flatnonzero(groups == g) for g in chosen])


def bootstrap_ci(
    y_true,
    y_prob,
    metric: str = "auroc",
    groups=None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    threshold: float = 0.5,
    seed: int = 0,
) -> Dict[str, float]:
    """Bootstrap confidence interval for one metric.

    Pass `groups` (the study of each design) to resample whole studies, which
    gives wider but more honest intervals than resampling individual designs.
    """
    y_true, y_prob = _as_arrays(y_true, y_prob)
    groups = None if groups is None else np.asarray(groups)
    rng = np.random.default_rng(seed)

    values = []
    for _ in range(n_boot):
        idx = _resample_indices(groups, len(y_true), rng)
        if len(np.unique(y_true[idx])) < 2:
            continue
        values.append(_metric_value(y_true[idx], y_prob[idx], metric, threshold))

    values = np.asarray(values, dtype=float)
    return {
        "point": _metric_value(y_true, y_prob, metric, threshold),
        "lo": float(np.nanpercentile(values, 100 * alpha / 2)),
        "hi": float(np.nanpercentile(values, 100 * (1 - alpha / 2))),
        "n_valid_resamples": int(np.isfinite(values).sum()),
    }


def paired_bootstrap_difference(
    y_true,
    prob_a,
    prob_b,
    metric: str = "auroc",
    groups=None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    threshold: float = 0.5,
    seed: int = 0,
) -> Dict[str, float]:
    """Paired bootstrap of metric(A) - metric(B) on the SAME resamples.

    Use this for the key comparison (e.g. B6 ordinary fusion vs. B7 CRCL).
    `fraction_le_zero` is the share of resamples where A is not better than B.
    """
    y_true, prob_a = _as_arrays(y_true, prob_a)
    _, prob_b = _as_arrays(y_true, prob_b)
    groups = None if groups is None else np.asarray(groups)
    rng = np.random.default_rng(seed)

    diffs = []
    for _ in range(n_boot):
        idx = _resample_indices(groups, len(y_true), rng)
        if len(np.unique(y_true[idx])) < 2:
            continue
        a = _metric_value(y_true[idx], prob_a[idx], metric, threshold)
        b = _metric_value(y_true[idx], prob_b[idx], metric, threshold)
        diffs.append(a - b)

    diffs = np.asarray(diffs, dtype=float)
    return {
        "difference": _metric_value(y_true, prob_a, metric, threshold)
        - _metric_value(y_true, prob_b, metric, threshold),
        "lo": float(np.nanpercentile(diffs, 100 * alpha / 2)),
        "hi": float(np.nanpercentile(diffs, 100 * (1 - alpha / 2))),
        "fraction_le_zero": float(np.mean(diffs <= 0)),
        "n_valid_resamples": int(np.isfinite(diffs).sum()),
    }
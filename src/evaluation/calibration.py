"""Calibration analysis: do predicted probabilities match observed success rates?"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def calibration_table(y_true, y_prob, n_bins: int = 10, strategy: str = "quantile") -> pd.DataFrame:
    """Per-bin mean predicted probability vs. observed success fraction.

    strategy="quantile" gives bins with equal counts, which is safer with only
    ~570 designs; "uniform" gives equal-width bins.
    """
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()

    if strategy == "quantile":
        edges = np.unique(np.quantile(y_prob, np.linspace(0, 1, n_bins + 1)))
    elif strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        raise ValueError("strategy must be 'quantile' or 'uniform'.")

    # Interior edges only, so every probability lands in a valid bin.
    bin_ids = np.digitize(y_prob, edges[1:-1], right=False)

    rows = []
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        if not mask.any():
            continue
        rows.append({
            "bin": b,
            "n": int(mask.sum()),
            "mean_predicted": float(y_prob[mask].mean()),
            "observed_fraction": float(y_true[mask].mean()),
        })
    return pd.DataFrame(rows)


def expected_calibration_error(y_true, y_prob, n_bins: int = 10, strategy: str = "quantile") -> float:
    """Weighted mean absolute gap between predicted and observed success rate."""
    table = calibration_table(y_true, y_prob, n_bins, strategy)
    if table.empty:
        return float("nan")
    weights = table["n"] / table["n"].sum()
    gap = (table["mean_predicted"] - table["observed_fraction"]).abs()
    return float((weights * gap).sum())


def plot_calibration(y_true, y_prob, path: Optional[str] = None, n_bins: int = 10, title: str = "Calibration"):
    """Reliability diagram. matplotlib is imported here so the rest of the
    module works without it."""
    import matplotlib.pyplot as plt

    table = calibration_table(y_true, y_prob, n_bins)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect")
    ax.plot(table["mean_predicted"], table["observed_fraction"], marker="o", label="Model")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed success fraction")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig
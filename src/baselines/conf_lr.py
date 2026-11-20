"""
Baselines B0-B3 under leave-one-study-out (LOSO).

  B0  majority class (prior)
  B1  one confidence metric at a time (1-feature logistic regression)
  B2  all six published confidence metrics (logistic regression)
  B3  sequence composition only (logistic regression)
  B4  confidence metrics + sequence composition (logistic regression)

Everything a neural or consistency model reports must be compared with these.
Run from the project root:

    python -m src.baselines.conf_lr
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.dataset_loader import CONFIDENCE_FEATURES, PROJECT_ROOT, load_clean_table
from src.evaluation.calibration import expected_calibration_error
from src.evaluation.loso import CVResult, evaluate_loso
from src.evaluation.metrics import bootstrap_ci, paired_bootstrap_difference
from src.features.sequence_features import sequence_features

OUT_DIR = PROJECT_ROOT / "experiments" / "baseline_results"
SEED = 0


def logistic_regression(C: float = 0.1) -> Callable[[], object]:
    """Factory returning a fresh standardized logistic regression each call.

    C=0.1 is a fixed, untuned choice. Tune it only inside training folds.
    """
    return lambda: make_pipeline(
        StandardScaler(), LogisticRegression(C=C, max_iter=5000, random_state=SEED)
    )


def build_feature_sets(clean: pd.DataFrame) -> Dict[str, np.ndarray]:
    seq = sequence_features(clean["sequence"])
    conf = clean[CONFIDENCE_FEATURES]
    sets = {
        "B2 all confidence metrics (LR)": conf.to_numpy(),
        "B3 sequence composition (LR)": seq.to_numpy(),
        "B4 confidence + sequence composition (LR)": np.hstack([conf.to_numpy(), seq.to_numpy()]),
    }
    for col in CONFIDENCE_FEATURES:
        sets[f"B1 {col} alone (LR)"] = clean[[col]].to_numpy()
    return sets


def run_baselines(clean: pd.DataFrame) -> Dict[str, CVResult]:
    y = clean["label"].to_numpy()
    groups = clean["study"].to_numpy()

    results: Dict[str, CVResult] = {}
    results["B0 majority class"] = evaluate_loso(
        np.zeros((len(clean), 1)), y, groups, lambda: DummyClassifier(strategy="prior")
    )
    for name, X in build_feature_sets(clean).items():
        results[name] = evaluate_loso(X, y, groups, logistic_regression())
    return results


def summarize(results: Dict[str, CVResult], clean: pd.DataFrame) -> pd.DataFrame:
    groups = clean["study"].to_numpy()
    rows = []
    for name, res in results.items():
        s = res.summary
        oof = res.oof
        ci = bootstrap_ci(oof["y_true"], oof["y_prob"], groups=groups[oof["row"]], n_boot=500, seed=SEED)
        rows.append({
            "model": name,
            "mean_study_auroc": s["mean_fold_auroc"],
            "mean_study_auroc_min5": s["mean_fold_auroc_min5"],
            "pooled_auroc": s["pooled_auroc"],
            "pooled_auroc_ci_lo": ci["lo"],
            "pooled_auroc_ci_hi": ci["hi"],
            "pooled_auprc": s["pooled_auprc"],
            "pooled_mcc": s["pooled_mcc"],
            "brier": s["pooled_brier"],
            "ece": expected_calibration_error(oof["y_true"], oof["y_prob"]),
        })
    return pd.DataFrame(rows)


def save_outputs(results: Dict[str, CVResult], summary: pd.DataFrame) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT_DIR / "baseline_summary.csv", index=False)
    for name, res in results.items():
        slug = name.split(" ")[0] + "_" + "".join(c if c.isalnum() else "_" for c in name[3:])[:40]
        res.oof.to_csv(OUT_DIR / f"oof_{slug}.csv", index=False)
        res.per_fold.to_csv(OUT_DIR / f"per_study_{slug}.csv", index=False)


if __name__ == "__main__":
    clean = load_clean_table()
    results = run_baselines(clean)
    summary = summarize(results, clean)
    save_outputs(results, summary)

    pd.set_option("display.width", 200)
    print(summary.round(3).to_string(index=False))

    # Does adding sequence composition help beyond confidence metrics alone?
    a = results["B4 confidence + sequence composition (LR)"].oof
    b = results["B2 all confidence metrics (LR)"].oof
    diff = paired_bootstrap_difference(
        a["y_true"], a["y_prob"], b["y_prob"],
        groups=clean["study"].to_numpy()[a["row"]], n_boot=500, seed=SEED,
    )
    print("\nB4 minus B2 pooled AUROC (study bootstrap):",
          {k: round(v, 3) for k, v in diff.items()})
    print(f"Saved to {OUT_DIR}")
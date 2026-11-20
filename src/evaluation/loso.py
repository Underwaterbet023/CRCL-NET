"""
Leave-one-study-out (LOSO) and general split-based evaluation for CRCL-Net.

Why this matters: success rates differ enormously between studies (12%-88%),
so a pooled AUROC partly measures "which study is this from". The honest
headline number is the MEAN PER-STUDY AUROC, computed only on studies that
contain both successes and failures.

Works with any model that has fit(X, y) and predict_proba(X): scikit-learn,
XGBoost, or a thin wrapper around a PyTorch model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from .metrics import compute_metrics

Split = Tuple[str, np.ndarray, np.ndarray]  # (fold_name, train_idx, test_idx)


@dataclass
class CVResult:
    oof: pd.DataFrame          # one row per design: fold, y_true, y_prob
    per_fold: pd.DataFrame     # metrics for each held-out fold
    summary: Dict[str, float]  # pooled and per-study headline numbers


def leave_one_study_out_splits(groups) -> Iterator[Split]:
    """Yield (study, train_idx, test_idx) with one study held out at a time."""
    groups = np.asarray(groups)
    for study in sorted(np.unique(groups)):
        test_idx = np.flatnonzero(groups == study)
        train_idx = np.flatnonzero(groups != study)
        yield str(study), train_idx, test_idx


def evaluate_splits(
    X,
    y,
    splits: Iterable[Split],
    model_fn: Callable[[], object],
    threshold: float = 0.5,
) -> CVResult:
    """Fit a fresh model per split and collect out-of-fold predictions.

    model_fn must return a NEW untrained model on every call, so no state is
    shared between folds.
    """
    X = np.asarray(X)
    y = np.asarray(y).astype(int)

    oof_rows: List[pd.DataFrame] = []
    fold_rows: List[Dict[str, float]] = []

    for fold_name, train_idx, test_idx in splits:
        if set(train_idx) & set(test_idx):
            raise ValueError(f"Fold '{fold_name}': train and test overlap.")

        model = model_fn()
        model.fit(X[train_idx], y[train_idx])
        prob = model.predict_proba(X[test_idx])[:, 1]

        oof_rows.append(pd.DataFrame({
            "row": test_idx,
            "fold": fold_name,
            "y_true": y[test_idx],
            "y_prob": prob,
        }))
        fold_rows.append({"fold": fold_name, **compute_metrics(y[test_idx], prob, threshold)})

    oof = pd.concat(oof_rows, ignore_index=True).sort_values("row").reset_index(drop=True)
    per_fold = pd.DataFrame(fold_rows)

    pooled = compute_metrics(oof["y_true"], oof["y_prob"], threshold)
    scored = per_fold["auroc"].dropna()

    summary = {f"pooled_{k}": v for k, v in pooled.items() if k not in ("n", "n_pos")}
    summary.update({
        "mean_fold_auroc": float(scored.mean()) if len(scored) else np.nan,
        "median_fold_auroc": float(scored.median()) if len(scored) else np.nan,
        "std_fold_auroc": float(scored.std(ddof=1)) if len(scored) > 1 else np.nan,
        # Sensitivity analysis: ignore tiny folds (fewer than 5 of either class),
        # whose AUROC is unstable (e.g. Marcos_2018 has a single success).
        "mean_fold_auroc_min5": float(
            per_fold.loc[
                (per_fold["n_pos"] >= 5) & (per_fold["n"] - per_fold["n_pos"] >= 5),
                "auroc",
            ].mean()
        ),
        "n_folds_scored": int(len(scored)),
        "n_folds_total": int(len(per_fold)),
    })
    return CVResult(oof=oof, per_fold=per_fold, summary=summary)


def evaluate_loso(X, y, groups, model_fn, threshold: float = 0.5) -> CVResult:
    """Leave-one-study-out evaluation (the main generalization test)."""
    return evaluate_splits(X, y, leave_one_study_out_splits(groups), model_fn, threshold)


def study_base_rate_check(y, groups) -> Dict[str, float]:
    """Diagnostic: how well does the study's own success rate predict success?

    This is deliberately LEAKY (it uses each study's true rate) and is NOT a
    model. It shows how much of a pooled AUROC could come from study identity
    alone. On the 570-design benchmark it is about 0.705.
    """
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y).astype(int)
    rate = pd.Series(y).groupby(np.asarray(groups)).transform("mean").to_numpy()
    return {"study_base_rate_auroc": float(roc_auc_score(y, rate))}


if __name__ == "__main__":
    # Smoke test: confidence-metric logistic regression under LOSO.
    #   python -m src.evaluation.loso data/raw/pro70453-sup-0001-datas1.csv
    import sys

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/pro70453-sup-0001-datas1.csv"
    df = pd.read_csv(csv_path)
    df = df[~df["pdb"]].reset_index(drop=True)   # 570 designs; 44 NMR rows excluded

    features = [
        "AlphaFold2 pLDDT 3 recycles", "AlphaFold2 pLDDT 25 recycles",
        "ESMFold pLDDT", "MPNN Score", "AlphaFold2 PAE", "AlphaFold3 pLDDT",
    ]
    result = evaluate_loso(
        df[features].to_numpy(),
        df["Experimental Success"].astype(int).to_numpy(),
        df["article"].to_numpy(),
        lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
    )
    print(result.per_fold[["fold", "n", "n_pos", "auroc"]].round(3).to_string(index=False))
    print({k: round(v, 3) for k, v in result.summary.items()})
    print(study_base_rate_check(df["Experimental Success"], df["article"]))
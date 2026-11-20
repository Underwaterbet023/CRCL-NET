"""
Train/test splits for CRCL-Net.

Three evaluation schemes, all saved to ONE file (data/splits/splits.csv):

  loso            leave-one-study-out        (main generalization test)
  cluster_cv_sN   5-fold CV where sequences from the same similarity cluster
                  are never split across train and test (seeds N = 0, 1, 2)
  topology_cv     5-fold CV where whole topologies (the `Fold` column) are held out

Why not a random split: designs inside a study are often near-identical
variants, so a random split leaks. Within-study near-duplicates are common in
this benchmark; none cross studies at the similarity levels checked, so LOSO
is leak-safe in that respect.

Run from the project root:
    python -m src.data.data_splitter
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner, substitution_matrices
from sklearn.model_selection import StratifiedGroupKFold

from src.data.dataset_loader import PROJECT_ROOT, load_clean_table

SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
SPLITS_FILE = SPLITS_DIR / "splits.csv"

IDENTITY_THRESHOLD = 0.5   # sequences at least this identical share a cluster
N_FOLDS = 5
SEEDS = (0, 1, 2)

Split = Tuple[str, np.ndarray, np.ndarray]


# ----------------------------------------------------------------------
# Sequence clustering (pure Python; no MMseqs2 needed on Windows)
# ----------------------------------------------------------------------

def _make_aligner() -> PairwiseAligner:
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    return aligner


def pairwise_identity(a: str, b: str, aligner: PairwiseAligner) -> float:
    """Identical aligned residues divided by the length of the SHORTER sequence."""
    alignment = aligner.align(a, b)[0]
    identical = 0
    for (a0, a1), (b0, b1) in zip(*alignment.aligned):
        identical += sum(x == y for x, y in zip(a[a0:a1], b[b0:b1]))
    return identical / min(len(a), len(b))


def cluster_sequences(sequences: List[str], threshold: float = IDENTITY_THRESHOLD) -> np.ndarray:
    """Single-linkage clusters: connect any pair with identity >= threshold.

    A cheap 3-mer prefilter skips pairs with essentially no shared content.
    Returns an integer cluster id per sequence.
    """
    n = len(sequences)
    aligner = _make_aligner()
    kmers = [{s[i:i + 3] for i in range(len(s) - 2)} for s in sequences]

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            shared = len(kmers[i] & kmers[j]) / min(len(kmers[i]), len(kmers[j]))
            if shared < 0.05:
                continue
            if pairwise_identity(sequences[i], sequences[j], aligner) >= threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    roots = np.array([find(i) for i in range(n)])
    _, cluster_ids = np.unique(roots, return_inverse=True)
    return cluster_ids


# ----------------------------------------------------------------------
# Building and saving splits
# ----------------------------------------------------------------------

def _grouped_stratified_folds(y: np.ndarray, groups: np.ndarray, seed: int) -> np.ndarray:
    """Fold index per row; every group sits in exactly one fold."""
    folds = np.full(len(y), -1, dtype=int)
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for k, (_, test_idx) in enumerate(cv.split(np.zeros(len(y)), y, groups)):
        folds[test_idx] = k
    return folds


def build_splits(clean: pd.DataFrame, threshold: float = IDENTITY_THRESHOLD) -> pd.DataFrame:
    y = clean["label"].to_numpy()
    splits = clean[["name", "study", "topology"]].copy()

    splits["cluster_id"] = cluster_sequences(clean["sequence"].tolist(), threshold)
    splits["loso_fold"] = clean["study"]

    for seed in SEEDS:
        splits[f"cluster_cv_s{seed}_fold"] = _grouped_stratified_folds(
            y, splits["cluster_id"].to_numpy(), seed
        )
    topo_codes = pd.factorize(clean["topology"])[0]
    splits["topology_cv_fold"] = _grouped_stratified_folds(y, topo_codes, SEEDS[0])
    return splits


def save_splits(splits: pd.DataFrame, path: Optional[Path] = None) -> None:
    path = Path(path) if path else SPLITS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(path, index=False)


def load_splits(path: Optional[Path] = None) -> pd.DataFrame:
    path = Path(path) if path else SPLITS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.data.data_splitter")
    return pd.read_csv(path)


def splits_from_column(fold_column: pd.Series) -> List[Split]:
    """Turn a saved fold column into (fold_name, train_idx, test_idx) tuples
    that plug straight into src.evaluation.loso.evaluate_splits."""
    folds = fold_column.to_numpy()
    out: List[Split] = []
    for fold in sorted(pd.unique(folds), key=str):
        test_idx = np.flatnonzero(folds == fold)
        train_idx = np.flatnonzero(folds != fold)
        out.append((str(fold), train_idx, test_idx))
    return out


def loso_cluster_filtered_splits(splits: pd.DataFrame) -> List[Split]:
    """Leave-one-study-out, but also drop from TRAINING every design that shares
    a similarity cluster with any design in the held-out study.

    A few Koga-lab designs are up to ~57% identical across studies, so plain
    LOSO is very slightly optimistic for them. Report this version as a
    sensitivity analysis.
    """
    out: List[Split] = []
    for study in sorted(splits["study"].unique()):
        test_mask = (splits["study"] == study).to_numpy()
        test_clusters = set(splits.loc[test_mask, "cluster_id"])
        train_mask = ~test_mask & ~splits["cluster_id"].isin(test_clusters).to_numpy()
        out.append((str(study), np.flatnonzero(train_mask), np.flatnonzero(test_mask)))
    return out


def get_splits(scheme: str, splits: Optional[pd.DataFrame] = None) -> List[Split]:
    """scheme: 'loso', 'loso_filtered', 'cluster_cv_s0', 'cluster_cv_s1',
    'cluster_cv_s2' or 'topology_cv'."""
    splits = load_splits() if splits is None else splits
    if scheme == "loso_filtered":
        return loso_cluster_filtered_splits(splits)
    return splits_from_column(splits[f"{scheme}_fold"])


# ----------------------------------------------------------------------
# Diagnostics
# ----------------------------------------------------------------------

def check_group_integrity(splits: pd.DataFrame) -> Dict[str, bool]:
    """Confirm no cluster (or topology) appears in more than one CV fold."""
    checks = {}
    for seed in SEEDS:
        col = f"cluster_cv_s{seed}_fold"
        checks[col] = bool((splits.groupby("cluster_id")[col].nunique() == 1).all())
    checks["topology_cv_fold"] = bool(
        (splits.groupby("topology")["topology_cv_fold"].nunique() == 1).all()
    )
    return checks


if __name__ == "__main__":
    clean = load_clean_table()
    print(f"Clustering {len(clean)} sequences at identity >= {IDENTITY_THRESHOLD} ...")
    splits = build_splits(clean)
    save_splits(splits)

    sizes = splits["cluster_id"].value_counts()
    print(f"clusters: {len(sizes)} | largest: {sizes.iloc[0]} | singletons: {(sizes == 1).sum()}")
    cross_study = (splits.groupby("cluster_id")["study"].nunique() > 1).sum()
    print(f"clusters spanning more than one study: {cross_study}")
    print("group integrity:", check_group_integrity(splits))

    y = clean["label"].to_numpy()
    dropped = [len(splits) - len(test) - len(train) for _, train, test in loso_cluster_filtered_splits(splits)]
    print(f"loso_filtered: training rows removed per held-out study = {dropped}")
    for scheme in ("cluster_cv_s0", "topology_cv"):
        print(f"\n{scheme}: fold sizes / successes")
        for name, _, test in get_splits(scheme, splits):
            print(f"  fold {name}: n={len(test)}, successes={int(y[test].sum())}")
    print(f"\nSaved to {SPLITS_FILE}")
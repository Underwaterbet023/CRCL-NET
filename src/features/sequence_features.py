"""Simple sequence-derived features (no structure, no language model).

Used as a baseline that every learned representation must beat.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# Kyte-Doolittle hydropathy
KYTE_DOOLITTLE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}


def sequence_features(sequences: Iterable[str]) -> pd.DataFrame:
    """Per-sequence composition, length, mean hydropathy and net charge."""
    rows = []
    for seq in sequences:
        length = len(seq)
        row = {f"frac_{aa}": seq.count(aa) / length for aa in AMINO_ACIDS}
        row["length"] = length
        row["mean_hydropathy"] = float(np.mean([KYTE_DOOLITTLE[a] for a in seq]))
        row["net_charge_per_res"] = (
            seq.count("K") + seq.count("R") - seq.count("D") - seq.count("E")
        ) / length
        rows.append(row)
    return pd.DataFrame(rows)
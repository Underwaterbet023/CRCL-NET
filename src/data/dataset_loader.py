"""
Dataset loading for CRCL-Net.

Reads the Garcia, Dixit & Rocklin (2026) benchmark CSV and produces:

  * clean      - the 570 designs used for training/testing (no NMR structure)
  * posthoc    - the 44 designs with deposited NMR structures (ALL successes;
                 post-hoc analysis only, never training or model selection)
  * components - Expressed / Soluble / CD / Monomeric, kept in a SEPARATE
                 table so they can never leak into the feature table

Columns that leak the label or are the authors' own model output
(Expressed, Soluble, CD, Monomeric, NMR, pdb, Predicted Success,
Predicted Probability) are dropped from the clean table on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "pro70453-sup-0001-datas1.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

# raw column -> safe name used everywhere else in the project
CONFIDENCE_COLUMNS = {
    "AlphaFold2 pLDDT 3 recycles": "af2_plddt_3rec",
    "AlphaFold2 pLDDT 25 recycles": "af2_plddt_25rec",
    "ESMFold pLDDT": "esmfold_plddt",
    "MPNN Score": "mpnn_score",
    "AlphaFold2 PAE": "af2_pae",
    "AlphaFold3 pLDDT": "af3_plddt",
}
CONFIDENCE_FEATURES = list(CONFIDENCE_COLUMNS.values())

COMPONENT_COLUMNS = ["Expressed", "Soluble", "CD", "Monomeric"]

REQUIRED_COLUMNS = (
    ["Name", "sequence", "Sequence Length", "Fold", "article", "pdb", "Experimental Success"]
    + list(CONFIDENCE_COLUMNS)
    + COMPONENT_COLUMNS
)

# Published benchmark counts, used as a sanity check.
EXPECTED_CLEAN = {"n": 570, "n_success": 225}
EXPECTED_POSTHOC_N = 44


@dataclass
class DatasetTables:
    clean: pd.DataFrame
    posthoc: pd.DataFrame
    components: pd.DataFrame


def load_raw(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """Read and validate the raw benchmark CSV."""
    csv_path = Path(csv_path) if csv_path else RAW_CSV
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")

    df = df.copy()
    df["Name"] = df["Name"].astype(str).str.strip()
    df["sequence"] = df["sequence"].astype(str).str.upper().str.replace(r"\s+", "", regex=True)

    if df["Name"].duplicated().any():
        raise ValueError("Duplicate design names found.")
    if (df["sequence"].str.len() == 0).any():
        raise ValueError("Empty sequences found.")

    bad = sorted(set("".join(df["sequence"])) - STANDARD_AA)
    if bad:
        raise ValueError(f"Non-standard residue letters in sequences: {bad}")

    if (df["sequence"].str.len() != df["Sequence Length"]).any():
        raise ValueError("'Sequence Length' disagrees with the actual sequence length.")

    df["Experimental Success"] = df["Experimental Success"].astype(bool)
    df["pdb"] = df["pdb"].astype(bool)
    return df


def build_tables(raw: pd.DataFrame) -> DatasetTables:
    """Split the raw table into clean (570), post-hoc (44) and components."""
    base = raw[["Name", "sequence", "Sequence Length", "article", "Fold", "Experimental Success"]].copy()
    base.columns = ["name", "sequence", "length", "study", "topology", "label"]
    base["label"] = base["label"].astype(int)
    for raw_name, safe_name in CONFIDENCE_COLUMNS.items():
        base[safe_name] = raw[raw_name].to_numpy()

    has_structure = raw["pdb"].to_numpy()
    clean = base[~has_structure].reset_index(drop=True)
    posthoc = base[has_structure].reset_index(drop=True)

    components = raw[["Name"] + COMPONENT_COLUMNS].rename(columns={"Name": "name"}).reset_index(drop=True)

    _validate(clean, posthoc)
    return DatasetTables(clean=clean, posthoc=posthoc, components=components)


def _validate(clean: pd.DataFrame, posthoc: pd.DataFrame) -> None:
    if len(clean) != EXPECTED_CLEAN["n"] or int(clean["label"].sum()) != EXPECTED_CLEAN["n_success"]:
        raise ValueError(
            f"Clean table is {len(clean)} rows / {int(clean['label'].sum())} successes; "
            f"expected {EXPECTED_CLEAN['n']} / {EXPECTED_CLEAN['n_success']}."
        )
    if len(posthoc) != EXPECTED_POSTHOC_N:
        raise ValueError(f"Post-hoc table has {len(posthoc)} rows; expected {EXPECTED_POSTHOC_N}.")
    if not (posthoc["label"] == 1).all():
        raise ValueError("Post-hoc table should contain only successes.")
    if clean[CONFIDENCE_FEATURES].isna().any().any():
        raise ValueError("Missing confidence values in the clean table.")


def save_tables(tables: DatasetTables, out_dir: Optional[Path] = None) -> None:
    out_dir = Path(out_dir) if out_dir else PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    tables.clean.to_csv(out_dir / "dataset_clean.csv", index=False)
    tables.posthoc.to_csv(out_dir / "dataset_posthoc_44.csv", index=False)
    tables.components.to_csv(out_dir / "dataset_components.csv", index=False)


def load_clean_table(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """Convenience: the 570-row training/testing table."""
    return build_tables(load_raw(csv_path)).clean


if __name__ == "__main__":
    tables = build_tables(load_raw())
    save_tables(tables)
    clean = tables.clean
    print(f"clean: {len(clean)} designs, {int(clean['label'].sum())} successes, "
          f"{clean['study'].nunique()} studies, {clean['topology'].nunique()} topologies")
    print(f"post-hoc: {len(tables.posthoc)} designs (all successes)")
    print(clean.groupby("study")["label"].agg(n="count", successes="sum").to_string())
    print(f"Saved to {PROCESSED_DIR}")

from pathlib import Path

Path("src/features").mkdir(parents=True, exist_ok=True)

script = r'''
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, is_aa


ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "data/raw/pro70453-sup-0001-datas1.csv"
PDB_DIR = ROOT / "data/structures/predicted/esmfold"
OUTPUT_DIR = ROOT / "data/processed"
OUTPUT_CSV = OUTPUT_DIR / "structure_features.csv"
ERROR_CSV = OUTPUT_DIR / "structure_feature_errors.csv"

CONTACT_CUTOFFS = (8.0, 10.0)
MIN_SEQUENCE_SEPARATION = 4
LONG_RANGE_SEPARATION = 12


def load_ca_atoms(pdb_path):
    """Load the best-supported protein chain and extract C-alpha atoms."""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_path.stem, str(pdb_path))

    model = next(structure.get_models())

    candidates = []
    for chain in model:
        residues = [
            residue for residue in chain
            if is_aa(residue, standard=True) and "CA" in residue
        ]
        if residues:
            candidates.append((chain.id, residues))

    if not candidates:
        raise ValueError("No standard amino-acid chain with C-alpha atoms found")

    # ESMFold normally produces one chain. If more than one is present,
    # select the chain containing the most standard amino-acid C-alpha atoms.
    chain_id, residues = max(candidates, key=lambda item: len(item[1]))

    coordinates = np.asarray(
        [residue["CA"].get_coord() for residue in residues],
        dtype=np.float64
    )

    ca_plddt = np.asarray(
        [residue["CA"].get_bfactor() for residue in residues],
        dtype=np.float64
    )

    return chain_id, residues, coordinates, ca_plddt


def calculate_features(name, pdb_path, expected_length):
    chain_id, residues, coords, plddt = load_ca_atoms(pdb_path)

    n = len(coords)
    if n < 2:
        raise ValueError(f"Only {n} C-alpha atoms found")

    if not np.isfinite(coords).all():
        raise ValueError("Non-finite C-alpha coordinates found")

    if not np.isfinite(plddt).all():
        raise ValueError("Non-finite C-alpha B-factor/pLDDT values found")

    # Radius of gyration calculated from C-alpha coordinates.
    center = coords.mean(axis=0)
    rg = float(np.sqrt(np.mean(np.sum((coords - center) ** 2, axis=1))))

    # Pairwise C-alpha Euclidean distances.
    delta = coords[:, None, :] - coords[None, :, :]
    distances = np.sqrt(np.sum(delta ** 2, axis=-1))

    # Use each residue pair once, excluding the diagonal.
    upper_i, upper_j = np.triu_indices(n, k=1)
    pair_distances = distances[upper_i, upper_j]
    sequence_separation = upper_j - upper_i

    # Nonlocal pairs exclude sequence neighbours separated by fewer than 4.
    nonlocal_mask = sequence_separation >= MIN_SEQUENCE_SEPARATION
    long_range_mask = sequence_separation >= LONG_RANGE_SEPARATION
    short_range_mask = (
        (sequence_separation >= MIN_SEQUENCE_SEPARATION)
        & (sequence_separation < LONG_RANGE_SEPARATION)
    )

    nonlocal_distances = pair_distances[nonlocal_mask]
    short_distances = pair_distances[short_range_mask]
    long_distances = pair_distances[long_range_mask]

    features = {
        "name": name,
        "chain_id": chain_id,
        "ca_residue_count": n,
        "expected_sequence_length": int(expected_length),
        "length_matches": bool(n == expected_length),
        "radius_of_gyration": rg,

        "ca_pair_distance_mean": float(pair_distances.mean()),
        "ca_pair_distance_median": float(np.median(pair_distances)),
        "ca_pair_distance_std": float(pair_distances.std()),
        "ca_pair_distance_p90": float(np.percentile(pair_distances, 90)),

        "nonlocal_pair_count": int(nonlocal_mask.sum()),
        "nonlocal_distance_mean": (
            float(nonlocal_distances.mean())
            if len(nonlocal_distances) else np.nan
        ),
        "short_range_pair_count": int(short_range_mask.sum()),
        "short_range_distance_mean": (
            float(short_distances.mean())
            if len(short_distances) else np.nan
        ),
        "long_range_pair_count": int(long_range_mask.sum()),
        "long_range_distance_mean": (
            float(long_distances.mean())
            if len(long_distances) else np.nan
        ),

        "ca_plddt_mean": float(plddt.mean()),
        "ca_plddt_median": float(np.median(plddt)),
        "ca_plddt_std": float(plddt.std()),
        "ca_plddt_min": float(plddt.min()),
    }

    for cutoff in CONTACT_CUTOFFS:
        contacts = (pair_distances < cutoff) & nonlocal_mask
        contact_count = int(contacts.sum())
        possible_pairs = int(nonlocal_mask.sum())

        # Contact density is the fraction of eligible nonlocal pairs
        # whose C-alpha distance is below the selected cutoff.
        density = (
            contact_count / possible_pairs
            if possible_pairs else np.nan
        )

        # Count the contact from both residue endpoints.
        residue_contact_counts = np.zeros(n, dtype=np.int64)
        contact_i = upper_i[contacts]
        contact_j = upper_j[contacts]
        np.add.at(residue_contact_counts, contact_i, 1)
        np.add.at(residue_contact_counts, contact_j, 1)

        features[f"nonlocal_contacts_{int(cutoff)}A"] = contact_count
        features[f"nonlocal_contact_density_{int(cutoff)}A"] = density
        features[f"mean_nonlocal_contacts_per_residue_{int(cutoff)}A"] = (
            float(residue_contact_counts.mean())
        )
        features[f"residues_with_nonlocal_contact_fraction_{int(cutoff)}A"] = (
            float(np.mean(residue_contact_counts > 0))
        )

        # Long-range contact count at the same distance cutoff.
        long_contacts = (pair_distances < cutoff) & long_range_mask
        features[f"long_range_contacts_{int(cutoff)}A"] = int(
            long_contacts.sum()
        )

    return features


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATASET.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATASET}")

    if not PDB_DIR.is_dir():
        raise FileNotFoundError(f"Predicted PDB directory not found: {PDB_DIR}")

    df = pd.read_csv(DATASET)

    required = {"Name", "Sequence Length"}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset missing columns: {sorted(missing_columns)}")

    if df["Name"].duplicated().any():
        raise ValueError("Duplicate protein names in dataset")

    records = []
    errors = []

    names = df["Name"].astype(str).str.strip()

    for index, row in df.iterrows():
        name = str(row["Name"]).strip()
        expected_length = int(row["Sequence Length"])
        pdb_path = PDB_DIR / f"{name}.pdb"

        try:
            if not pdb_path.is_file():
                raise FileNotFoundError(f"PDB file missing: {pdb_path.name}")

            record = calculate_features(name, pdb_path, expected_length)
            records.append(record)

        except Exception as exc:
            errors.append({
                "name": name,
                "pdb_file": pdb_path.name,
                "error": str(exc),
            })

        processed = index + 1
        if processed % 50 == 0 or processed == len(df):
            print(f"Processed {processed}/{len(df)} proteins")

    features_df = pd.DataFrame(records)
    errors_df = pd.DataFrame(errors)

    features_df.to_csv(OUTPUT_CSV, index=False)
    errors_df.to_csv(ERROR_CSV, index=False)

    print("\nSTRUCTURAL FEATURE EXTRACTION SUMMARY")
    print("------------------------------------")
    print("Dataset proteins:", len(df))
    print("Successfully processed:", len(features_df))
    print("Failed structures:", len(errors_df))
    print("Length mismatches:", (
        int((~features_df["length_matches"]).sum())
        if len(features_df) else "N/A"
    ))
    print("Feature columns:", len(features_df.columns))
    print("Feature CSV:", OUTPUT_CSV)
    print("Error CSV:", ERROR_CSV)

    if len(errors_df):
        print("\nFirst extraction errors:")
        print(errors_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
'''

Path("src/features/structure_features.py").write_text(
    script.strip() + "\n",
    encoding="utf-8"
)

print("Created: src/features/structure_features.py")

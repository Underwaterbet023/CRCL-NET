
from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.structure_loader import load_all_cif_files
from src.data.structure_matcher import match_structure_chains


DATASET = (
    PROJECT_ROOT
    / "data/raw/pro70453-sup-0001-datas1.csv"
)

CIF_DIRECTORY = (
    PROJECT_ROOT
    / "data/structures/experimental"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data/processed"
)

OUTPUT_FILE = (
    OUTPUT_DIRECTORY / "structure_mapping.csv"
)


def main():

    print("=" * 70)
    print("CRCL-Net | IMPROVED STRUCTURE VALIDATION")
    print("=" * 70)

    if not DATASET.exists():
        raise FileNotFoundError(DATASET)

    if not CIF_DIRECTORY.exists():
        raise FileNotFoundError(CIF_DIRECTORY)

    # Load dataset
    dataset = pd.read_csv(DATASET)

    print(f"\nDataset proteins: {len(dataset)}")

    # Parse CIF files
    structures = load_all_cif_files(CIF_DIRECTORY)

    parsed = sum(
        item["status"] == "success"
        for item in structures
    )

    print("\nPARSING SUMMARY")

    print(f"Total CIF files: {len(structures)}")
    print(f"Successfully parsed: {parsed}")
    print(f"Failed: {len(structures) - parsed}")

    # Sequence matching
    mapping = match_structure_chains(
    structure_results=structures,
    dataset=dataset,
    identity_threshold=0.90,
    dataset_coverage_threshold=0.80,
    polymer_coverage_threshold=0.80
)

    # Save CSV
    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    mapping.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # Chain-level report
    print("\nCHAIN-LEVEL SUMMARY")

    if mapping.empty:
        print("No chain records found.")

    else:

        print(
            mapping["mapping_status"]
            .value_counts(dropna=False)
            .to_string()
        )

        print(f"\nTotal chain records: {len(mapping)}")

        print(
            "Representative chains selected:",
            int(mapping["is_representative_chain"].sum())
        )

    # Protein-level report
    representatives = (
        mapping[mapping["is_representative_chain"]]
        if not mapping.empty else mapping
    )

    print("\nPROTEIN-LEVEL SUMMARY")

    print(f"CIF/protein records: {len(representatives)}")

    if not representatives.empty:

        print(
            representatives["mapping_status"]
            .value_counts(dropna=False)
            .to_string()
        )

        print(
            "\nDistinct dataset proteins represented:",
            representatives["dataset_protein_name"].nunique(
                dropna=True
            )
        )

    print("\nCSV saved to:")
    print(OUTPUT_FILE)

    print("\nIMPORTANT:")
    print(
        "Only representative chains should be used for the "
        "initial one-example-per-protein feature table."
    )

    print(
        "Sequence matching does not prove original design-backbone provenance."
    )


if __name__ == "__main__":
    main()

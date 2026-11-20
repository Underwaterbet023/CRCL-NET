
import re
import pandas as pd

from Bio.Align import PairwiseAligner, substitution_matrices


def expected_name_from_filename(filename):

    stem = filename.rsplit(".", 1)[0]

    parts = stem.rsplit("_", 1)

    if (
        len(parts) == 2
        and len(parts[-1]) == 4
        and parts[-1].isalnum()
    ):
        return parts[0]

    return stem


def create_aligner():

    aligner = PairwiseAligner()

    aligner.mode = "local"

    aligner.substitution_matrix = (
        substitution_matrices.load("BLOSUM62")
    )

    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5

    return aligner


def alignment_metrics(reference, query, aligner):

    reference = re.sub(
        r"\s+", "", str(reference or "")
    ).upper()

    query = re.sub(
        r"\s+", "", str(query or "")
    ).upper()

    result = {
        "identity": 0.0,
        "reference_coverage": 0.0,
        "query_coverage": 0.0,
        "aligned_residues": 0,
        "identical_residues": 0,
        "score": None
    }

    if not reference or not query:
        return result

    alignment = aligner.align(reference, query)[0]

    coordinates = alignment.coordinates

    reference_positions = set()
    query_positions = set()

    aligned = 0
    identical = 0

    for segment in range(coordinates.shape[1] - 1):

        r0 = int(coordinates[0, segment])
        r1 = int(coordinates[0, segment + 1])

        q0 = int(coordinates[1, segment])
        q1 = int(coordinates[1, segment + 1])

        dr = r1 - r0
        dq = q1 - q0

        if dr <= 0 or dq <= 0 or dr != dq:
            continue

        for offset in range(dr):

            ri = r0 + offset
            qi = q0 + offset

            reference_positions.add(ri)
            query_positions.add(qi)

            aligned += 1

            a = reference[ri]
            b = query[qi]

            if a != "X" and b != "X" and a == b:
                identical += 1

    if aligned:

        result.update({

            "identity": identical / aligned,

            "reference_coverage": (
                len(reference_positions) / len(reference)
            ),

            "query_coverage": (
                len(query_positions) / len(query)
            ),

            "aligned_residues": aligned,

            "identical_residues": identical,

            "score": float(alignment.score)
        })

    return result


def prepare_dataset(dataset):

    required = {"Name", "sequence"}

    missing = required - set(dataset.columns)

    if missing:
        raise ValueError(
            f"Dataset missing columns: {sorted(missing)}"
        )

    dataset = dataset.copy()

    dataset["Name"] = (
        dataset["Name"].astype(str).str.strip()
    )

    dataset["sequence"] = (
        dataset["sequence"]
        .fillna("")
        .astype(str)
        .str.upper()
        .str.replace(r"\s+", "", regex=True)
    )

    dataset = dataset[
        dataset["sequence"].str.len() > 0
    ].copy()

    duplicates = dataset[
        dataset["Name"].duplicated(keep=False)
    ]["Name"].unique()

    if len(duplicates):
        raise ValueError(
            "Duplicate dataset protein names: "
            + ", ".join(map(str, duplicates[:20]))
        )

    return dataset


def match_structure_chains(
    structure_results,
    dataset,
    identity_threshold=0.90,
    dataset_coverage_threshold=0.80,
    polymer_coverage_threshold=0.80
):

    dataset = prepare_dataset(dataset)

    by_name = dataset.set_index("Name")

    aligner = create_aligner()

    rows = []

    for structure in structure_results:

        expected_name = expected_name_from_filename(
            structure["file_name"]
        )

        expected_exists = expected_name in by_name.index

        # Failed CIF parsing
        if structure["status"] != "success":

            rows.append({

                "cif_file": structure["file_name"],
                "pdb_id": structure.get("pdb_id"),

                "expected_protein_name": expected_name,
                "expected_name_found": expected_exists,

                "auth_chain_id": None,
                "label_chain_id": None,

                "dataset_protein_name": None,
                "name_match": False,

                "dataset_sequence_length": None,
                "polymer_sequence_length": None,
                "coordinate_sequence_length": None,

                "unresolved_residue_count_estimate": None,

                "polymer_coordinate_identity": None,
                "polymer_coordinate_coverage": None,

                "sequence_identity": None,
                "dataset_coverage": None,
                "structure_coverage": None,

                "aligned_residues": None,
                "identical_residues": None,
                "alignment_score": None,

                "is_representative_chain": False,

                "mapping_status": "cif_parse_failed",
                "mapping_warning": structure.get("error")
            })

            continue

        expected_sequence = (
            by_name.loc[expected_name, "sequence"]
            if expected_exists else ""
        )

        file_rows = []

        for chain in structure["chains"]:

            polymer = chain.get("polymer_sequence", "")
            coordinate = chain.get("coordinate_sequence", "")

            # Match against the expected protein, not an arbitrary
            # best match from the entire dataset.
            metrics = (
                alignment_metrics(
                    expected_sequence, coordinate, aligner
                )
                if expected_exists else {}
            )

            polymer_metrics = (
                alignment_metrics(
                    polymer, coordinate, aligner
                )
                if polymer else {}
            )

            identity = metrics.get("identity")
            dataset_coverage = metrics.get("reference_coverage")
            structure_coverage = metrics.get("query_coverage")

            polymer_coverage = polymer_metrics.get(
                "reference_coverage"
            )

            unresolved = (
                max(
                    0,
                    len(polymer)
                    - polymer_metrics.get("aligned_residues", 0)
                )
                if polymer else None
            )

            if not expected_exists:

                status = "expected_name_not_found"
                warning = "Filename-derived protein name not found in dataset."

            elif not polymer:

                status = "polymer_sequence_unavailable"
                warning = "Full polymer sequence unavailable."

            elif (
                identity is None
                or dataset_coverage is None
            ):

                status = "sequence_alignment_failed"
                warning = "Could not align expected protein sequence."

            elif (
                identity < identity_threshold
                or dataset_coverage < dataset_coverage_threshold
            ):

                status = "expected_sequence_mismatch"
                warning = "Expected protein failed identity/coverage thresholds."

            elif (
                polymer_coverage is not None
                and polymer_coverage < polymer_coverage_threshold
            ):

                status = "low_polymer_coordinate_coverage"
                warning = "Coordinate sequence covers only part of deposited polymer."

            else:

                status = "expected_name_sequence_match"
                warning = ""

            file_rows.append({

                "cif_file": structure["file_name"],
                "pdb_id": structure.get("pdb_id"),

                "expected_protein_name": expected_name,
                "expected_name_found": expected_exists,

                "auth_chain_id": chain["auth_chain_id"],
                "label_chain_id": chain["label_chain_id"],

                "dataset_protein_name": (
                    expected_name if expected_exists else None
                ),

                "name_match": expected_exists,

                "dataset_sequence_length": (
                    len(expected_sequence) if expected_exists else None
                ),

                "polymer_sequence_length": (
                    len(polymer) if polymer else None
                ),

                "coordinate_sequence_length": len(coordinate),

                "unresolved_residue_count_estimate": unresolved,

                "polymer_coordinate_identity": (
                    polymer_metrics.get("identity")
                ),

                "polymer_coordinate_coverage": polymer_coverage,

                "sequence_identity": identity,
                "dataset_coverage": dataset_coverage,
                "structure_coverage": structure_coverage,

                "aligned_residues": metrics.get("aligned_residues"),
                "identical_residues": metrics.get("identical_residues"),
                "alignment_score": metrics.get("score"),

                "is_representative_chain": False,

                "mapping_status": status,
                "mapping_warning": warning
            })

        # Select exactly one representative chain per CIF file.
        if file_rows:

            def rank(row):

                return (
                    int(
                        row["mapping_status"]
                        == "expected_name_sequence_match"
                    ),

                    row["dataset_coverage"] or 0.0,

                    row["polymer_coordinate_coverage"] or 0.0,

                    row["aligned_residues"] or 0,

                    str(row["auth_chain_id"])
                )

            selected = max(file_rows, key=rank)

            selected["is_representative_chain"] = True

            for row in file_rows:

                if row is not selected:

                    note = (
                        "Not selected: another chain ranked higher "
                        "for this CIF."
                    )

                    row["mapping_warning"] = (
                        (row["mapping_warning"] + " ")
                        if row["mapping_warning"] else ""
                    ) + note

        rows.extend(file_rows)

    result = pd.DataFrame(rows)

    if result.empty:
        return result

    # Check duplicate dataset assignments across CIF files.
    representatives = result[
        result["is_representative_chain"]
    ]

    valid = representatives[
        representatives["dataset_protein_name"].notna()
    ]

    counts = valid.groupby(
        "dataset_protein_name"
    )["cif_file"].nunique()

    duplicates = set(counts[counts > 1].index)

    if duplicates:

        mask = (
            result["is_representative_chain"]
            & result["dataset_protein_name"].isin(duplicates)
        )

        result.loc[mask, "mapping_status"] = (
            "duplicate_dataset_assignment"
        )

        result.loc[mask, "mapping_warning"] = (
            result.loc[mask, "mapping_warning"].fillna("").astype(str)
            + " Duplicate dataset assignment across CIF files."
        )

    return result

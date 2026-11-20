
from pathlib import Path
from typing import Any, Dict, List
import re

from Bio.PDB import MMCIF2Dict, MMCIFParser, is_aa
from Bio.SeqUtils import seq1


CUSTOM = {
    "MSE": "M", "SEC": "U", "PYL": "O", "HYP": "P",
    "SEP": "S", "TPO": "T", "PTR": "Y", "CSO": "C",
    "CME": "C", "MLY": "K", "KCX": "K", "FME": "M"
}


def as_list(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def residue_to_aa(resname):
    name = str(resname).strip().upper()
    return CUSTOM.get(
        name,
        seq1(name, custom_map=CUSTOM, undef_code="X")
    )


def clean_polymer_sequence(sequence):
    sequence = re.sub(r"\s+", "", str(sequence or "")).upper()
    sequence = re.sub(r"\([^)]*\)", "X", sequence)

    return "".join(
        aa if aa in "ACDEFGHIKLMNPQRSTVWYUXO" else "X"
        for aa in sequence
    )


def load_cif_file(cif_path: Path) -> Dict[str, Any]:

    cif_path = Path(cif_path)

    parts = cif_path.stem.rsplit("_", 1)
    pdb_id = (
        parts[-1].upper()
        if len(parts) == 2 and len(parts[-1]) == 4
        else ""
    )

    result = {
        "file_name": cif_path.name,
        "file_path": str(cif_path),
        "pdb_id": pdb_id,
        "chains": [],
        "status": "failed",
        "error": None,
        "model_count": 0
    }

    try:

        cif = MMCIF2Dict.MMCIF2Dict(str(cif_path))

        # ------------------------------------------------
        # 1. Extract full polymer sequences
        # ------------------------------------------------

        asym_ids = as_list(cif.get("_struct_asym.id"))
        entity_ids = as_list(cif.get("_struct_asym.entity_id"))

        polymer_entity_ids = as_list(
            cif.get("_entity_poly.entity_id")
        )

        polymer_sequences = as_list(
            cif.get("_entity_poly.pdbx_seq_one_letter_code_can")
        )

        if not polymer_sequences:
            polymer_sequences = as_list(
                cif.get("_entity_poly.pdbx_seq_one_letter_code")
            )

        entity_sequences = {
            str(entity): clean_polymer_sequence(sequence)
            for entity, sequence in zip(
                polymer_entity_ids, polymer_sequences
            )
        }

        label_sequences = {
            str(asym): entity_sequences.get(str(entity), "")
            for asym, entity in zip(asym_ids, entity_ids)
        }

        # ------------------------------------------------
        # 2. Map author chain IDs to label chain IDs
        # ------------------------------------------------

        auth_ids = as_list(cif.get("_atom_site.auth_asym_id"))
        label_ids = as_list(cif.get("_atom_site.label_asym_id"))
        model_numbers = as_list(
            cif.get("_atom_site.pdbx_PDB_model_num")
        )

        auth_to_label = {}

        for i, (auth, label) in enumerate(zip(auth_ids, label_ids)):

            if model_numbers:
                if i < len(model_numbers):
                    if str(model_numbers[i]) != "1":
                        continue

            auth_to_label.setdefault(str(auth), str(label))

        # ------------------------------------------------
        # 3. Parse coordinate structure
        # ------------------------------------------------

        parser = MMCIFParser(
            QUIET=True,
            auth_chains=True,
            auth_residues=True
        )

        structure = parser.get_structure(
            cif_path.stem,
            str(cif_path)
        )

        models = list(structure.get_models())

        result["model_count"] = len(models)

        if not models:
            raise ValueError("No structural models found.")

        first_model = models[0]

        # ------------------------------------------------
        # 4. Extract each protein chain
        # ------------------------------------------------

        for chain in first_model.get_chains():

            sequence = []
            residue_ids = []

            for residue in chain.get_residues():

                if not is_aa(residue, standard=False):
                    continue

                sequence.append(
                    residue_to_aa(residue.get_resname())
                )

                hetero, number, insertion = residue.id

                residue_ids.append(
                    f"{number}{str(insertion).strip()}"
                )

            coordinate_sequence = "".join(sequence)

            if not coordinate_sequence:
                continue

            auth_chain = str(chain.id)

            label_chain = auth_to_label.get(
                auth_chain, auth_chain
            )

            polymer_sequence = label_sequences.get(
                label_chain, ""
            )

            result["chains"].append({

                "auth_chain_id": auth_chain,
                "label_chain_id": label_chain,

                "polymer_sequence": polymer_sequence,
                "polymer_sequence_length": len(polymer_sequence),

                "coordinate_sequence": coordinate_sequence,
                "coordinate_sequence_length": len(
                    coordinate_sequence
                ),

                "coordinate_residue_ids": residue_ids
            })

        if not result["chains"]:
            raise ValueError(
                "No protein chains with amino-acid coordinates found."
            )

        result["status"] = "success"

    except Exception as exc:

        result["error"] = (
            f"{type(exc).__name__}: {exc}"
        )

    return result


def find_cif_files(directory: Path) -> List[Path]:

    directory = Path(directory)

    return sorted(
        set(directory.rglob("*.cif"))
        | set(directory.rglob("*.mmcif"))
    )


def load_all_cif_files(directory: Path):

    cif_files = find_cif_files(directory)

    print(f"Found {len(cif_files)} CIF files.")

    results = []

    for index, path in enumerate(cif_files, 1):

        print(
            f"[{index}/{len(cif_files)}] {path.name}"
        )

        results.append(load_cif_file(path))

    return results

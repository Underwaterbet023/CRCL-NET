"""
Predict structures for every design with ESMFold (run this on Colab with a GPU).

Outputs
  <out>/<name>.pdb                      one predicted structure per design
  data/processed/esmfold_summary.csv    name, length, mean_plddt, ptm
  data/processed/esmfold_plddt_per_residue.npz

The run is resumable: designs that already have a PDB and a summary row are skipped.

Colab usage
  !pip install -q "transformers>=4.40" accelerate biopython pandas
  !python scripts/run_esmfold.py --limit 3      # smoke test first
  !python scripts/run_esmfold.py                # then everything
  !python scripts/run_esmfold.py --check        # compare with the benchmark's ESMFold pLDDT
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "data" / "raw" / "pro70453-sup-0001-datas1.csv"
DEFAULT_OUT = ROOT / "data" / "structures" / "predicted" / "esmfold"
SUMMARY = ROOT / "data" / "processed" / "esmfold_summary.csv"
PER_RESIDUE = ROOT / "data" / "processed" / "esmfold_plddt_per_residue.npz"


def to_percent(values: np.ndarray) -> np.ndarray:
    """pLDDT should be on 0-100. Some library versions return 0-1."""
    return values * 100.0 if float(np.nanmax(values)) <= 1.0 else values


def summarize_plddt(plddt: np.ndarray, atom_mask: np.ndarray):
    """Return (mean pLDDT, per-residue pLDDT) from ESMFold's output.

    ESMFold reports pLDDT per atom (L x 37). The mean is taken over atoms that
    exist; the per-residue value is the C-alpha entry (atom index 1).
    """
    plddt = to_percent(np.asarray(plddt, dtype=float))
    if plddt.ndim == 2:
        mask = np.asarray(atom_mask, dtype=float)
        mean = float((plddt * mask).sum() / mask.sum())
        return mean, plddt[:, 1]
    return float(plddt.mean()), plddt


def run(args) -> None:
    import torch
    from transformers import AutoTokenizer, EsmForProteinFolding

    df = pd.read_csv(args.csv)
    names = df["Name"].astype(str).str.strip().tolist()
    seqs = df["sequence"].astype(str).str.upper().tolist()
    order = np.argsort([len(s) for s in seqs])
    if args.limit:
        order = order[: args.limit]

    args.out.mkdir(parents=True, exist_ok=True)
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)

    done = {}
    if SUMMARY.is_file():
        old = pd.read_csv(SUMMARY)
        done = {r["name"]: r for r in old.to_dict("records")}
    residues = dict(np.load(PER_RESIDUE)) if PER_RESIDUE.is_file() else {}

    print("Loading ESMFold (first run downloads several GB) ...")
    tokenizer = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
    model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=True)
    use_cuda = torch.cuda.is_available()
    if not use_cuda:
        print("WARNING: no GPU found. This will be very slow.", file=sys.stderr)
    else:
        model = model.cuda()
        model.esm = model.esm.half()
        torch.backends.cuda.matmul.allow_tf32 = True
    model.trunk.set_chunk_size(64)
    model.eval()

    for count, i in enumerate(order, 1):
        name, seq = names[i], seqs[i]
        pdb_path = args.out / f"{name}.pdb"
        if name in done and pdb_path.is_file():
            continue

        ids = tokenizer([seq], return_tensors="pt", add_special_tokens=False)["input_ids"]
        if use_cuda:
            ids = ids.cuda()
        with torch.no_grad():
            out = model(ids)

        pdb_path.write_text(model.output_to_pdb(out)[0])
        mean_plddt, per_res = summarize_plddt(
            out["plddt"][0].float().cpu().numpy(),
            out["atom37_atom_exists"][0].float().cpu().numpy(),
        )
        done[name] = {"name": name, "length": len(seq), "mean_plddt": mean_plddt,
                      "ptm": float(out["ptm"].float().cpu())}
        residues[name] = per_res.astype(np.float32)

        if count % 25 == 0 or count == len(order):
            pd.DataFrame(done.values()).to_csv(SUMMARY, index=False)
            np.savez_compressed(PER_RESIDUE, **residues)
            print(f"[{count}/{len(order)}] saved progress")

    pd.DataFrame(done.values()).to_csv(SUMMARY, index=False)
    np.savez_compressed(PER_RESIDUE, **residues)
    print(f"Done. {len(done)} structures summarized in {SUMMARY}")


def check(args) -> None:
    """Compare our ESMFold pLDDT with the benchmark's ESMFold pLDDT column."""
    ours = pd.read_csv(SUMMARY)
    theirs = pd.read_csv(args.csv)[["Name", "ESMFold pLDDT"]].rename(columns={"Name": "name"})
    merged = ours.merge(theirs, on="name")
    if len(merged) < 3:
        print("Too few overlapping designs to compare.")
        return
    r = float(np.corrcoef(merged["mean_plddt"], merged["ESMFold pLDDT"])[0, 1])
    diff = float((merged["mean_plddt"] - merged["ESMFold pLDDT"]).mean())
    print(f"n={len(merged)}  Pearson r={r:.3f}  mean difference={diff:+.2f} pLDDT points")
    if r < 0.9:
        print("Low agreement: check the pLDDT scale, model version and sequence order.")
    else:
        print("Agreement is good: structures are consistent with the benchmark.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=0, help="only the N shortest designs (smoke test)")
    parser.add_argument("--check", action="store_true", help="compare summary with the benchmark and exit")
    arguments = parser.parse_args()
    check(arguments) if arguments.check else run(arguments)
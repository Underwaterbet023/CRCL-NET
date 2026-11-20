"""
ESM-2 Protein Language Model Feature Extraction Module for CRCL-Net.

Extracts sequence-level (mean-pooled) embeddings, per-residue representations,
and predicted residue-residue contact maps for all 614 proteins in the Garcia et al. 2026 benchmark.
"""

import os
import sys
import time
import logging
from typing import Dict, List, Tuple, Optional, Any

import torch
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# Available ESM-2 pretrained models
ESM2_MODELS = {
    "esm2_t6_8M_UR50D": {"layers": 6, "dim": 320, "fn": "esm2_t6_8M_UR50D"},
    "esm2_t12_35M_UR50D": {"layers": 12, "dim": 480, "fn": "esm2_t12_35M_UR50D"},
    "esm2_t30_150M_UR50D": {"layers": 30, "dim": 640, "fn": "esm2_t30_150M_UR50D"},
    "esm2_t33_650M_UR50D": {"layers": 33, "dim": 1280, "fn": "esm2_t33_650M_UR50D"},
}


class ESM2Extractor:
    """
    Feature extractor utilizing Meta's ESM-2 transformer models.
    """

    def __init__(
        self,
        model_name: str = "esm2_t12_35M_UR50D",
        device: Optional[str] = None,
    ):
        if model_name not in ESM2_MODELS:
            raise ValueError(f"Unknown ESM-2 model '{model_name}'. Choose from: {list(ESM2_MODELS.keys())}")

        self.model_name = model_name
        self.config = ESM2_MODELS[model_name]
        self.num_layers = self.config["layers"]
        self.embed_dim = self.config["dim"]

        # Determine compute device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        logger.info(f"Loading ESM-2 model '{model_name}' on device: {self.device}...")
        import esm
        load_fn = getattr(esm.pretrained, self.config["fn"])
        self.model, self.alphabet = load_fn()
        self.model = self.model.to(self.device)
        self.model.eval()
        self.batch_converter = self.alphabet.get_batch_converter()
        logger.info(f"ESM-2 '{model_name}' loaded successfully (dim={self.embed_dim}, layers={self.num_layers}).")

    def extract_dataset_embeddings(
        self,
        csv_path: str = "data/raw/pro70453-sup-0001-datas1.csv",
        batch_size: int = 16,
        return_contacts: bool = True,
    ) -> Dict[str, Any]:
        """
        Extract embeddings and contact maps for all proteins in the benchmark CSV.
        """
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"Input CSV not found at: {csv_path}")

        df = pd.read_csv(csv_path)
        logger.info(f"Loaded {len(df)} proteins from '{csv_path}'.")

        data_list = []
        for _, row in df.iterrows():
            name = str(row["Name"]).strip()
            seq = str(row["sequence"]).strip().upper()
            data_list.append((name, seq))

        seq_embeddings = {}
        per_residue_embeddings = {}
        contact_maps = {}

        total_proteins = len(data_list)
        logger.info(f"Starting feature extraction for {total_proteins} proteins (batch_size={batch_size})...")
        t_start = time.time()

        for i in range(0, total_proteins, batch_size):
            batch_slice = data_list[i : i + batch_size]
            batch_labels, batch_strs, batch_tokens = self.batch_converter(batch_slice)
            batch_tokens = batch_tokens.to(self.device)

            with torch.no_grad():
                results = self.model(
                    batch_tokens,
                    repr_layers=[self.num_layers],
                    return_contacts=return_contacts,
                )

            token_representations = results["representations"][self.num_layers].cpu()
            if return_contacts and "contacts" in results:
                contacts = results["contacts"].cpu()
            else:
                contacts = None

            for j, (name, seq) in enumerate(batch_slice):
                seq_len = len(seq)
                # Token 0 is <cls>, sequence is tokens 1:seq_len+1, followed by <eos>
                res_emb = token_representations[j, 1 : seq_len + 1].clone()  # Shape: [L, D]
                mean_emb = res_emb.mean(dim=0).clone()  # Shape: [D]

                seq_embeddings[name] = mean_emb
                per_residue_embeddings[name] = res_emb

                if contacts is not None:
                    # Contacts shape: [L, L]
                    contact_maps[name] = contacts[j, :seq_len, :seq_len].clone()

            processed = min(i + batch_size, total_proteins)
            if processed % 64 == 0 or processed == total_proteins:
                elapsed = time.time() - t_start
                rate = processed / elapsed if elapsed > 0 else 0
                logger.info(f"Processed {processed}/{total_proteins} proteins ({rate:.1f} seq/s)...")

        total_time = time.time() - t_start
        logger.info(f"Extraction complete in {total_time:.2f}s ({total_proteins / total_time:.1f} seq/s).")

        # Stack sequence embeddings into tensor [N, D]
        names_order = [d[0] for d in data_list]
        seq_tensor = torch.stack([seq_embeddings[n] for n in names_order])
        labels = [df.loc[df["Name"] == n, "Experimental Success"].values[0] for n in names_order]

        return {
            "model_name": self.model_name,
            "embed_dim": self.embed_dim,
            "num_layers": self.num_layers,
            "names": names_order,
            "labels": labels,
            "sequence_embeddings": seq_tensor,
            "per_residue_embeddings": per_residue_embeddings,
            "contacts": contact_maps,
            "metadata_df": df[["Name", "sequence", "Sequence Length", "Experimental Success", "Fold", "article"]],
            "extraction_time_seconds": round(total_time, 2),
        }


def save_embeddings(
    extracted_data: Dict[str, Any],
    pt_output_path: str = "data/processed/esm2_embeddings.pt",
    csv_output_path: str = "data/processed/esm2_sequence_embeddings.csv",
    summary_output_path: str = "results/esm2_embeddings_summary.txt",
):
    """
    Save extracted ESM-2 features to PyTorch binary, tabular CSV, and summary report.
    """
    os.makedirs(os.path.dirname(pt_output_path), exist_ok=True)
    os.makedirs(os.path.dirname(csv_output_path), exist_ok=True)
    os.makedirs(os.path.dirname(summary_output_path), exist_ok=True)

    # 1. Save PyTorch tensor bundle
    torch.save(extracted_data, pt_output_path)
    logger.info(f"Saved PyTorch bundle to: {pt_output_path}")

    # 2. Save tabular CSV with sequence embeddings
    seq_tensor = extracted_data["sequence_embeddings"].numpy()
    names = extracted_data["names"]
    labels = extracted_data["labels"]
    dim = extracted_data["embed_dim"]

    feature_cols = [f"esm2_{i}" for i in range(dim)]
    csv_df = pd.DataFrame(seq_tensor, columns=feature_cols)
    csv_df.insert(0, "Name", names)
    csv_df.insert(1, "Experimental Success", labels)
    csv_df.to_csv(csv_output_path, index=False)
    logger.info(f"Saved tabular sequence embeddings to: {csv_output_path} (Shape: {csv_df.shape})")

    # 3. Save Summary text report
    mean_vec = seq_tensor.mean(axis=0)
    std_vec = seq_tensor.std(axis=0)

    summary_lines = [
        "=" * 80,
        "CRCL-Net: ESM-2 Protein Language Model Embeddings Summary",
        "=" * 80,
        f"ESM-2 Model:             {extracted_data['model_name']}",
        f"Embedding Dimension:     {extracted_data['embed_dim']}",
        f"Transformer Layers:      {extracted_data['num_layers']}",
        f"Total Proteins Processed: {len(names)}",
        f"Extraction Time:         {extracted_data['extraction_time_seconds']} seconds",
        f"Throughput:              {len(names) / extracted_data['extraction_time_seconds']:.2f} proteins/second",
        "",
        "--- EMBEDDING TENSOR SHAPES ---",
        f"Sequence Embeddings:     {list(extracted_data['sequence_embeddings'].shape)} [N, D]",
        f"Per-Residue Embeddings:  {len(extracted_data['per_residue_embeddings'])} tensors [L_i, D]",
        f"Predicted Contact Maps:  {len(extracted_data['contacts'])} tensors [L_i, L_i]",
        "",
        "--- STATISTICAL PROPERTIES ---",
        f"Global Embedding Mean:   {seq_tensor.mean():.4f}",
        f"Global Embedding Std:    {seq_tensor.std():.4f}",
        f"Min Feature Value:       {seq_tensor.min():.4f}",
        f"Max Feature Value:       {seq_tensor.max():.4f}",
        f"Active Feature Dims:     {np.sum(std_vec > 0.01)} / {dim} with variance > 0.01",
        "",
        "--- GENERATED ARTIFACTS ---",
        f"PyTorch Binary Bundle:   {pt_output_path}",
        f"Tabular Feature CSV:     {csv_output_path}",
        f"Summary Report:          {summary_output_path}",
        "=" * 80,
    ]
    summary_text = "\n".join(summary_lines)
    with open(summary_output_path, "w", encoding="utf-8") as f:
        f.write(summary_text)
    logger.info(f"Saved summary report to: {summary_output_path}")

    return summary_text


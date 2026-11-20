
"""
CRCL-Net: ESMFold model-loading diagnostic.

Purpose:
- Load the Hugging Face ESMFold model.
- Convert the large ESM language-model component to FP16.
- Configure trunk chunking.
- Move the model to the RTX GPU.
- Report memory usage.

Does NOT:
- Read the protein dataset.
- Predict protein structures.
- Generate PDB files.
"""

import gc
import sys
import time
import traceback

import torch
import transformers
from transformers import AutoTokenizer, EsmForProteinFolding


MODEL_NAME = "facebook/esmfold_v1"
CHUNK_SIZE = 8


def report_memory(stage):
    print(f"\n--- {stage} ---")

    try:
        import psutil

        process = psutil.Process()
        ram_gb = process.memory_info().rss / (1024 ** 3)
        print(f"Process RAM: {ram_gb:.2f} GB")
    except Exception:
        print("Process RAM: unavailable")

    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / (1024 ** 3)
        reserved = torch.cuda.memory_reserved(0) / (1024 ** 3)
        free, total = torch.cuda.mem_get_info(0)

        print(f"GPU allocated: {allocated:.2f} GB")
        print(f"GPU reserved:  {reserved:.2f} GB")
        print(f"GPU free:      {free / (1024 ** 3):.2f} GB")
        print(f"GPU total:     {total / (1024 ** 3):.2f} GB")


def main():
    print("=" * 60)
    print("CRCL-Net ESMFold Loading Diagnostic")
    print("=" * 60)

    print("Python:", sys.version.split()[0])
    print("PyTorch:", torch.__version__)
    print("Transformers:", transformers.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        print("\nERROR: CUDA is not available.")
        return

    print("GPU:", torch.cuda.get_device_name(0))

    report_memory("Initial memory")

    model = None
    tokenizer = None

    try:
        print("\n[1/5] Downloading/loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        print("Tokenizer loaded.")

        report_memory("After tokenizer loading")

        print("\n[2/5] Loading ESMFold model on CPU...")
        print("The first run downloads several GB of model weights.")
        print("Please do not interrupt the process.")

        start = time.time()

        model = EsmForProteinFolding.from_pretrained(
            MODEL_NAME,
            low_cpu_mem_usage=True,
        )

        print(f"Model loaded in {(time.time() - start) / 60:.2f} minutes.")

        report_memory("After CPU model loading")

        print("\n[3/5] Converting ESM language-model component to FP16...")

        model.esm = model.esm.half()

        print("ESM component converted to FP16.")

        report_memory("After FP16 conversion")

        print(f"\n[4/5] Configuring chunk size: {CHUNK_SIZE}")

        model.trunk.set_chunk_size(CHUNK_SIZE)
        model.eval()

        print("Chunking configured successfully.")

        print("\n[5/5] Moving model to CUDA GPU...")

        model = model.cuda()
        torch.cuda.synchronize()

        report_memory("After moving model to GPU")

        print("\n" + "=" * 60)
        print("SUCCESS: ESMFold model loaded on your GPU.")
        print("No protein sequences were processed.")
        print("No PDB files were generated.")
        print("=" * 60)

    except torch.cuda.OutOfMemoryError:
        print("\nGPU OUT OF MEMORY.")
        print("The model could not fit in available GPU memory.")
        traceback.print_exc()

    except Exception:
        print("\nMODEL LOADING FAILED.")
        traceback.print_exc()

    finally:
        print("\nCleaning up diagnostic model...")

        del model
        del tokenizer

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("Diagnostic finished.")


if __name__ == "__main__":
    main()

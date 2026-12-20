from pathlib import Path
import gzip
import shutil

import h5py
import numpy as np
import pandas as pd

from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data/raw/lincs"
OUTPUT_DIR = ROOT / "data/processed/lincs"

COMPRESSED = RAW_DIR / "lincs_level5.gctx.gz"
GCTX_PATH = RAW_DIR / "lincs_level5.gctx"

CELL_LINE = "MCF7"
EXPOSURE_TIME = "24 h"


def decompress():

    if GCTX_PATH.exists():
        return

    temp_path = GCTX_PATH.with_suffix(".tmp")

    print("Decompressing LINCS matrix...")

    with gzip.open(COMPRESSED, "rb") as source:
        with open(temp_path, "wb") as target:

            shutil.copyfileobj(
                source,
                target,
                length=1024 * 1024
            )

    temp_path.replace(GCTX_PATH)

    print("Decompression completed.")


def read_ids(dataset):

    return [
        x.decode("utf-8") if isinstance(x, bytes) else str(x)
        for x in dataset[:].reshape(-1)
    ]


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Decompress GCTX file
    decompress()

    # Load metadata
    sig = pd.read_csv(
        RAW_DIR /
        "GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz",
        sep="\t",
        dtype=str,
        na_values=["-666", "-666.0"]
    )

    genes = pd.read_csv(
        RAW_DIR /
        "GSE70138_Broad_LINCS_gene_info_2017-03-06.txt.gz",
        sep="\t",
        dtype=str
    )

    compatible = pd.read_csv(
        OUTPUT_DIR / "compatible_molecules.csv"
    )

    # Select MCF7 and 24 hours, with all doses
    sig = sig[
        (sig["pert_type"] == "trt_cp")
        & (sig["cell_id"] == CELL_LINE)
        & (sig["pert_itime"] == EXPOSURE_TIME)
    ].copy()

    # Convert concentration from text to numeric value
    sig["dose_um"] = pd.to_numeric(
        sig["pert_idose"].str.lower().str.strip().str.extract(
            r"^(\d+(?:\.\d+)?)\s*um$"
        )[0],
        errors="coerce"
    )

    sig = sig[sig["dose_um"] > 0]

    # Associate molecular structures with signatures
    pairs = sig.merge(
        compatible,
        on="pert_id",
        how="inner"
    )

    pairs = pairs.dropna(
        subset=["sig_id", "SMILES"]
    ).drop_duplicates("sig_id")

    print("Selected signatures:", len(pairs))
    print("Unique molecules:", pairs["SMILES"].nunique())

    print("\nDose distribution:")
    print(pairs["dose_um"].value_counts().sort_index())

    # Select landmark genes
    landmark_mask = pd.to_numeric(
        genes["pr_is_lm"],
        errors="coerce"
    ) == 1

    landmark_ids = genes.loc[
        landmark_mask, "pr_gene_id"
    ].tolist()

    print("\nLandmark genes:", len(landmark_ids))

    if len(landmark_ids) != 978:
        raise ValueError("Expected 978 landmark genes")

    # Open GCTX matrix without loading everything into RAM
    with h5py.File(GCTX_PATH, "r") as f:

        matrix = f["0/DATA/0/matrix"]

        row_ids = read_ids(f["0/META/ROW/id"])
        col_ids = read_ids(f["0/META/COL/id"])

        print("Full matrix shape:", matrix.shape)

        gene_lookup = {
            gene: i
            for i, gene in enumerate(row_ids)
        }

        signature_lookup = {
            signature: i
            for i, signature in enumerate(col_ids)
        }

        gene_indices = [
            gene_lookup[g]
            for g in landmark_ids
        ]

        # Match signature IDs to matrix positions
        pairs["matrix_index"] = pairs["sig_id"].map(
            signature_lookup
        )

        missing = pairs["matrix_index"].isna().sum()

        print("Missing signatures:", missing)

        pairs = pairs.dropna(
            subset=["matrix_index"]
        ).copy()

        if pairs.empty:
            raise RuntimeError("No matching signatures found")

        pairs["matrix_index"] = (
            pairs["matrix_index"].astype(int)
        )

        pairs = pairs.sort_values(
            "matrix_index"
        ).reset_index(drop=True)

        signature_indices = pairs["matrix_index"].to_numpy()

        # Determine matrix orientation
        if matrix.shape == (len(col_ids), len(row_ids)):
            signatures_first = True

        elif matrix.shape == (len(row_ids), len(col_ids)):
            signatures_first = False

        else:
            raise ValueError("Unexpected GCTX matrix dimensions")

        # Extract small batches of signatures
        batches = []

        for start in tqdm(
            range(0, len(signature_indices), 128),
            desc="Extracting signatures"
        ):

            indices = signature_indices[start:start + 128]

            if signatures_first:
                block = matrix[indices, :]
            else:
                block = matrix[:, indices].T

            block = block[:, gene_indices]

            batches.append(
                np.asarray(block, dtype=np.float32)
            )

        X = np.concatenate(batches, axis=0)

    # Remove non-finite signatures while preserving alignment
    valid = np.isfinite(X).all(axis=1)

    X = X[valid]
    pairs = pairs.loc[valid].reset_index(drop=True)

    if len(X) == 0:
        raise RuntimeError("No valid signatures extracted")

    # Save aligned expression matrix and metadata
    np.save(
        OUTPUT_DIR / "expression.npy",
        X
    )

    pairs[[
        "sig_id",
        "pert_id",
        "SMILES",
        "cell_id",
        "dose_um",
        "pert_itime"
    ]].to_csv(
        OUTPUT_DIR / "paired_metadata.csv",
        index=False
    )

    pd.DataFrame({
        "gene_id": landmark_ids
    }).to_csv(
        OUTPUT_DIR / "gene_ids.csv",
        index=False
    )

    print("\nExtraction completed!")
    print("Expression matrix:", X.shape)
    print("Metadata rows:", len(pairs))
    print("Unique molecules:", pairs["SMILES"].nunique())
    print("Mean expression score:", X.mean())
    print("Standard deviation:", X.std())


if __name__ == "__main__":
    main()